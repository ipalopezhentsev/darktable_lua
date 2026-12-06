"""The torch half of the DIRECT NN inversion (specs/09_nn_inversion_direct.md):
the differentiable twin of nn_direct.decode, the per-member training loop
(through nega_torch's render + picture loss) and the export of trained networks
to the numpy weights nn_direct.DirectModel runs on. Imported by
tests/nn_direct_train.py only when it TRAINS (evaluate needs no torch).
"""

import copy
import math

import numpy as np
import torch
from torch import nn

import nega_model as nm
import nega_torch as nt
import nn_direct as nd

_LUMA = None


class NegaNet(nn.Module):
    """MLP: [Dropout] -> (Linear, LayerNorm, GELU, Dropout) x len(hidden) ->
    Linear head initialised to ZERO (an untrained network == the prior).
    Returns raw outputs; the caller takes tanh to get moves in [-1, 1]. (Moved
    here from the spec-07 corrective NN's nn_model.py, 2026-12-05 — same layers,
    same init order, so training is unchanged.) nn_direct.forward is its numpy
    mirror (eval mode)."""

    def __init__(self, n_in, n_out, hidden=(128, 64), dropout=0.2, in_dropout=0.1):
        super().__init__()
        layers = [nn.Dropout(in_dropout)] if in_dropout > 0 else []
        d = n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(),
                       nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_out)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.body(x))


def _luma(device, dtype):
    global _LUMA
    if _LUMA is None or _LUMA.device != device or _LUMA.dtype != dtype:
        _LUMA = torch.tensor(nd.LUMA_W, device=device, dtype=dtype)
    return _LUMA


def _zs(x):
    return x - x.mean(dim=-1, keepdim=True)


def _cl(x, lo, hi, leak):
    return nt.clamp_leak(x, lo, hi, leak)


def prior_tensors(prior, device, dtype=torch.float32):
    return {k: torch.as_tensor(np.asarray(v, np.float64), device=device, dtype=dtype)
            for k, v in prior.items()}


def decode_t(g, anchors, prior, modes, leak=nt.DEFAULT_LEAK, samples=None):
    """Torch twin of nn_direct.decode (same maths; clamps pass `leak` x their
    gradient so a value at a range end still knows which way to move)."""
    sl = nd._SL
    R = nd.ranges_for(modes["tone"])
    P = prior
    A = anchors

    def col(k):
        return g[:, sl[k]]

    d_max = _cl(torch.exp(P["D_max"] + R["D_max"] * col("D_max")[:, 0]),
                *nm.DMAX_RANGE, leak)
    offset = _cl(P["offset"] + R["offset"] * col("offset")[:, 0],
                 *nm.OFFSET_RANGE, leak)
    gamma = _cl(torch.exp(P["gamma"] + R["gamma"] * col("gamma")[:, 0]),
                *nm.GAMMA_RANGE, leak)
    soft = _cl(P["soft_clip"] + R["soft_clip"] * col("soft_clip")[:, 0],
               *nd.SOFT_CLIP_RANGE, leak)
    gray = bool(modes.get("wb_gray", True))
    zeros = torch.zeros(g.shape[0], device=g.device, dtype=g.dtype)

    a_l = (_cl(P["wb_low_gray"] + R["wb_low_gray"] * col("wb_low_gray")[:, 0],
               0.0, 1.0, leak) if gray else zeros)
    g_l = _zs(-torch.log(A[:, 2].clamp_min(nd.D_FLOOR)))
    wl = torch.exp(P["wb_low"] + _zs(R["wb_low"] * col("wb_low")) + a_l[:, None] * g_l)
    wb_low = _cl(wl / wl.max(dim=1, keepdim=True).values, *nm.WB_RANGE, leak)

    a_h = (_cl(P["wb_high_gray"] + R["wb_high_gray"] * col("wb_high_gray")[:, 0],
               0.0, 1.0, leak) if gray else zeros)
    r = A[:, 3] / d_max[:, None] - offset[:, None] * wb_low
    g_h = _zs(-torch.log(r.clamp_min(nd.D_FLOOR)))
    wh = torch.exp(P["wb_high"] + _zs(R["wb_high"] * col("wb_high")) + a_h[:, None] * g_h)
    wb_high = _cl(wh / wh.min(dim=1, keepdim=True).values, *nm.WB_RANGE, leak)

    if modes["tone"] in ("anchored", "quantile"):
        lw = _luma(g.device, g.dtype)
        p_lo = P["tone_lo"] + R["tone_lo"] * col("tone_lo")[:, 0]
        p_hi = P["tone_hi"] + R["tone_hi"] * col("tone_hi")[:, 0]
        if modes["tone"] == "quantile":
            t = torch.pow(10.0, wb_high[:, None, :] * (
                -samples / d_max[:, None, None]
                + offset[:, None, None] * wb_low[:, None, :])) @ lw
            ts = torch.sort(t, dim=1).values
            t_lo = nt._quantile_sorted(ts, nd.Q_THIN / 100.0)
            t_hi = nt._quantile_sorted(ts, nd.Q_DENSE / 100.0)
        else:
            def trans(d):
                return torch.pow(10.0, wb_high * (-d / d_max[:, None]
                                                  + offset[:, None] * wb_low)) @ lw
            t_lo, t_hi = trans(A[:, 0]), trans(A[:, 1])
        exposure = _cl((p_hi - p_lo).clamp_min(0.02) / (t_lo - t_hi).clamp_min(1e-3),
                       *nm.EXPOSURE_RANGE, leak)
        black = _cl(p_hi / exposure + t_hi - 1.0, *nm.BLACK_RANGE, leak)
    else:
        black = _cl(P["tone_lo"] + R["tone_lo"] * col("tone_lo")[:, 0],
                    *nm.BLACK_RANGE, leak)
        exposure = _cl(torch.exp(P["tone_hi"] + R["tone_hi"] * col("tone_hi")[:, 0]),
                       *nm.EXPOSURE_RANGE, leak)
    return {"wb_low": wb_low, "wb_high": wb_high, "D_max": d_max, "offset": offset,
            "black": black, "exposure": exposure, "gamma": gamma, "soft_clip": soft}


def export_member(net, prefix):
    """NegaNet -> the numpy weight names nn_direct.forward reads."""
    W = {}
    lins = [m for m in net.body if isinstance(m, nn.Linear)]
    lns = [m for m in net.body if isinstance(m, nn.LayerNorm)]
    for i, (lin, ln) in enumerate(zip(lins, lns)):
        p = f"{prefix}l{i}."
        W[p + "w"] = lin.weight.detach().cpu().double().numpy()
        W[p + "b"] = lin.bias.detach().cpu().double().numpy()
        W[p + "ln.g"] = ln.weight.detach().cpu().double().numpy()
        W[p + "ln.b"] = ln.bias.detach().cpu().double().numpy()
    W[f"{prefix}head.w"] = net.head.weight.detach().cpu().double().numpy()
    W[f"{prefix}head.b"] = net.head.bias.detach().cpu().double().numpy()
    return W


class TorchData:
    """The dataset's pixels + params on the device (built once per session)."""

    def __init__(self, data, device):
        self.device = torch.device(device)
        counts = np.array([len(r) for r in data.eval_rows], np.int64)
        off = np.concatenate([[0], np.cumsum(counts)])
        self.rows = torch.from_numpy(np.concatenate(data.eval_rows)).to(self.device)
        self.starts = torch.from_numpy(off[:-1]).to(self.device)
        self.counts = torch.from_numpy(counts).to(self.device)
        self.gt_P = nt.params_to_tensors(data.gt, device=self.device)
        self.dmin = torch.as_tensor(data.dmin, dtype=torch.float32, device=self.device)
        self.anchors = torch.as_tensor(data.anchors, dtype=torch.float32,
                                       device=self.device)          # (n, V, 4, 3)
        self.samples = torch.as_tensor(data.samples, dtype=torch.float32,
                                       device=self.device)          # (n, V, S, 3)

    def sample_pixels(self, idx_t, n_pix, gen):
        u = torch.rand((len(idx_t), n_pix), device=self.device, generator=gen)
        pick = self.starts[idx_t, None] + (u * self.counts[idx_t, None]).long()
        return self.rows[pick]


def _lr_lambda(total, warmup_frac):
    warm = max(1, int(total * warmup_frac))

    def f(step):
        if step < warm:
            return (step + 1) / warm
        t = (step - warm) / max(1, total - warm)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * t))
    return f


def _params(td, idx_t, g, anchors, prior_t, modes, leak, samples=None):
    P = decode_t(g, anchors, prior_t, modes, leak, samples)
    P["Dmin"] = td.dmin[idx_t]
    return P


@torch.no_grad()
def quick_total(td, net, idx, X, prior_t, modes, n_pix=65536):
    """Held-out W1 on a fixed pixel sample (training-curve DIAGNOSTIC only)."""
    gen = torch.Generator(device=td.device)
    gen.manual_seed(12345)
    idx_t = torch.as_tensor(idx, device=td.device)
    x = torch.as_tensor(X[idx, 0], dtype=torch.float32, device=td.device)
    lin = td.sample_pixels(idx_t, n_pix, gen)
    gts = nt.gt_side(nt.render_srgb(lin, {k: v[idx_t] for k, v in td.gt_P.items()})[1])
    P = _params(td, idx_t, torch.tanh(net(x)), td.anchors[idx_t, 0], prior_t, modes,
                0.0, td.samples[idx_t, 0])
    return float(nt.picture_loss(nt.render_srgb(lin, P, 0.0)[1], gts)["total"].mean())


def train_member(td, train_idx, X, prior, modes, o, weights, seed, log,
                 heldout_idx=None, tag=""):
    """One ensemble member: NegaNet (zero head = the prior) trained through the
    render against the GT pictures. X = standardized features (n, V, F)."""
    dev = td.device
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    rng = np.random.default_rng(seed)
    prior_t = prior_tensors(prior, dev)
    net = NegaNet(X.shape[-1], nd.N_OUT, o["hidden"], o["dropout"],
                           o["in_dropout"]).to(dev)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    # the head BIAS is a free GLOBAL move shared by every frame (no weight decay);
    # the rest makes the per-frame DEVIATION — weight-decayed and penalized
    bias = [net.head.bias]
    rest = [p for n_, p in net.named_parameters() if n_ != "head.bias"]
    opt = torch.optim.AdamW([{"params": rest, "weight_decay": o["weight_decay"]},
                             {"params": bias, "weight_decay": 0.0}], lr=o["lr"])
    B = min(o["batch_frames"], len(train_idx))
    total = o["epochs"] * math.ceil(len(train_idx) / B)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(total, o["warmup_frac"]))
    Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
    V = X.shape[1]
    curve = []
    if heldout_idx:
        h0 = quick_total(td, ema, heldout_idx, X, prior_t, modes)
        curve.append({"epoch": 0, "heldout_total": round(h0, 6)})
        log(f"[nn-direct]{tag} epoch 0: held-out W1 {h0:.5f} (the prior alone)")
    for ep in range(o["epochs"]):
        net.train()
        perm = rng.permutation(train_idx)
        ep_loss = torch.zeros((), device=dev)
        ep_tot = torch.zeros((), device=dev)
        for b0 in range(0, len(perm), B):
            bi = perm[b0:b0 + B]
            idx_t = torch.as_tensor(bi, device=dev)
            v = torch.randint(0, V, (len(bi),), device=dev, generator=gen)
            x = Xt[idx_t, v]
            anchors = td.anchors[idx_t, v]
            samples = td.samples[idx_t, v]
            lin = td.sample_pixels(idx_t, o["pixels_per_frame"], gen)
            with torch.no_grad():
                gts = nt.gt_side(nt.render_srgb(
                    lin, {k: val[idx_t] for k, val in td.gt_P.items()})[1])
            deviation = net.head(net.body(x)) - net.head.bias
            g = torch.tanh(deviation + net.head.bias)
            P = _params(td, idx_t, g, anchors, prior_t, modes, nt.DEFAULT_LEAK,
                        samples)
            work, srgb = nt.render_srgb(lin, P)
            terms = nt.picture_loss(srgb, gts, work, weights)
            loss = terms["loss"].mean() + o["shrink"] * (deviation * deviation).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), net.parameters()):
                    pe.mul_(o["ema"]).add_(pn.detach(), alpha=1.0 - o["ema"])
                for be, bn in zip(ema.buffers(), net.buffers()):
                    be.copy_(bn)
            ep_loss += loss.detach() * len(bi)
            ep_tot += terms["total"].detach().sum()
        rec = {"epoch": ep + 1, "loss": round(float(ep_loss) / len(perm), 6),
               "train_total": round(float(ep_tot) / len(perm), 6)}
        if (ep + 1) % o["eval_every"] == 0 or ep + 1 == o["epochs"]:
            if heldout_idx:
                rec["heldout_total"] = round(
                    quick_total(td, ema, heldout_idx, X, prior_t, modes), 6)
            log(f"[nn-direct]{tag} epoch {ep + 1}/{o['epochs']}: loss "
                f"{rec['loss']:.5f}  train W1 {rec['train_total']:.5f}"
                + (f"  held-out W1 {rec['heldout_total']:.5f} (diagnostic only)"
                   if "heldout_total" in rec else ""))
        curve.append(rec)
    return ema.eval().cpu(), curve

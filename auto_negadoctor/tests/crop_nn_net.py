"""The torch half of the NN crop trainer (specs/08_nn_crop.md): the edge network,
its training loop and the export to the numpy weights production reads
(crop_nn.CropModel). Imported only by `crop_nn_train` when it TRAINS — scoring
and the `evaluate` method run on numpy alone.

EdgeNet: per edge profile (N_INPUT channels x up to MAX_BINS bins), a 1x1 conv,
residual blocks of [masked GroupNorm, GELU, dilated k=3 conv, masked GroupNorm,
GELU, dropout, 1x1 conv], then a 1x1 conv to one logit per bin. The numpy mirror
is crop_nn.forward — keep the two in step (tests/test_crop_nn.py pins them equal).
Padding past a profile's end is masked to ZERO before every conv and excluded
from the GroupNorm statistics, which is exactly what numpy inference on the
unpadded profile computes.
"""

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import crop_nn


class MaskedGroupNorm(nn.Module):
    """GroupNorm whose statistics cover only the VALID bins of each profile, so
    a profile's normalization doesn't depend on how much padding follows it."""

    def __init__(self, groups, ch, eps=1e-5):
        super().__init__()
        self.g, self.eps = groups, eps
        self.weight = nn.Parameter(torch.ones(ch))
        self.bias = nn.Parameter(torch.zeros(ch))

    def forward(self, x, m):
        # The step is memory-bound (element-wise passes over B x C x bins), so
        # the statistics come from ONE masked sum + sum of squares and the
        # normalization + affine is ONE fused x*scale + shift: ~3 passes instead
        # of ~10 (1.2x faster training; same mean / variance / output as the
        # textbook form, the numpy mirror crop_nn.forward, up to float rounding).
        b, c, n = x.shape
        k = c // self.g
        xm = x * m
        s1 = xm.reshape(b, self.g, k * n).sum(-1)
        s2 = (xm * x).reshape(b, self.g, k * n).sum(-1)
        cnt = m.reshape(b, n).sum(-1, keepdim=True) * k            # (b, 1)
        mean = s1 / cnt
        var = (s2 / cnt - mean * mean).clamp_min(0.0)
        rstd = torch.rsqrt(var + self.eps)
        scale = rstd.repeat_interleave(k, dim=1) * self.weight     # (b, c)
        shift = self.bias - mean.repeat_interleave(k, dim=1) * scale
        return torch.addcmul(shift[:, :, None], x, scale[:, :, None])


class Block(nn.Module):
    def __init__(self, ch, d, groups, drop):
        super().__init__()
        self.n1 = MaskedGroupNorm(groups, ch)
        self.c1 = nn.Conv1d(ch, ch, 3, padding=d, dilation=d)
        self.n2 = MaskedGroupNorm(groups, ch)
        self.c2 = nn.Conv1d(ch, ch, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, h, m):
        z = F.gelu(self.n1(h, m)) * m          # zero past the profile end, as numpy
        z = self.c1(z)
        z = self.drop(F.gelu(self.n2(z, m)))
        return (h + self.c2(z)) * m


class EdgeNet(nn.Module):
    def __init__(self, cin, ch, dilations, groups, drop):
        super().__init__()
        self.inp = nn.Conv1d(cin, ch, 1)
        self.blocks = nn.ModuleList(Block(ch, d, groups, drop) for d in dilations)
        self.out = nn.Conv1d(ch, 1, 1)

    def forward(self, x, mask):
        m = mask[:, None, :].to(x.dtype)
        h = self.inp(x) * m
        for blk in self.blocks:
            h = blk(h, m)
        z = self.out(h)[:, 0]
        return z.masked_fill(~mask, -1e4)


def export_weights(nets, mu, sd):
    """Torch ensemble -> the flat {name: ndarray} crop_nn.CropModel reads."""
    W = {"mu": np.asarray(mu, np.float32), "sd": np.asarray(sd, np.float32)}

    def t(x):
        return x.detach().cpu().numpy().astype(np.float32)

    for k, net in enumerate(nets):
        p = f"m{k}."
        W[p + "inp.w"] = t(net.inp.weight)[:, :, 0]
        W[p + "inp.b"] = t(net.inp.bias)
        for i, blk in enumerate(net.blocks):
            q = f"{p}b{i}."
            W[q + "n1.g"], W[q + "n1.b"] = t(blk.n1.weight), t(blk.n1.bias)
            W[q + "c1.w"], W[q + "c1.b"] = t(blk.c1.weight), t(blk.c1.bias)
            W[q + "n2.g"], W[q + "n2.b"] = t(blk.n2.weight), t(blk.n2.bias)
            W[q + "c2.w"], W[q + "c2.b"] = t(blk.c2.weight)[:, :, 0], t(blk.c2.bias)
        W[p + "out.w"] = t(net.out.weight)[:, :, 0]
        W[p + "out.b"] = t(net.out.bias)
    return W


def _soft_target(g, n, sigma):
    pos = torch.arange(n, device=g.device, dtype=torch.float32)[None]
    return torch.exp(-0.5 * ((pos - g[:, None]) / sigma) ** 2)


def train_member(X, M, G, n_base, mu, sd, o, seed, dev):
    """One network. X/M/G = every training item (all jitter views); an epoch =
    n_base edges (the view-0 count), so jitter views add variety, not steps.
    Loss = cross-entropy against a Gaussian (sigma_bins) around the hand-drawn
    line, over the profile's valid bins."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    net = EdgeNet(X.shape[1], o["channels"], o["dilations"], o["groups"],
                  o["dropout"]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=o["lr"],
                            weight_decay=o["weight_decay"])
    bs = o["batch_edges"]
    steps = o["epochs"] * max(1, math.ceil(n_base / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=o["lr"],
                                                total_steps=steps, pct_start=0.1)
    Xg = torch.from_numpy(X).to(dev)
    Mg = torch.from_numpy(M).to(dev)
    Gg = torch.from_numpy(G).to(dev)
    mu_t = torch.from_numpy(mu).to(dev)[None, :, None]
    sd_t = torch.from_numpy(sd).to(dev)[None, :, None]
    n = Xg.shape[0]
    net.train()
    for _step in range(steps):
        idx = torch.randint(0, n, (bs,), device=dev, generator=gen)
        x, m, g = Xg[idx], Mg[idx], Gg[idx]
        x = (x - mu_t) / sd_t * m[:, None]
        logits = net(x, m)
        t = _soft_target(g, x.shape[2], o["sigma_bins"]) * m
        t = t / t.sum(dim=1, keepdim=True).clamp_min(1e-12)
        loss = -(t * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    net.eval()
    return net


STATS_BLOCK = 8        # feature columns per float64 pass in _column_stats


def _column_stats(X, M):
    """Per-feature float64 mean / std over the VALID bins of X (N, C, L) with
    mask M (N, L), a few features at a time. It used to gather every valid bin
    into one (bins x C) array (1.2 GB on 12 rolls) and std() made a float64 copy
    of that (2.3 GB), which ran a mono-crop fold out of RAM (2026-12-08). Each
    block holds the same rows in the same order and reduces along axis 0 the
    same way, so the values are bit-equal (tests/test_crop_nn.py::
    test_column_stats_match_numpy)."""
    C = X.shape[1]
    mu = np.empty(C, np.float64)
    sd = np.empty(C, np.float64)
    for a in range(0, C, STATS_BLOCK):
        cols = np.transpose(X[:, a:a + STATS_BLOCK], (0, 2, 1))[M]   # valid bins
        mu[a:a + STATS_BLOCK] = cols.mean(axis=0, dtype=np.float64)
        sd[a:a + STATS_BLOCK] = cols.std(axis=0, dtype=np.float64)
    return mu, sd


def build_model(data, train_idx, o, quantile, log, tag=""):
    """Fit the standardizer + an ensemble on frames `train_idx` -> CropModel."""
    t0 = time.perf_counter()
    X, M, G, key = data.edge_items(train_idx, "all")
    n_base = sum(1 for k in key if k[2] == 0)
    mu64, sd64 = _column_stats(X, M)                   # over valid bins only
    mu = mu64.astype(np.float32)
    sd = (sd64 + 1e-3).astype(np.float32)
    nets = [train_member(X, M, G, n_base, mu, sd, o, o["seed"] * 1000 + k,
                         o["device"]) for k in range(o["ensemble"])]
    meta = {"kind": crop_nn.MODEL_KIND, "feature_version": crop_nn.FEATURE_VERSION,
            "arch": {"channels": o["channels"], "dilations": list(o["dilations"]),
                     "groups": o["groups"], "inputs": int(X.shape[1])},
            "members": len(nets), "quantile": quantile,
            "wide_guard": bool(o["wide_guard"]),
            "wide_guard_min_p": float(o["wide_guard_min_p"]),
            "mono": bool(o.get("mono")),
            "containment_weight": float(o["tolerances"]["containment_weight"])}
    model = crop_nn.CropModel(meta, export_weights(nets, mu, sd))
    log(f"[crop-nn]{tag}: {len(nets)} net(s) on {len(train_idx)} frames "
        f"({n_base} edges x {X.shape[0] // max(1, n_base)} views) in "
        f"{time.perf_counter() - t0:.1f}s")
    if str(o["device"]).startswith("cuda"):
        torch.cuda.empty_cache()
    return model

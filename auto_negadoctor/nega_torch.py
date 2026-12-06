"""Differentiable PyTorch transcription of negadoctor + darktable's colorout, and
the picture-match (histogram) loss — the math core of the NN inversion mode
(specs/07_nn_inversion.md). Pure tensor math, no I/O.

This is the SAME function as `nega_model.render_negadoctor` followed by
`nega_model.working_to_srgb` (darktable's colorout: linear Rec2020 working
profile -> Rec2020->sRGB primaries -> display-gamut clip -> sRGB OETF), written in
torch so a network's predicted params can be trained THROUGH the render: the loss
compares the rendered picture's histogram to the user's GT picture, exactly what
the analytical calibration scores. Equivalence to the numpy reference is guarded by
`tests/test_nega_torch.py` (float64: ~1e-12; float32: <1e-5 — darktable itself
computes in float32).

Exact forward, safe backward:
  - every branch that numpy computes with `np.where` is written with the
    "double where" trick so the UNSELECTED branch can never inject inf/NaN into
    the gradient (0^gamma's d/dgamma, the soft-clip exp on the non-rolled side,
    the OETF's a^(1/2.4) at 0).
  - the colorout [0,1] gamut clip is exact in the forward pass; in the backward
    pass a clipped value passes `leak` x its gradient (straight-through with a
    small slope) so blown highlights / out-of-gamut colours still tell the
    optimizer which way to move instead of going silent. leak=0 = the exact
    (zero) gradient.
  - pixels that print at or below paper black (print_linear <= 0) are exactly 0
    and carry no gradient — the true behaviour of the function.

Params are passed BATCHED as a dict of tensors: Dmin/wb_high/wb_low -> (B,3),
D_max/offset/black/gamma/soft_clip/exposure -> (B,). Pixels are (B,N,3) linear
negative values (the module input). Use `params_to_tensors` to build the dict from
ordinary negadoctor params dicts.
"""

import torch

import nega_model as nm

VEC_KEYS = ("Dmin", "wb_high", "wb_low")
SCALAR_KEYS = ("D_max", "offset", "black", "gamma", "soft_clip", "exposure")
PARAM_KEYS = VEC_KEYS + SCALAR_KEYS

# Rec.601 luma weights on sRGB-encoded values — identical to nega_model._LUMA_W.
LUMA_W = tuple(float(v) for v in nm._LUMA_W)

# Hard-clip threshold in the WORKING-space render — identical to the quality
# suite's CLIP_OUT_THR (run_quality_tests): a pixel is "clipped" when any channel
# of render_negadoctor's output reaches it.
CLIP_OUT_THR = 0.999

DEFAULT_LEAK = 0.02


def params_to_tensors(params_list, device=None, dtype=torch.float32):
    """List of negadoctor params dicts -> the batched tensor dict (see module doc).
    Vectors keep only their first 3 components (the 4th is the blob's pad). Dmin
    is the one darktable divides by (nm.effective_dmin: Dmin[0] on every channel
    for the B&W film stock), so the render needs no film_stock."""
    out = {}
    for k in VEC_KEYS:
        out[k] = torch.tensor([nm.effective_dmin(p) if k == "Dmin"
                               else [float(v) for v in p[k][:3]]
                               for p in params_list],
                              device=device, dtype=dtype)
    for k in SCALAR_KEYS:
        out[k] = torch.tensor([float(p[k]) for p in params_list],
                              device=device, dtype=dtype)
    return out


def tensors_to_params(t, i):
    """Row i of a batched tensor dict -> a plain negadoctor params dict (floats)."""
    p = {}
    for k in VEC_KEYS:
        p[k] = [float(v) for v in t[k][i].detach().cpu().tolist()]
    for k in SCALAR_KEYS:
        p[k] = float(t[k][i].detach().cpu())
    return p


class _ClampLeak(torch.autograd.Function):
    """clamp(x, lo, hi) forward; backward passes `leak`*grad where clamped."""

    @staticmethod
    def forward(ctx, x, lo, hi, leak):
        ctx.save_for_backward(x)
        ctx.lo, ctx.hi, ctx.leak = lo, hi, leak
        return x.clamp(lo, hi)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        inside = (x >= ctx.lo) & (x <= ctx.hi)
        scale = torch.where(inside, torch.ones_like(x),
                            torch.full_like(x, ctx.leak))
        return g * scale, None, None, None


def clamp_leak(x, lo, hi, leak=DEFAULT_LEAK):
    """Exact clamp with a leaky straight-through gradient (leak=0 -> exact)."""
    if leak == 0.0:
        return x.clamp(lo, hi)
    return _ClampLeak.apply(x, lo, hi, float(leak))


def render_negadoctor(lin, P):
    """Batched negadoctor forward model, transcribed from
    nega_model.render_negadoctor (itself verbatim from darktable negadoctor.c).

    lin: (B,N,3) linear negative.  P: batched params dict.
    Returns (B,N,3) working-space (linear Rec2020) print in [0,1]."""
    pix = lin.clamp_min(nm.THR)
    dmin = P["Dmin"][:, None, :]
    wb_high = P["wb_high"][:, None, :]
    wb_low = P["wb_low"][:, None, :]
    d_max = P["D_max"][:, None, None]
    offset = P["offset"][:, None, None]
    black = P["black"][:, None, None]
    gamma = P["gamma"][:, None, None]
    soft_clip = P["soft_clip"][:, None, None]
    exposure = P["exposure"][:, None, None]

    # commit_params derived values
    wb_high_c = wb_high / d_max
    offset_c = wb_high * offset * wb_low
    black_c = -exposure * (1.0 + black)
    soft_comp = 1.0 - soft_clip
    # soft_clip == 1 makes darktable divide by 0 (rolled == soft_clip exactly);
    # guard only the DIVISOR so that case still renders bit-for-bit the same.
    soft_div = soft_comp.clamp_min(1e-12)

    log_density = torch.log10(pix / dmin)
    corrected = wb_high_c * log_density + offset_c
    print_linear = torch.relu(-(exposure * torch.pow(10.0, corrected) + black_c))

    # print_linear ** gamma with a NaN-free gradient at print_linear == 0
    pos = print_linear > 0
    safe = torch.where(pos, print_linear, torch.ones_like(print_linear))
    print_gamma = torch.where(pos, torch.pow(safe, gamma),
                              torch.zeros_like(print_linear))

    # highlights roll-off above soft_clip (the exp argument is clamped on the
    # non-rolled side so the unselected branch cannot overflow into the gradient)
    over = print_gamma > soft_clip
    t = (print_gamma - soft_clip).clamp_min(0.0)
    rolled = soft_clip + (1.0 - torch.exp(-t / soft_div)) * soft_comp
    return torch.where(over, rolled, print_gamma.clamp(max=1.0))


_REC2020_TO_SRGB_T = {}


def _matrix(device, dtype):
    key = (str(device), dtype)
    m = _REC2020_TO_SRGB_T.get(key)
    if m is None:
        m = torch.tensor(nm.REC2020_TO_SRGB, device=device, dtype=dtype)
        _REC2020_TO_SRGB_T[key] = m
    return m


def working_to_srgb(rgb, leak=DEFAULT_LEAK):
    """darktable colorout for display/export: linear Rec2020 -> sRGB primaries,
    display-gamut clip, sRGB OETF. Transcribed from nega_model.working_to_srgb.
    rgb: (...,3). Returns (...,3) sRGB-encoded floats in [0,1]."""
    m = _matrix(rgb.device, rgb.dtype)
    a = clamp_leak(rgb @ m.T, 0.0, 1.0, leak)
    lin_seg = a <= 0.0031308
    safe = torch.where(lin_seg, torch.ones_like(a), a)
    return torch.where(lin_seg, a * 12.92,
                       1.055 * torch.pow(safe, 1.0 / 2.4) - 0.055)


def render_srgb(lin, P, leak=DEFAULT_LEAK):
    """(working-space render, sRGB picture) — the picture is what the user saw and
    what darktable exports; the working render feeds the clip measure."""
    work = render_negadoctor(lin, P)
    return work, working_to_srgb(work, leak)


# ---------------------------------------------------------------------------
# Picture-match loss (differentiable twin of nega_model.histogram_distance)
#
# 1D Wasserstein-1 between two equal-size samples is the mean absolute difference
# of their SORTED values (quantile functions) — exactly the EMD the analytical
# calibration measures as cumulative-histogram L1 / bins, without the binning.
# Sorting is differentiable w.r.t. the values, so the network gets a gradient for
# "move this tone to there". Candidate and GT are rendered from the SAME sampled
# negative pixels, so the sample sizes always match.
# ---------------------------------------------------------------------------

def _luma(x):
    w = torch.tensor(LUMA_W, device=x.device, dtype=x.dtype)
    return x @ w


def _quantile_sorted(s, q):
    """numpy-percentile('linear') of pre-sorted s along the last dim; q in [0,1]."""
    n = s.shape[-1]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return s[..., lo] * (1.0 - frac) + s[..., hi] * frac


def gt_side(gt_srgb):
    """Precompute the candidate-independent GT side of `picture_loss` (sorted
    channels, sorted luma, channel means) — the GT render is fixed per sample."""
    l = _luma(gt_srgb)
    return {"srgb": gt_srgb,
            "sorted": torch.sort(gt_srgb, dim=1).values,
            "luma_sorted": torch.sort(l, dim=1).values,
            "mean": gt_srgb.mean(dim=1)}


def picture_loss(cand_srgb, gt, cand_work=None, weights=None):
    """Per-sample terms of the picture-vs-picture loss.

    cand_srgb: (B,N,3) candidate sRGB render.  gt: `gt_side(gt_srgb)` of the GT
    render of the SAME pixels.  cand_work: (B,N,3) working-space render (for the
    soft clip fraction), optional.  weights: {term: w} for the combined `loss`.

    Returns a dict of (B,) tensors — total (mean per-channel W1, the headline =
    nega_model.histogram_distance()['total']), luma (W1 of luma), color (chroma
    cast beyond the common shift), hi999 (|ΔP99.9 luma|), pixel (paired per-pixel
    L1 — available because both renders come from the same pixels), clip (soft
    fraction of working-space pixels at/above CLIP_OUT_THR) — plus `loss`, the
    weighted sum (the clip term enters as a hinge over `clip_budget`)."""
    w = {"total": 1.0, "luma": 0.0, "color": 0.0, "hi999": 0.0, "pixel": 0.0,
         "clip": 0.0, "clip_budget": 0.003, "clip_tau": 0.002}
    if weights:
        w.update({k: v for k, v in weights.items() if v is not None})

    a_sorted = torch.sort(cand_srgb, dim=1).values
    per_channel = (a_sorted - gt["sorted"]).abs().mean(dim=1)       # (B,3)
    total = per_channel.mean(dim=1)

    la_sorted = torch.sort(_luma(cand_srgb), dim=1).values
    luma = (la_sorted - gt["luma_sorted"]).abs().mean(dim=1)

    d_chan = gt["mean"] - cand_srgb.mean(dim=1)                       # (B,3)
    color = (d_chan - d_chan.mean(dim=1, keepdim=True)).abs().mean(dim=1)

    hi999 = (_quantile_sorted(gt["luma_sorted"], 0.999)
             - _quantile_sorted(la_sorted, 0.999)).abs()

    pixel = (cand_srgb - gt["srgb"]).abs().mean(dim=(1, 2))

    if cand_work is not None:
        mx = cand_work.max(dim=2).values
        clip = torch.sigmoid((mx - CLIP_OUT_THR) / w["clip_tau"]).mean(dim=1)
    else:
        clip = torch.zeros_like(total)

    loss = (w["total"] * total + w["luma"] * luma + w["color"] * color
            + w["hi999"] * hi999 + w["pixel"] * pixel
            + w["clip"] * torch.relu(clip - w["clip_budget"]))
    return {"loss": loss, "total": total, "luma": luma, "color": color,
            "hi999": hi999, "pixel": pixel, "clip": clip,
            "per_channel": per_channel}

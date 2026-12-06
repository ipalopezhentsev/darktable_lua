"""Equivalence + gradient tests for nega_torch.py (the differentiable negadoctor
render + picture-match loss of the NN inversion mode). Fixture-free.

  - render: torch == nega_model.render_negadoctor + working_to_srgb
    (float64 to ~1e-12, float32 to <2e-5), batched params == per-frame numpy
  - loss: sorted-W1 total/luma == nega_model.histogram_distance at 14-bit bins
    (within the bin width), color + hi999 identical
  - gradients: finite at every kink (crushed blacks, soft-clip roll-off, gamut
    clip, OETF toe); float64 gradcheck on the smooth interior
  - oracle: optimizing params directly through the render recovers a target
    picture from a perturbed start (proves render + loss + gradients work)

Run: uv run python auto_negadoctor/tests/test_nega_torch.py   (SKIPs w/o torch)
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import nega_model as nm  # noqa: E402

try:
    import torch
except ImportError:                                   # pragma: no cover
    print("SKIP: torch not installed — `uv sync --group nn` (optional NN stack)")
    sys.exit(0)

import nega_torch as nt  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}{('  ' + detail) if detail else ''}")
    if not cond:
        FAILURES.append(name)


RNG = np.random.default_rng(7)

PARAM_SETS = [
    # typical colour roll (calibrated-preset-like)
    {"Dmin": [0.80, 0.33, 0.17], "wb_high": [1.34, 1.08, 1.0],
     "wb_low": [0.60, 0.61, 1.0], "D_max": 1.91, "offset": 0.006, "black": 0.12,
     "gamma": 5.0, "soft_clip": 0.75, "exposure": 1.24},
    # user-edited: low soft_clip, high gamma, negative offset
    {"Dmin": [0.72, 0.34, 0.21], "wb_high": [1.75, 1.42, 1.0],
     "wb_low": [0.76, 0.80, 1.0], "D_max": 2.05, "offset": -0.05, "black": 0.20,
     "gamma": 7.5, "soft_clip": 0.45, "exposure": 1.17},
    # soft_clip at the top of its range + darktable defaults-ish
    {"Dmin": [1.13, 0.49, 0.27], "wb_high": [1.0, 1.0, 1.0],
     "wb_low": [1.0, 1.0, 1.0], "D_max": 1.6, "offset": -0.05, "black": 0.0755,
     "gamma": 4.0, "soft_clip": 1.0, "exposure": 0.9245},
    # darktable's B&W film stock with a TINTED Dmin: both renders must use
    # Dmin[0] on every channel (commit_params), not the per-channel tint
    {"film_stock": 0, "Dmin": [0.42, 0.41, 0.53], "wb_high": [1.0, 1.0, 1.0],
     "wb_low": [1.0, 1.0, 1.0], "D_max": 1.9, "offset": 0.019, "black": 0.1,
     "gamma": 4.5, "soft_clip": 0.75, "exposure": 1.2},
]


def _negative(n, dmin, rng=RNG):
    """Synthetic negative pixels: correlated densities above the film base (incl.
    some lighter-than-base and extremely dense pixels to hit every branch)."""
    d = rng.uniform(-0.05, 2.6, size=(n, 1))
    tint = rng.normal(1.0, 0.08, size=(n, 3))
    return (np.asarray(dmin) * 10.0 ** (-d * tint)).astype(np.float64)


def _np_render(lin, p):
    # soft_clip == 1 divides by zero in the (unselected) roll-off branch exactly
    # like darktable's C code; the selected values are fine — silence numpy.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return nm.render_negadoctor(lin, p)


def _np_srgb(lin, p):
    return nm.working_to_srgb(_np_render(lin, p))


def test_render_equivalence():
    print("render equivalence (torch vs nega_model):")
    worst64 = worst32 = 0.0
    for p in PARAM_SETS:
        lin = _negative(20000, p["Dmin"])
        ref_w = _np_render(lin, p)
        ref = nm.working_to_srgb(ref_w)
        for dtype in (torch.float64, torch.float32):
            P = nt.params_to_tensors([p], dtype=dtype)
            work, srgb = nt.render_srgb(torch.tensor(lin[None], dtype=dtype), P)
            dw = float(np.abs(work[0].double().numpy() - ref_w).max())
            ds = float(np.abs(srgb[0].double().numpy() - ref).max())
            if dtype == torch.float64:
                worst64 = max(worst64, dw, ds)
            else:
                worst32 = max(worst32, dw, ds)
    check("float64 matches to 1e-10", worst64 < 1e-10, f"max |d| {worst64:.2e}")
    check("float32 matches to 2e-5", worst32 < 2e-5, f"max |d| {worst32:.2e}")


def test_batched():
    print("batched params == per-frame numpy:")
    lins = [_negative(5000, p["Dmin"]) for p in PARAM_SETS]
    lin_t = torch.tensor(np.stack(lins), dtype=torch.float64)
    P = nt.params_to_tensors(PARAM_SETS, dtype=torch.float64)
    _, srgb = nt.render_srgb(lin_t, P)
    worst = max(float(np.abs(srgb[i].numpy() - _np_srgb(lins[i], p)).max())
                for i, p in enumerate(PARAM_SETS))
    check("each batch row renders with its own params", worst < 1e-10,
          f"max |d| {worst:.2e}")
    back = nt.tensors_to_params(P, 1)
    check("tensors_to_params round-trips", abs(back["gamma"] - 7.5) < 1e-12
          and abs(back["wb_low"][1] - 0.80) < 1e-12)


def test_loss_equivalence():
    print("picture loss vs nega_model.histogram_distance (14-bit bins):")
    p_gt, p_c = PARAM_SETS[0], dict(PARAM_SETS[0], exposure=1.05, black=0.05,
                                    wb_high=[1.5, 1.1, 1.0])
    lin = _negative(60000, p_gt["Dmin"])
    a = _np_srgb(lin, p_c)
    b = _np_srgb(lin, p_gt)
    ref = nm.histogram_distance(a, b, bins=nm.HIST_BINS_14)
    gt = nt.gt_side(torch.tensor(b[None]))
    got = nt.picture_loss(torch.tensor(a[None]), gt)
    tol = 2.0 / nm.HIST_BINS_14       # within ~2 bin widths of the binned EMD
    check("total = binned per-channel EMD", abs(float(got["total"]) - ref["total"]) < tol,
          f"{float(got['total']):.6f} vs {ref['total']:.6f}")
    check("luma = binned luma EMD", abs(float(got["luma"]) - ref["luma"]) < tol,
          f"{float(got['luma']):.6f} vs {ref['luma']:.6f}")
    check("color identical", abs(float(got["color"]) - ref["color"]) < 1e-10,
          f"{float(got['color']):.3e} vs {ref['color']:.3e}")
    check("hi999 identical (|signed|)", abs(float(got["hi999"]) - abs(ref["hi999"])) < 1e-10,
          f"{float(got['hi999']):.6f} vs {abs(ref['hi999']):.6f}")
    same = nt.picture_loss(torch.tensor(b[None]), gt)
    check("identity -> all terms 0",
          max(float(same[k]) for k in ("total", "luma", "color", "hi999", "pixel")) < 1e-12)


def test_gradients_finite():
    print("gradients finite at every kink:")
    p = dict(PARAM_SETS[1])
    lin = _negative(20000, p["Dmin"])
    # include pixels far lighter than base (print below paper black -> 0) and
    # extremely dense ones (deep in the soft-clip roll-off / gamut clip)
    lin[:50] = np.asarray(p["Dmin"]) * 3.0
    lin[50:100] = np.asarray(p["Dmin"]) * 1e-4
    lin_t = torch.tensor(lin[None], dtype=torch.float32)
    P = nt.params_to_tensors([p])
    for k in P:
        P[k].requires_grad_(True)
    gt_srgb = nt.render_srgb(lin_t, nt.params_to_tensors([PARAM_SETS[0]]))[1]
    work, srgb = nt.render_srgb(lin_t, P)
    out = nt.picture_loss(srgb, nt.gt_side(gt_srgb), cand_work=work,
                          weights={"luma": 0.5, "color": 0.5, "hi999": 0.25,
                                   "pixel": 0.1, "clip": 1.0})
    out["loss"].sum().backward()
    finite = all(torch.isfinite(P[k].grad).all() for k in P)
    nonzero = sum(int(P[k].grad.abs().sum() > 0) for k in P)
    check("no NaN/inf in any param gradient", bool(finite))
    check("every param receives gradient", nonzero == len(P), f"{nonzero}/{len(P)}")


def test_gradcheck():
    print("float64 gradcheck (smooth interior, exact gradient leak=0):")
    p = PARAM_SETS[0]
    rng = np.random.default_rng(3)
    d = rng.uniform(0.3, 1.2, size=(1, 12, 1))
    lin = torch.tensor(np.asarray(p["Dmin"]) * 10.0 ** (-d), dtype=torch.float64)
    keys = ("wb_high", "D_max", "black", "gamma", "exposure", "soft_clip")
    P0 = nt.params_to_tensors([p], dtype=torch.float64)

    def fn(*vals):
        P = dict(P0)
        P.update(dict(zip(keys, vals)))
        return nt.working_to_srgb(nt.render_negadoctor(lin, P), leak=0.0)

    args = tuple(P0[k].clone().requires_grad_(True) for k in keys)
    ok = torch.autograd.gradcheck(fn, args, eps=1e-6, atol=1e-5, rtol=1e-4)
    check("analytic gradient == finite differences", bool(ok))


def test_oracle_recovery():
    print("oracle: fit params through the render to a target picture:")
    torch.manual_seed(0)
    p_gt = PARAM_SETS[1]
    lin = torch.tensor(_negative(40000, p_gt["Dmin"])[None], dtype=torch.float32)
    gt = nt.gt_side(nt.render_srgb(lin, nt.params_to_tensors([p_gt]))[1])
    start = dict(p_gt, wb_high=[1.3, 1.1, 1.0], wb_low=[0.6, 0.62, 1.0],
                 black=0.05, exposure=1.35, gamma=5.0, soft_clip=0.75)
    S = nt.params_to_tensors([start])
    # free, unconstrained variables around the start (log for positive params)
    free = {k: torch.zeros_like(S[k], requires_grad=True)
            for k in ("wb_high", "wb_low", "black", "exposure", "gamma", "soft_clip")}
    opt = torch.optim.Adam(free.values(), lr=0.02)

    def params():
        P = dict(S)
        P["wb_high"] = S["wb_high"] * torch.exp(free["wb_high"])
        P["wb_low"] = S["wb_low"] * torch.exp(free["wb_low"])
        P["exposure"] = S["exposure"] * torch.exp(free["exposure"])
        P["gamma"] = S["gamma"] * torch.exp(free["gamma"])
        P["black"] = S["black"] + free["black"]
        P["soft_clip"] = (S["soft_clip"] + free["soft_clip"]).clamp(0.05, 1.0)
        return P

    def loss_now():
        work, srgb = nt.render_srgb(lin, params())
        return nt.picture_loss(srgb, gt, work, {"luma": 0.5, "pixel": 0.5})

    first = float(loss_now()["total"].detach())
    for _i in range(400):
        opt.zero_grad()
        loss_now()["loss"].sum().backward()
        opt.step()
    last = float(loss_now()["total"].detach())
    check("picture EMD drops >= 20x from a perturbed start", last < first / 20,
          f"{first:.4f} -> {last:.5f}")


def main():
    test_render_equivalence()
    test_batched()
    test_loss_equivalence()
    test_gradients_finite()
    test_gradcheck()
    test_oracle_recovery()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""NN inversion model layer (nn_spec / nn_model + the process_roll hook) —
fixture-free (specs/07_nn_inversion.md).

  - correction spec validation (range must contain 0, unknown params rejected)
  - apply_corrections: s=0 reproduces the analytical params EXACTLY; s=±1 lands
    on the range ends; wb stays normalized (max wb_low = 1, min wb_high = 1)
  - zero-initialised network == analytical; ensemble disagreement shrinks toward 0
  - save -> load round-trip predicts identically; model discovery / labels
  - process_roll(model=...) end-to-end on a tiny synthetic orange roll: an
    untrained model leaves every params_hex BYTE-IDENTICAL to the analytical run,
    a trained-looking model changes params and records params_analytical + nn;
    a B&W roll skips the model.

Run: uv run python auto_negadoctor/tests/test_nn_model.py   (SKIPs w/o torch)
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import nn_spec  # noqa: E402  (torch-free)

try:
    import torch
except ImportError:                                   # pragma: no cover
    print("SKIP: torch not installed — `uv sync --group nn` (optional NN stack)")
    sys.exit(0)

import auto_negadoctor as an  # noqa: E402
import nega_torch as nt       # noqa: E402
import nn_model               # noqa: E402
from test_bw import BW_TINT, ORANGE_TINT, _make_roll  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not cond:
        FAILURES.append(name)


BASE = {"film_stock": 1, "Dmin": [0.80, 0.33, 0.17], "wb_high": [1.34, 1.08, 1.0],
        "wb_low": [0.60, 0.61, 1.0], "D_max": 1.91, "offset": 0.006, "black": 0.12,
        "gamma": 5.0, "soft_clip": 0.75, "exposure": 1.24}


def test_spec():
    print("correction spec:")
    spec = nn_spec.param_spec("all")
    check("all = every catalog param, catalog order",
          [s[0] for s in spec] == list(nn_spec.PARAM_ORDER))
    check("n_outputs counts wb as 3", nn_spec.n_outputs(spec) == 2 * 3 + 6)
    sub = nn_spec.param_spec({"gamma": {"range": [-0.2, 0.1]}, "black": {}})
    check("subset + range override", sub == [("black", "add", -0.3, 0.3),
                                              ("gamma", "log", -0.2, 0.1)], str(sub))
    for bad, why in (({"gamma": {"range": [0.1, 0.3]}}, "range without 0"),
                     ({"nope": {}}, "unknown param"), ({}, "empty selection")):
        try:
            nn_spec.param_spec(bad)
            check(f"rejects {why}", False)
        except ValueError:
            check(f"rejects {why}", True)
    f = nn_spec.fittable()
    check("params-table rows default to a ZERO correction",
          all(v["default"] == 0.0 for v in f.values()) and set(f) == set(nn_spec.PARAM_ORDER))


def test_apply_corrections():
    print("apply_corrections:")
    spec = nn_spec.param_spec("all")
    P0 = nt.params_to_tensors([BASE], dtype=torch.float64)
    n = nn_spec.n_outputs(spec)
    P = nn_model.apply_corrections(P0, torch.zeros((1, n), dtype=torch.float64), spec)
    same = all(torch.equal(P[k], P0[k]) for k in nt.PARAM_KEYS)
    check("s = 0 reproduces the analytical params exactly", same)
    Pp = nn_model.apply_corrections(P0, torch.ones((1, n), dtype=torch.float64), spec)
    pp = nt.tensors_to_params(Pp, 0)
    check("s = +1 -> gamma x e^0.5, clamped to GAMMA_RANGE (8.0)",
          abs(pp["gamma"] - min(5.0 * np.exp(0.5), 8.0)) < 1e-9, f"{pp['gamma']:.4f}")
    check("s = +1 -> exposure at its range end (x e^0.5)",
          abs(pp["exposure"] - min(1.24 * np.exp(0.5), 2.0)) < 1e-9,
          f"{pp['exposure']:.4f}")
    check("s = +1 -> black at +0.3 (clamped to BLACK_RANGE)",
          abs(pp["black"] - min(0.12 + 0.3, 0.5)) < 1e-12, f"{pp['black']:.4f}")
    Pm = nn_model.apply_corrections(P0, -torch.ones((1, n), dtype=torch.float64), spec)
    pm = nt.tensors_to_params(Pm, 0)
    check("s = -1 -> soft_clip at its lower range end (0.75-0.45)",
          abs(pm["soft_clip"] - 0.30) < 1e-12, f"{pm['soft_clip']:.4f}")
    rnd = torch.tensor(np.random.default_rng(0).uniform(-1, 1, (5, n)))
    Pr = nn_model.apply_corrections(nt.params_to_tensors([BASE] * 5, dtype=torch.float64),
                                    rnd, spec)
    check("wb_low stays max-normalized, wb_high min-normalized",
          torch.allclose(Pr["wb_low"].max(dim=1).values, torch.ones(5, dtype=torch.float64))
          and torch.allclose(Pr["wb_high"].min(dim=1).values,
                             torch.ones(5, dtype=torch.float64)))


def _untrained_model(n_in=None, bias=None):
    spec = nn_spec.param_spec("all")
    n_in = n_in or 4
    net = nn_model.NegaNet(n_in, nn_spec.n_outputs(spec), (8,), 0.0, 0.0).eval()
    if bias is not None:
        with torch.no_grad():
            net.head.bias.copy_(torch.as_tensor(bias, dtype=torch.float32))
    meta = {"spec": [list(s) for s in spec], "feature_groups": list(nn_model.FEATURE_GROUPS),
            "n_in": n_in, "n_out": nn_spec.n_outputs(spec), "hidden": [8],
            "dropout": 0.0, "in_dropout": 0.0, "agree_kappa": 1.0,
            "base_preset": "default", "embedding": None}
    return nn_model.NNModel(meta, [net], np.zeros(n_in), np.ones(n_in))


def test_network_and_ensemble():
    print("network + ensemble:")
    net = nn_model.NegaNet(10, 12)
    out = net(torch.randn(3, 10))
    check("zero-initialised head -> zero output", bool(torch.all(out == 0)))
    agree = [torch.full((1, 2), 1.0), torch.full((1, 2), 1.0)]
    disagree = [torch.tensor([[2.0, -2.0]]), torch.tensor([[-2.0, 2.0]])]
    check("agreeing members: plain mean of tanh",
          torch.allclose(nn_model.ensemble_s(agree), torch.tanh(torch.ones(1, 2))))
    check("opposing members shrink to 0",
          bool(torch.all(nn_model.ensemble_s(disagree).abs() < 1e-6)))


def test_save_load(tmp):
    print("save / load / discovery:")
    rng = np.random.default_rng(1)
    m = _untrained_model(n_in=6, bias=rng.uniform(-0.5, 0.5, 12))
    m.save(Path(tmp) / "session" / "model")
    back = nn_model.NNModel.load(Path(tmp) / "session")      # session dir resolves
    x = rng.normal(size=(4, 6))
    check("loaded model predicts identically",
          torch.allclose(m.predict_s(x), back.predict_s(x)))
    check("model name = its folder", back.name == "model")
    check("label <-> name", nn_spec.label_to_model(nn_spec.model_label("abc")) == "abc"
          and nn_spec.label_to_model("default") is None)


def test_process_roll_hook(tmp):
    print("process_roll(model=...) end-to-end:")
    paths = _make_roll(tmp, ORANGE_TINT, n=3, w=300, h=200)
    exif = {}
    frames0, _ = an.process_roll(paths, exif)
    ok0 = [f for f in frames0 if not f["error"]]
    check("synthetic orange roll analyses", len(ok0) == 3,
          str([f["error"] for f in frames0]))
    n_in = None
    # build the model with the REAL feature width
    lin = an.load_frame(paths[0], None)[1]
    ctx = nn_model.roll_context([np.zeros(9)])
    n_in = len(nn_model.frame_features(lin, ok0[0]["border"], ok0[0]["params"],
                                       nn_model.frame_meta(ok0[0], {}), ctx))
    zero = _untrained_model(n_in)
    frames1, _ = an.process_roll(paths, exif, model=zero)
    check("untrained model: params_hex byte-identical to analytical",
          [f["params_hex"] for f in frames1] == [f["params_hex"] for f in frames0])
    check("untrained model: nn provenance recorded",
          all("corrections" in (f.get("nn") or {}) for f in frames1))
    bias = np.zeros(12)
    bias[9] = 1.0                                  # exposure (log) correction
    moved = _untrained_model(n_in, bias=bias)
    frames2, _ = an.process_roll(paths, exif, model=moved)
    f0, f2 = frames0[0], frames2[0]
    check("model changes the params it corrects",
          f2["params"]["exposure"] != f0["params"]["exposure"]
          and f2["params"]["gamma"] == f0["params"]["gamma"],
          f"exposure {f0['params']['exposure']:.4f} -> {f2['params']['exposure']:.4f}")
    check("params_analytical keeps the analytical set",
          f2["params_analytical"]["exposure"] == f0["params"]["exposure"])
    check("params_hex encodes the corrected params",
          f2["params_hex"] == an.nm.encode_negadoctor_params(f2["params"]))
    sd = an.frame_session_dict(f2, {"winner_stem": None, "winner_rect": None})
    check("session dict carries nn + params_analytical",
          "nn" in sd and "params_analytical" in sd)
    bw_paths = _make_roll(tmp, BW_TINT, n=3)
    frames_bw, roll_bw = an.process_roll(bw_paths, exif, model=moved)
    check("B&W roll: model skipped, analytical kept",
          roll_bw and roll_bw["bw"]
          and all((f.get("nn") or {}).get("skipped") for f in frames_bw if not f["error"]))


def main():
    test_spec()
    test_apply_corrections()
    test_network_and_ensemble()
    with tempfile.TemporaryDirectory() as tmp:
        test_save_load(tmp)
    with tempfile.TemporaryDirectory() as tmp:
        test_process_roll_hook(tmp)
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

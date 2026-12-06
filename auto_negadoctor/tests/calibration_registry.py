"""The COMPLETE catalog of every algorithm tuning constant a calibration may fit.

A session's config picks a SUBSET of these under `fit.params` (fitting all of a
kind at once is infeasible — coordinate descent over dozens of constants with a
pipeline re-run per trial — so you compose the set you care about per session).
This file is the menu; the config is the order.

`run_calibration.py` builds an immutable `an.Tuning` per trial via `to_tuning()`
(DEFAULT_TUNING + the chosen overrides) and PASSES it into the analysis functions
(process_roll / estimate_vignette all take `cfg`). Because
no shared module state is mutated, independent trials (random_search) can run in
parallel threads. (`apply()`/`snapshot()`/`restore()` — the old global-setattr
path — remain as utilities but the runner no longer needs them.)

RECORD-ONLY: nothing here is written back to the source. A session records its
best values in `fitted_params.json`; the user adopts the good ones by hand.

Grouped by KIND = which metric/evaluator judges the constant (i.e. which output
it moves), NOT where it lives in the code. One kind is left:
  vignette   the roll-wide vignette estimator (judged by fit validity+residual).
(The film base and the crop are NN stages since 2026-12-04, the inversion since
2026-12-05 — their analytical kinds and constants were removed; the trainer kinds
film_base_nn / crop_nn / inversion_nn_direct train them.)

Tuple-valued constants would be exposed PER ELEMENT as `NAME[i]`. Integer
constants carry `"int": True`.

Fast vs full path (the runner dispatches automatically):
  - vignette: `VIG_FIT_PARAMS` only affect `fit_vignette_profile`, so the roll's
    radial envelope is captured from the TIFFs ONCE and only the profile fit
    re-runs (fast). The envelope-ACCUMULATION constants reshape the envelope, so
    they re-run the whole `estimate_vignette` on the TIFFs per trial (full).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import auto_negadoctor as an
import nega_model as nm
from common.calibration.registry import Registry

_MODULES = {"auto_negadoctor": an, "nega_model": nm}

# Vignette constants that affect ONLY fit_vignette_profile (envelope-fixture
# fast path; the rest reshape the envelope and need estimate_vignette on TIFFs).
VIG_FIT_PARAMS = ("VIG_MIN_STRENGTH", "VIG_PEAK_CENTER_FRAC", "VIG_TAIL_CUT_REL",
                  "VIG_TAIL_JUMP_MAX")


def P(lo, hi, step, integer=False, module="auto_negadoctor"):
    e = {"module": module, "range": [lo, hi], "grid_step": step}
    if integer:
        e["int"] = True
    return e


REGISTRY = {
    # ====================== VIGNETTE (roll-wide estimate) ===================
    "vignette": {
        # holder mask (detect_dark_border) — defines the valid region the
        # envelope accumulates over; the ONLY use of these (FULL path).
        "BORDER_DARK_THR":      P(0.005, 0.05, 0.005),
        "BORDER_PAD_FRAC":      P(0.0, 0.02, 0.002),
        "BORDER_MAX_FRAC":      P(0.04, 0.15, 0.01),
        # envelope accumulation (FULL path: estimate_vignette on TIFFs)
        "VIG_DOWNSAMPLE_FRAC":  P(0.002, 0.008, 0.001),
        "VIG_INSET_FRAC":       P(0.004, 0.03, 0.002),
        "VIG_BINS":             P(16, 48, 4, integer=True),
        "VIG_PROFILE_PCT":      P(80.0, 99.0, 1.0),
        "VIG_MIN_BIN_SAMPLES":  P(10, 50, 5, integer=True),
        # profile fit (FAST path: fit_vignette_profile on the captured envelope)
        "VIG_MIN_STRENGTH":     P(0.005, 0.06, 0.005),
        "VIG_PEAK_CENTER_FRAC": P(0.05, 0.30, 0.05),
        "VIG_TAIL_CUT_REL":     P(0.90, 0.995, 0.005),
        "VIG_TAIL_JUMP_MAX":    P(1.15, 3.0, 0.05),
    },
}


# The generic registry operations (fittable / current / snapshot / apply / restore
# / to_tuning) live in common/calibration/registry.py; this module owns only the
# REGISTRY menu + the fast-path tuple above. Bind the operations at module level so
# existing callers (`reg.fittable`, `reg.to_tuning`, …) are unchanged. `an._tuning`
# is duck-typed as the schema (its `.Tuning` is the per-trial cfg type).
_reg = Registry(REGISTRY, _MODULES, an._tuning, "auto_negadoctor")
fittable = _reg.fittable
kind_of = _reg.kind_of
current = _reg.current
snapshot = _reg.snapshot
apply = _reg.apply
restore = _reg.restore
to_tuning = _reg.to_tuning
_find = _reg._find
_parse = _reg._parse

"""NN inversion mode — the network, its inputs, its bounded corrections, and
saving / loading / running a trained model (specs/07_nn_inversion.md).

WHAT IT DOES. The analytical pipeline (auto_negadoctor.process_roll) still does
everything physical — vignette, crop, film base (Dmin), the wb/picker
measurements, the print tune — under a chosen BASE PRESET. A trained model then
predicts, PER FRAME, bounded CORRECTIONS to the final negadoctor params the user
annotates (wb_low, wb_high, D_max, offset, black, exposure, gamma, soft_clip). The
output layer starts at ZERO, so an untrained model == the analytical result
exactly; every departure is learned from the user's GT pictures (training lives
in tests/nn_train.py, through the differentiable render in nega_torch.py).

INPUTS (all resolution-independent; computed by the SAME functions at training
and at inference, so the two can never drift):
  density   what the negative contains — per-channel density-above-base
            (log10(Dmin/pix)) histograms + percentiles + channel-difference
            (cast) percentiles over the auto content crop
  analytic  the analytical params + its measurement intermediates (picked
            percentiles, neutral-patch found, wb fallbacks)
  render    statistics of the analytical PICTURE (luma percentiles, channel
            means, clip, shadow/highlight chroma) — what the network corrects
  roll      roll context (median density summary of the roll + this frame's
            deviation from it + scan-exposure ratio vs the base frame)
  embedding OPTIONAL scene descriptor: a frozen pretrained image encoder
            (torchvision) on the analytical POSITIVE thumbnail, PCA-compressed
            on the training rolls. Kept only when cross-validation shows it helps.

torch is imported here at module level; the analytical code imports this module
LAZILY (only when a model is selected), so darktable runs without torch.
"""

import json
import math
import os
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

import nega_model as nm
import nega_torch as nt

FEATURE_VERSION = 1
MODEL_FORMAT = 1

# feature sampling stride (fraction of frame width — resolution-independent;
# same density as the print tune's PRINT_TUNE_SUBSAMPLE_FRAC)
FEATURE_STRIDE_FRAC = 0.003
DENS_RANGE = (-0.2, 3.0)
DENS_BINS = 24
DENS_PCTS = (1, 5, 25, 50, 75, 95, 99)
CAST_PCTS = (10, 50, 90)
RENDER_PCTS = (1, 5, 25, 50, 75, 95, 99, 99.9)
DENS_SUMMARY_PCTS = (10, 50, 90)

FEATURE_GROUPS = ("density", "analytic", "render", "roll")
SOFT_CLIP_TRAIN_RANGE = (0.05, 1.0)

# The correction catalog + spec helpers are torch-free (nn_spec.py) so the
# calibration manager can show the inversion_nn kind without torch installed.
from nn_spec import (MODELS_DIR, PARAM_CATALOG, PARAM_ORDER,  # noqa: E402,F401
                     list_models, n_outputs, param_spec, resolve_model_dir)

_RANGES = {
    "D_max": nm.DMAX_RANGE, "offset": nm.OFFSET_RANGE, "black": nm.BLACK_RANGE,
    "exposure": nm.EXPOSURE_RANGE, "gamma": nm.GAMMA_RANGE,
    "soft_clip": SOFT_CLIP_TRAIN_RANGE,
}


def apply_corrections(base, s, spec, leak=nt.DEFAULT_LEAK):
    """Batched params = analytical `base` (tensor dict) corrected by `s` (B, n_out)
    in [-1, 1] (the tanh of the network output, possibly ensemble-averaged).
    s == 0 reproduces `base` exactly (for normalized analytical wb)."""
    P = dict(base)
    col = 0
    for name, kind, lo, hi in spec:
        width = 3 if kind == "wbchroma" else 1
        sv = s[:, col:col + width]
        col += width
        delta = torch.where(sv >= 0, sv * hi, sv * (-lo))
        if kind == "wbchroma":
            d = delta - delta.mean(dim=1, keepdim=True)
            wb = base[name] * torch.exp(d)
            wb = (wb / wb.max(dim=1, keepdim=True).values if name == "wb_low"
                  else wb / wb.min(dim=1, keepdim=True).values)
            P[name] = nt.clamp_leak(wb, nm.WB_RANGE[0], nm.WB_RANGE[1], leak)
        else:
            d = delta[:, 0]
            v = base[name] * torch.exp(d) if kind == "log" else base[name] + d
            lo_r, hi_r = _RANGES[name]
            P[name] = nt.clamp_leak(v, lo_r, hi_r, leak)
    return P


# ---------------------------------------------------------------------------
# Features (numpy; shared by training prep and production inference)
# ---------------------------------------------------------------------------

def crop_rows(lin, border, frac=FEATURE_STRIDE_FRAC):
    """Strided (N,3) rows of `lin` inside the (l, t, r, b) border."""
    l, t, r, b = border
    h, w = lin.shape[:2]
    s = max(1, int(round(w * frac)))
    return np.asarray(lin[t:h - b:s, l:w - r:s], dtype=np.float64).reshape(-1, 3)


def _density(rows, dmin):
    return np.log10(np.asarray(dmin[:3], np.float64)
                    / np.maximum(rows, nm.THR))


def density_summary(lin, border, dmin):
    """Per-channel density percentiles (DENS_SUMMARY_PCTS) over the content crop —
    the per-frame source of the ROLL context (median over the roll)."""
    rows = crop_rows(lin, border)
    if rows.size == 0:
        return np.zeros(3 * len(DENS_SUMMARY_PCTS))
    d = _density(rows, dmin)
    return np.percentile(d, DENS_SUMMARY_PCTS, axis=0).T.reshape(-1)


def roll_context(summaries):
    """Median of the frames' density summaries (frames that errored are skipped
    by the caller)."""
    if not summaries:
        return np.zeros(3 * len(DENS_SUMMARY_PCTS))
    return np.median(np.stack(summaries), axis=0)


def _density_group(rows, dmin):
    d = _density(rows, dmin)
    hist = [np.histogram(d[:, c], bins=DENS_BINS, range=DENS_RANGE)[0]
            for c in range(3)]
    hist = np.concatenate(hist).astype(np.float64) / max(1, d.shape[0])
    pct = np.percentile(d, DENS_PCTS, axis=0).T.reshape(-1)
    cast = np.concatenate([np.percentile(d[:, 0] - d[:, 1], CAST_PCTS),
                           np.percentile(d[:, 1] - d[:, 2], CAST_PCTS)])
    tails = np.array([np.mean(d.min(axis=1) < 0.0), np.mean(d.max(axis=1) > 2.5)])
    return np.concatenate([hist, pct, cast, tails])


def _render_group(rows, params):
    work = nm.render_negadoctor(rows, params)
    srgb = nm.working_to_srgb(work)
    lum = srgb @ nm._LUMA_W
    pct = np.percentile(lum, RENDER_PCTS)
    means = srgb.mean(axis=0)
    clip = np.mean((work >= nt.CLIP_OUT_THR).any(axis=1))
    lo_t, hi_t = np.percentile(lum, (10, 90))
    dark, bright = srgb[lum <= lo_t], srgb[lum >= hi_t]
    sh = (dark.mean(axis=0) - dark.mean()) if dark.size else np.zeros(3)
    hl = (bright.mean(axis=0) - bright.mean()) if bright.size else np.zeros(3)
    return np.concatenate([pct, means, [clip], sh, hl])


def _analytic_group(params, meta):
    p = params
    dmin = np.asarray(p["Dmin"][:3], np.float64)
    pmin = np.log10(dmin / np.maximum(np.asarray(meta.get("picked_min")
                                                 or dmin, np.float64), nm.THR))
    pmax = np.log10(dmin / np.maximum(np.asarray(meta.get("picked_max")
                                                 or dmin, np.float64), nm.THR))
    return np.concatenate([
        np.log(np.asarray(p["wb_low"][:3], np.float64)),
        np.log(np.asarray(p["wb_high"][:3], np.float64)),
        [math.log(p["D_max"]), p["offset"], p["black"], math.log(p["exposure"]),
         math.log(p["gamma"]), p["soft_clip"]],
        pmin, pmax,
        [float(bool(meta.get("highlight_found"))),
         float(bool(meta.get("fallback_wb_low"))),
         float(bool(meta.get("fallback_wb_high"))),
         float(bool(meta.get("bw")))],
    ])


def frame_meta(fr, roll):
    """The frame/roll facts the features read (works on a process_roll frame dict
    + its roll dict, in production AND in training prep)."""
    roll = roll or {}
    wf = roll.get("winner_factor") or 0.0
    ef = fr.get("exposure_factor") or 0.0
    return {
        "picked_min": fr.get("picked_min"), "picked_max": fr.get("picked_max"),
        "highlight_found": bool(fr.get("highlight_patch")),
        "fallback_wb_low": fr.get("fallback_wb_low", False),
        "fallback_wb_high": fr.get("fallback_wb_high", False),
        "bw": bool(roll.get("bw")),
        "exposure_ratio": (ef / wf) if (wf > 0 and ef > 0) else 1.0,
    }


def frame_features(lin, border, params, meta, roll_ctx, groups=FEATURE_GROUPS):
    """One frame's feature vector (np.float64) over the given border, in the fixed
    FEATURE_GROUPS order (only the requested groups)."""
    rows = crop_rows(lin, border)
    dmin = params["Dmin"]
    parts = []
    for g in FEATURE_GROUPS:
        if g not in groups:
            continue
        if g == "density":
            parts.append(_density_group(rows, dmin))
        elif g == "analytic":
            parts.append(_analytic_group(params, meta))
        elif g == "render":
            parts.append(_render_group(rows, params))
        elif g == "roll":
            summ = density_summary(lin, border, dmin)
            ctx = np.asarray(roll_ctx, np.float64)
            parts.append(np.concatenate([ctx, summ - ctx,
                                         [math.log(meta.get("exposure_ratio")
                                                   or 1.0)]]))
    return np.concatenate(parts) if parts else np.zeros(0)


def jitter_border(border, shape, rng, max_frac=0.08):
    """A random SUB-crop of the content border (each edge pulled in by up to
    max_frac of its dimension) — the training-time view augmentation: the user's
    choice for the frame must not hinge on exactly where the crop edge sits."""
    h, w = shape[:2]
    l, t, r, b = border
    dl, dr = (rng.uniform(0, max_frac, 2) * w).astype(int)
    dt, db = (rng.uniform(0, max_frac, 2) * h).astype(int)
    return (l + dl, t + dt, r + dr, b + db)


# ---------------------------------------------------------------------------
# Thumbnails + the optional frozen image encoder (scene descriptor)
# ---------------------------------------------------------------------------

THUMB_SIZE = 224
_LETTERBOX_RGB = (124, 116, 104)        # ImageNet mean (neutral for the encoder)
_IMNET_MEAN = (0.485, 0.456, 0.406)
_IMNET_STD = (0.229, 0.224, 0.225)


def thumbnail(lin, border, params, size=THUMB_SIZE, flip=False, crop=None,
              exposure_mul=1.0):
    """The analytical POSITIVE as the encoder sees it: content crop (optionally a
    sub-crop / flip / exposure-jittered render for augmentation), area-downsampled
    so the long side is `size`, rendered through darktable's colorout to sRGB8,
    letterboxed to size x size. NEVER rendered from GT params (that would leak
    the answer into the input)."""
    b = crop if crop is not None else border
    l, t, r, bb = b
    h, w = lin.shape[:2]
    reg = np.asarray(lin[t:h - bb, l:w - r], dtype=np.float32)
    if reg.size == 0:
        return np.full((size, size, 3), _LETTERBOX_RGB, np.uint8)
    rh, rw = reg.shape[:2]
    scale = size / max(rh, rw)
    nw, nh = max(1, int(round(rw * scale))), max(1, int(round(rh * scale)))
    small = cv2.resize(reg, (nw, nh), interpolation=cv2.INTER_AREA)
    p = dict(params, exposure=params["exposure"] * exposure_mul)
    img = nm.render_negadoctor_srgb8(small.astype(np.float64), p)
    if flip:
        img = img[:, ::-1]
    out = np.empty((size, size, 3), np.uint8)
    out[:] = _LETTERBOX_RGB
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = img
    return out


def negative_thumbnail(lin, border, size=THUMB_SIZE):
    """The RAW NEGATIVE as an encoder would see it (no inversion) — only for the
    embedding sanity check that motivated using the positive."""
    l, t, r, bb = border
    h, w = lin.shape[:2]
    reg = np.asarray(lin[t:h - bb, l:w - r], dtype=np.float32)
    rh, rw = reg.shape[:2]
    scale = size / max(rh, rw)
    nw, nh = max(1, int(round(rw * scale))), max(1, int(round(rh * scale)))
    small = cv2.resize(reg, (nw, nh), interpolation=cv2.INTER_AREA)
    small = small / max(float(np.percentile(small, 99.5)), 1e-6)
    img = (nm.working_to_srgb(small) * 255 + 0.5).astype(np.uint8)
    out = np.empty((size, size, 3), np.uint8)
    out[:] = _LETTERBOX_RGB
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = img
    return out


BACKBONES = ("convnext_tiny", "resnet50", "efficientnet_b0")


class Backbone:
    """A frozen torchvision ImageNet encoder returning its pooled feature vector
    (no classifier, no text, no judgement — just numbers). Weights download once
    into the torch hub cache."""

    def __init__(self, name="convnext_tiny", device="cpu"):
        import torchvision.models as tvm
        self.name = name
        self.device = torch.device(device)
        if name == "convnext_tiny":
            m = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
            m.classifier[2] = nn.Identity()
        elif name == "resnet50":
            m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
            m.fc = nn.Identity()
        elif name == "efficientnet_b0":
            m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
            m.classifier = nn.Identity()
        else:
            raise ValueError(f"unknown backbone {name!r} (known: {BACKBONES})")
        self.model = m.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._mean = torch.tensor(_IMNET_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(_IMNET_STD, device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def embed(self, images, batch=32):
        """images: list/array of (S,S,3) uint8 -> (n, D) float32 numpy."""
        out = []
        for i in range(0, len(images), batch):
            x = torch.from_numpy(np.stack(images[i:i + batch])).to(self.device)
            x = x.permute(0, 3, 1, 2).float() / 255.0
            x = (x - self._mean) / self._std
            out.append(self.model(x).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


# ---------------------------------------------------------------------------
# The network
# ---------------------------------------------------------------------------

class NegaNet(nn.Module):
    """MLP: [Dropout] -> (Linear, LayerNorm, GELU, Dropout) x len(hidden) ->
    Linear head initialised to ZERO (untrained model == analytical result).
    Returns raw outputs; the caller takes tanh to get corrections in [-1, 1]."""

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


def ensemble_s(raws, kappa=1.0):
    """Combine ensemble members' raw outputs (list of (B, n_out)) into one
    correction s in [-1, 1]: the mean of tanh, SHRUNK toward 0 (= the analytical
    value) where the members disagree: s * m²/(m² + kappa·var). One member or
    kappa=0 -> plain mean."""
    S = torch.stack([torch.tanh(r) for r in raws])
    m = S.mean(dim=0)
    if S.shape[0] < 2 or kappa <= 0:
        return m
    v = S.var(dim=0, unbiased=True)
    return m * (m * m) / (m * m + kappa * v + 1e-12)


# ---------------------------------------------------------------------------
# A trained model: save / load / predict
# ---------------------------------------------------------------------------

class NNModel:
    """Everything needed to turn analytical frames into corrected params:
    the correction spec, feature standardization, optional embedding PCA, and the
    ensemble members' weights. `meta` is JSON (model.json); tensors go to
    weights.pt."""

    def __init__(self, meta, members, feat_mean, feat_std, pca=None):
        self.meta = meta
        self.spec = [tuple(s) for s in meta["spec"]]
        self.groups = tuple(meta["feature_groups"])
        self.embedding = meta.get("embedding") or None   # {"backbone", "dims"}
        self.members = members                           # [NegaNet]
        self.feat_mean = np.asarray(feat_mean, np.float64)
        self.feat_std = np.asarray(feat_std, np.float64)
        self.pca = pca                                   # {"mean", "comp", "scale"}
        self.kappa = float(meta.get("agree_kappa", 1.0))
        self._backbone = None
        self._lock = threading.Lock()
        self.device = torch.device("cpu")

    # -- persistence -------------------------------------------------------
    def save(self, out_dir):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        meta = dict(self.meta, format=MODEL_FORMAT, feature_version=FEATURE_VERSION)
        (out / "model.json").write_text(json.dumps(meta, indent=2))
        blob = {"members": [m.state_dict() for m in self.members],
                "feat_mean": torch.tensor(self.feat_mean),
                "feat_std": torch.tensor(self.feat_std)}
        if self.pca:
            blob["pca"] = {k: torch.tensor(v) for k, v in self.pca.items()}
        torch.save(blob, out / "weights.pt")
        return out

    @classmethod
    def load(cls, model_dir, device=None):
        d = resolve_model_dir(model_dir)
        meta = json.loads((d / "model.json").read_text())
        if meta.get("feature_version") != FEATURE_VERSION:
            raise ValueError(f"model {d} was trained on feature version "
                             f"{meta.get('feature_version')}, this code computes "
                             f"{FEATURE_VERSION} — retrain it")
        blob = torch.load(d / "weights.pt", map_location="cpu", weights_only=True)
        n_in, n_out = meta["n_in"], meta["n_out"]
        members = []
        for sd in blob["members"]:
            net = NegaNet(n_in, n_out, tuple(meta["hidden"]), meta["dropout"],
                          meta.get("in_dropout", 0.0))
            net.load_state_dict(sd)
            members.append(net.eval())
        pca = ({k: v.numpy() for k, v in blob["pca"].items()}
               if "pca" in blob else None)
        m = cls(meta, members, blob["feat_mean"].numpy(), blob["feat_std"].numpy(),
                pca)
        m.to(device or os.environ.get("NEGA_NN_DEVICE", "cpu"))
        m.path = d
        return m

    def to(self, device):
        self.device = torch.device(device)
        for net in self.members:
            net.to(self.device)
        return self

    @property
    def name(self):
        return getattr(self, "path", Path("model")).name

    @property
    def base_preset(self):
        return self.meta.get("base_preset")

    # -- inference ---------------------------------------------------------
    def _embed(self, thumbs):
        if self._backbone is None:
            self._backbone = Backbone(self.embedding["backbone"], self.device)
        e = self._backbone.embed(thumbs).astype(np.float64)
        z = (e - self.pca["mean"]) @ self.pca["comp"].T
        return z / self.pca["scale"]

    def inputs(self, feats, emb=None):
        """Standardized network input (n, n_in) from raw features (+ PCA embedding)."""
        x = (np.asarray(feats, np.float64) - self.feat_mean) / self.feat_std
        x = np.clip(x, -5.0, 5.0)
        if emb is not None:
            x = np.concatenate([x, np.clip(emb, -5.0, 5.0)], axis=1)
        return x

    @torch.no_grad()
    def predict_s(self, x):
        xt = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        return ensemble_s([net(xt) for net in self.members], self.kappa)

    def correct(self, base_params_list, s):
        P0 = nt.params_to_tensors(base_params_list, device=s.device)
        P = apply_corrections(P0, s.float(), self.spec, leak=0.0)
        out = []
        for i, base in enumerate(base_params_list):
            p = dict(base)
            p.update(nt.tensors_to_params(P, i))
            out.append(p)
        return out

    def predict_frame(self, lin, border, params, meta, roll_ctx):
        """Corrected params for ONE analytical frame (thread-safe). Returns
        (params, info) where info lists the applied corrections."""
        feats = frame_features(lin, border, params, meta, roll_ctx, self.groups)
        with self._lock:
            emb = None
            if self.embedding:
                emb = self._embed([thumbnail(lin, border, params)])
            s = self.predict_s(self.inputs(feats[None], emb))
            corrected = self.correct([params], s)[0]
        info = {"model": self.name,
                "corrections": {k: round(corrected[k] - params[k], 5)
                                if not isinstance(params[k], list) else
                                [round(a - b, 5) for a, b in zip(corrected[k],
                                                                 params[k])]
                                for k, _kind, _lo, _hi in self.spec}}
        return corrected, info

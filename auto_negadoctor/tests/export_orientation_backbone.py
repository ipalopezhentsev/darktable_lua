"""Export the orientation model's frozen ImageNet BACKBONE to ONNX — run once.

The orientation model (orientation_nn.py, specs/11_nn_orientation.md) is a
pretrained MobileNet-v3-large (torchvision, ImageNet weights, never trained
further) + a small classifier trained on your marked frames. darktable runs need
no torch: OpenCV's dnn module (cv2.dnn, already a dependency) runs the backbone
from the ONNX file this script writes into presets/backbones/.

Every orientation model records the file's SHA-256 and refuses to run on another
file, so this script NEVER overwrites an existing backbone (--force does, and
then every model trained on the old file must be retrained).

Needs torch + torchvision (the `nn` group) and, at export time only, the onnx
exporter packages, pulled into a throwaway environment (pyproject.toml and
uv.lock unchanged):

  uv run --group nn --with onnx --with onnxscript python \
      auto_negadoctor/tests/export_orientation_backbone.py [--force]

It checks cv2.dnn's features against torch on a landscape and a portrait batch
and prints the file's SHA-256.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent.parent))   # repo root -> common
sys.path.insert(0, str(TESTS_DIR.parent))

import orientation_nn as onn  # noqa: E402

# name -> torchvision constructor of the feature trunk (no classifier head)
BACKBONES = {
    "mobilenet_v3_large_imagenet1k_v2": lambda tvm: tvm.mobilenet_v3_large(
        weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2).features,
}


def export(name, force=False):
    import torch
    import torchvision
    path = onn.BACKBONE_DIR / f"{name}.onnx"
    if path.exists() and not force:
        raise SystemExit(f"{path} exists — models record its SHA-256; --force "
                         "re-exports (then retrain every orientation model)")
    net = BACKBONES[name](torchvision.models).eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    x = torch.zeros(1, 3, onn.INPUT_SHORT, onn.INPUT_LONG)
    torch.onnx.export(net, (x,), str(path), dynamo=False, opset_version=17,
                      input_names=["x"], output_names=["f"],
                      dynamic_axes={"x": {0: "n", 2: "h", 3: "w"},
                                    "f": {0: "n", 2: "fh", 3: "fw"}})
    rng = np.random.default_rng(0)
    bb = onn.Backbone(path)
    worst = 0.0
    for shape in ((2, 3, onn.INPUT_SHORT, onn.INPUT_LONG),
                  (2, 3, onn.INPUT_LONG, onn.INPUT_SHORT)):
        xb = rng.normal(size=shape).astype(np.float32)
        with torch.no_grad():
            ref = net(torch.from_numpy(xb)).numpy()
        got = bb.feature_maps(xb)
        d = float(np.abs(got - ref).max())
        worst = max(worst, d)
        print(f"  {shape}: cv2.dnn vs torch max |diff| {d:.2e} "
              f"(feature scale {np.abs(ref).max():.2f})")
    if worst > 1e-3:
        raise SystemExit(f"cv2.dnn disagrees with torch ({worst:.2e}) — not usable")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)\nsha256 {sha}")
    return path, sha


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default=onn.DEFAULT_BACKBONE, choices=sorted(BACKBONES))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    export(a.name, a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())

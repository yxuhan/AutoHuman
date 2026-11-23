"""CLI for the offline learned eye-crease detector."""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from .detector import EyeCreaseDetector, DETECTOR_ID, CHECKPOINT_SHA256, file_sha256, render_overlay


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="directory containing identity_mesh_unlit.png, solved_lids.json, reference.json",
    )
    p.add_argument("--output", type=Path, required=True, help="curves.json destination")
    p.add_argument("--checkpoint", type=Path, default=Path("models/eye_crease/best.pt"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--expect-detector-id")
    p.add_argument(
        "--overlay",
        type=Path,
        help="optional overlay destination; default output directory/overlay.png",
    )
    a = p.parse_args(argv)
    if a.expect_detector_id and a.expect_detector_id != DETECTOR_ID:
        p.error(f"unsupported detector id {a.expect_detector_id!r}; expected {DETECTOR_ID}")
    root = a.input_dir
    image_path = root / "identity_mesh_unlit.png"
    lids_path = root / "solved_lids.json"
    ref_path = root / "reference.json"
    for f in (image_path, lids_path, ref_path):
        if not f.is_file():
            p.error(f"missing required input: {f}")
    try:
        with Image.open(image_path) as im:
            rgb = np.asarray(im.convert("RGB"))
            iw, ih = im.size
        lids = json.loads(lids_path.read_text(encoding="utf8"))
        width, height = int(lids["width"]), int(lids["height"])
        if (width, height) != (iw, ih):
            raise ValueError(
                f"solved_lids dimensions {(width, height)} do not match PNG {(iw, ih)}"
            )
        curves = lids["curves"]
        rim = {}
        for side in ("l", "r"):
            key = f"crv_lid_upper_{side}"
            if key not in curves:
                raise ValueError(f"missing {key}")
            rim[side] = np.asarray(curves[key], dtype=np.float64)
            if rim[side].ndim != 2 or rim[side].shape[1] != 2:
                raise ValueError(f"{key} must be an Nx2 array")
        model = EyeCreaseDetector(a.checkpoint, a.device)
        pred = {}
        valid = {}
        gaps = {}
        for side in ("l", "r"):
            pred[side], valid[side], gaps[side] = model.predict(rgb, side, rim[side])
        a.output.parent.mkdir(parents=True, exist_ok=True)
        overlay = a.overlay or a.output.parent / "overlay.png"
        render_overlay(rgb, rim, pred, overlay)
        result = {
            "detector_id": DETECTOR_ID,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "reference_sha256": file_sha256(ref_path),
            "image_sha256": file_sha256(image_path),
            "landmarks_sha256": file_sha256(lids_path),
            "width": width,
            "height": height,
            "curves": {
                f"crv_eyecrease_{s}": [
                    x.tolist() if np.isfinite(x).all() else None for x in pred[s]
                ]
                for s in ("l", "r")
            },
            "valid": {s: valid[s].tolist() for s in ("l", "r")},
            "gap_w": {
                s: [float(x) if np.isfinite(x) else None for x in gaps[s]] for s in ("l", "r")
            },
            "overlay": overlay.name,
        }
        a.output.write_text(
            json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf8"
        )
        print(
            json.dumps(
                {
                    "output": str(a.output),
                    "overlay": str(overlay),
                    "detector_id": DETECTOR_ID,
                    "valid": {s: int(valid[s].sum()) for s in ("l", "r")},
                },
                separators=(",", ":"),
            )
        )
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as e:
        p.error(str(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())

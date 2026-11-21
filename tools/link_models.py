"""Link available models into third-party runtime paths.

The command is incremental: existing correct links are kept, missing models are
reported, and regular existing files are never replaced. Use --strict in CI or
before starting a stage that requires every model.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "models/DAViD/foreground-segmentation-model-vitl16_384.onnx": (
        "external/STFR/matting/model/foreground-segmentation-model-vitl16_384.onnx",
        "external/OpenDelight/matting/model/foreground-segmentation-model-vitl16_384.onnx",
    ),
    "models/OpenDelight/base_delight_network.pth": (
        "external/OpenDelight/pretrained/opendelight/base_delight_network.pth",
    ),
    "models/OpenDelight/unet_enhancer.pth": (
        "external/OpenDelight/pretrained/opendelight/unet_enhancer.pth",
    ),
    "models/FLAME/2020/generic_model.pkl": (
        "external/STFR/registration/align/AlbedoMMFitting/data/FLAME2020/generic_model.pkl",
    ),
    # RealDenseFace and user-provided model files are consumed directly from models/.
    "models/realdenseface/realdenseface/vitb.pth": (),
    "models/realdenseface/facebox/face_box.pth": (),
    "models/realdenseface/flame/flame_assets.npz": (),
    "models/realdenseface/flame/flame2023.pkl": (),
    "models/realdenseface/FLAME_masks.pkl": (),
    "models/Qwen-Image-2.1-Turbo/model_index.json": (),
    "models/Qwen3.5-9B/config.json": (),
    "models/metahuman_diffusion/best_ema.pth": (),
    "models/metahuman_rcan/model_best.pt": (),
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inspect(source_name: str, target_name: str | None) -> str:
    source = ROOT / source_name
    target = ROOT / target_name if target_name else None
    if not source.is_file():
        return f"MISSING MODEL  {source_name}"
    if target is None:
        return f"AVAILABLE      {source_name}"
    if target.is_symlink():
        if target.resolve() == source.resolve():
            return f"LINK EXISTS    {target_name}"
        return f"CONFLICT LINK  {target_name} -> {target.resolve()}"
    if target.exists():
        if target.is_file() and digest(target) == digest(source):
            return f"FILE EXISTS    {target_name} (same content; kept)"
        return f"CONFLICT FILE  {target_name}"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(os.path.relpath(source, target.parent))
    return f"LINKED         {target_name} -> {source_name}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Report only; do not create links")
    parser.add_argument("--strict", action="store_true", help="Exit nonzero for missing models or conflicts")
    args = parser.parse_args()
    missing = []
    conflicts = []
    for source, targets in MODELS.items():
        if not (ROOT / source).is_file():
            missing.append(source)
            print(f"MISSING MODEL  {source}")
            continue
        if not targets:
            print(f"AVAILABLE      {source}")
            continue
        for target in targets:
            if args.check:
                if not (ROOT / target).is_symlink() or (ROOT / target).resolve() != (ROOT / source).resolve():
                    print(f"NEEDS LINK     {target} -> {source}")
                else:
                    print(f"LINK EXISTS    {target}")
                continue
            result = inspect(source, target)
            print(result)
            if result.startswith("CONFLICT"):
                conflicts.append(target)
    if missing:
        print("\nMissing models:")
        for name in missing:
            print(f"  - {name}")
    if conflicts:
        print("\nConflicting runtime paths (not changed):")
        for name in conflicts:
            print(f"  - {name}")
    if args.strict and (missing or conflicts):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

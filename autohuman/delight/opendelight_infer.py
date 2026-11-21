"""Integrate an operator-installed OpenDelight checkout with calibrated AutoHuman views.

Model, detector, tensor conversion and warp implementations remain upstream. The
adapter runs matting on the requested physical GPU and records each *actual*
detector homography for the native/solved side-by-side comparison.
"""

import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from autohuman.shared import read, sha, write


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", required=True, type=Path)
    p.add_argument("--save_root", required=True, type=Path)
    p.add_argument("--device", default="0", type=int, help="Physical CUDA device")
    p.add_argument("--img_size", default=512, type=int)
    p.add_argument("--border_scale", default=0.85, type=float)
    p.add_argument("--data_idx", default=0, type=int)
    p.add_argument("--skin_mask", default=1, type=int, choices=(0, 1))
    p.add_argument("--use_enhancer", default=1, type=int, choices=(0, 1))
    p.add_argument("--alignment-only", action="store_true")
    return p


def load_backend(root, argv):
    script = root / "test.py"
    if not script.is_file():
        raise FileNotFoundError(f"Install the pinned OpenDelight checkout at {root}")
    # Upstream parses argv and resolves its checkpoint paths on import.
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.argv[:] = [str(script), *argv]
    spec = importlib.util.spec_from_file_location("autohuman_opendelight_backend", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_delight_model(backend, device):
    from encoder import mae_mix_encoder
    from unittest.mock import patch

    # The release checkpoint strictly restores the entire encoder after construction.
    with patch.object(mae_mix_encoder, 'load_part_mae_model', lambda path, model: model):
        return backend.create_model(device)


def matting_command(root, images, masks, device):
    return [
        sys.executable,
        str(root / "matting/run_matting.py"),
        "--input_root",
        str(images),
        "--output_root",
        str(masks),
        "--device",
        str(device),
    ]


def remove_light(backend, rgb, alpha, transform, model, encoder, enhancer, options):
    import torch
    from torch.nn.functional import interpolate

    device = "cuda:0"  # physical index already selected before importing torch
    alpha_tensor = backend.cv2_to_torch(alpha, device)
    observed = backend.cv2_to_torch(rgb, device) * alpha_tensor
    with torch.inference_mode():
        condition = torch.tensor([options.data_idx]) if encoder == "mae_mix" else None
        prediction = model(interpolate(observed, size=(512, 512), mode="bicubic"), condition)
        prediction = interpolate(prediction, size=observed.shape[-2:], mode="bicubic")
        if enhancer is not None:
            prediction = enhancer(torch.cat((prediction, observed), dim=1))["diffuse"]
        color, _ = backend.inv_align_ffhq(backend.torch_to_cv2(prediction), transform)
        mask, inside = backend.inv_align_ffhq(alpha, transform)
        mask = backend.cv2_to_torch(mask, device)[:, :1] * backend.cv2_to_torch(inside[..., None], device)
        return torch.cat((backend.cv2_to_torch(color, device), mask), dim=1)


def main():
    args = parser().parse_args()
    images, output = args.data_root.resolve(strict=True), args.save_root.resolve()
    root = ROOT / "external/OpenDelight"
    # test.py and the matting CLI each independently set CUDA_VISIBLE_DEVICES.
    # Both need the physical index, never the logical cuda:0 of this process.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    argv = ["--data_root", str(images), "--save_root", str(output)]
    for key in ("device", "img_size", "border_scale", "data_idx", "skin_mask", "use_enhancer"):
        argv.extend(("--" + key, str(getattr(args, key))))
    backend = load_backend(root, argv)
    dest = output / "opendelight"
    masks = dest / "mat"
    detector = backend.LandmarksDetectorIBug(device="cuda")
    if not args.alignment_only:
        from torchvision.utils import save_image

        model, encoder = load_delight_model(backend, "cuda")
        subprocess.run(matting_command(root, images, masks, args.device), cwd=root / "matting", check=True)
        if args.skin_mask:
            backend.skin_mask_image(detector)
        enhancer = backend.create_enhancer("cuda") if args.use_enhancer else None
    for source in sorted(images.iterdir()):
        target = dest / "alignment" / (source.stem + ".json")
        if args.alignment_only and target.is_file():
            if read(target)["source_sha256"] != sha(source):
                raise ValueError(f"Saved alignment belongs to different pixels: {source}")
            continue
        aligned, alpha, transform = backend.align_image(str(source), str(masks / source.name), detector)
        write(
            target,
            {
                "H": transform["H"].tolist(),
                "orig_size": list(transform["orig_size"]),
                "source_sha256": sha(source),
                "output_size": args.img_size,
                "border_scale": args.border_scale,
                "provenance": "recovered_same_OpenDelight_detector"
                if args.alignment_only
                else "original_OpenDelight_inference",
            },
        )
        if not args.alignment_only:
            save_image(
                remove_light(backend, aligned, alpha, transform, model, encoder, enhancer, args),
                dest / "delight" / source.name,
            )


if __name__ == "__main__":
    main()

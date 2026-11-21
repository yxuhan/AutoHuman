"""Native UV observation domain and patch-aligned WildCap crop."""

from pathlib import Path

import numpy as np
from PIL import Image
from autohuman.shared import ROOT, read, write

ATLAS = 1024
PATCH = 64
SCALE = 4


def material_settings(server, native_overrides, mesh):
    """Resolve operator-provided resources without requiring them in delight-only mode."""
    defaults = read(Path(__file__).with_name("settings.json"))
    completion = server.get("texture_completion", {})
    cfg = {
        **defaults,
        **{k: completion[k] for k in ("diffuse_database", "normal_database", "poisson_backend") if k in completion},
        **(native_overrides or {}),
    }
    for key in (
        "diffusion_config",
        "diffusion_weights",
        "rcan_weights",
        "normal_database",
        "diffuse_database",
        "mask",
        "eyelid_mask",
        "init_normal",
        "loss_exclusion",
    ):
        cfg[key] = str((ROOT / cfg[key]).resolve())
    if cfg["poisson_backend"] == "auto":
        # The portable backend doesn't require a compiled OpenMP extension.
        cfg["poisson_backend"] = "opencv"
    if cfg["poisson_backend"] not in ("fpie-openmp", "opencv"):
        raise ValueError("poisson_backend must be opencv, auto or fpie-openmp")
    return {**cfg, "mesh": str(Path(mesh).resolve()), "python": server["paths"]["reflectance_python"]}


def prepare_wildcap_crop(source, output):
    config = read(source / "manifest.json")
    domain = face_domain(config["mask"], ATLAS)
    box = bounding_box(domain)
    config["bbox_xyxy"] = list(box)
    for name in ("observed_lr.png", "solve_mask_lr.png"):
        with Image.open(source / name) as image:
            if image.size != (ATLAS, ATLAS):
                raise ValueError(f"Expected 1K atlas: {name}")
            image.crop(box).save(output / name)
    with Image.open(config["init_normal"]) as normal:
        normal.convert("RGB").resize((ATLAS, ATLAS), Image.Resampling.BOX).crop(box).save(
            output / "init_normal_lr.png"
        )
    Image.fromarray(domain.astype(np.uint8) * 255).crop(box).save(output / "generic_mask_crop.png")
    write(output / "manifest.json", config)


def face_domain(path, size):
    image = Image.open(path).convert("L")
    if image.width != image.height:
        raise ValueError("MetaHuman UV mask must be square")
    image = image.point(lambda value: 255 if value >= 128 else 0)
    return np.asarray(image.resize((size, size), Image.Resampling.BOX)) >= 128


def tight_bounding_box(mask):
    y, x = np.nonzero(mask)
    if not x.size:
        raise ValueError("Empty MetaHuman UV mask")
    return int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1


def bounding_box(mask):
    x0, y0, x1, y1 = tight_bounding_box(mask)
    margin = 64
    left = (x0 - margin) // PATCH * PATCH
    top = (y0 - margin) // PATCH * PATCH
    right = (x1 + margin + PATCH - 1) // PATCH * PATCH
    bottom = (y1 + margin + PATCH - 1) // PATCH * PATCH
    if left < 0 or top < 0 or right > mask.shape[1] or bottom > mask.shape[0]:
        raise ValueError("The 64px margin and patch-aligned crop must fit the UV atlas")
    # Inference tiles are crop-local. Only the crop dimensions need to be
    # multiples of PATCH, so vertical slack can be removed from both sides.
    shrink = bottom - top - (right - left)
    top_slack = y0 - margin - top
    bottom_slack = bottom - y1 - margin
    if 0 < shrink <= top_slack + bottom_slack:
        trim_top = min(top_slack, max(shrink // 2, shrink - bottom_slack))
        top += trim_top
        bottom -= shrink - trim_top
    return left, top, right, bottom

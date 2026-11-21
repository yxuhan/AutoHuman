"""Complete the native full atlas using paired MetaHuman diffuse/normal donors."""


import cv2
import numpy as np
from PIL import Image

from autohuman.support.completion import complete, database, rank_candidates, rgb
from autohuman.support.mesh_utils import load_obj
from autohuman.reflectance.domain import ATLAS, SCALE, face_domain
from autohuman.shared import sha


def select_donor(base_colors, normals, observed):
    colors = database(base_colors)
    normal_maps = database(normals)
    if not colors:
        raise FileNotFoundError(f"No base color maps in {base_colors}")
    if colors.keys() != normal_maps.keys():
        raise ValueError(f"Unpaired texture names: {sorted(colors.keys() ^ normal_maps.keys())}")
    score, name, color = rank_candidates(colors, observed, 512)[0]
    normal = normal_maps[name]
    with Image.open(color) as c, Image.open(normal) as n:
        if c.size != n.size or c.width != c.height:
            raise ValueError(f"Expected matching square UV atlases: {color}, {normal}")
    return {"name": name, "score": score, "diffuse": str(color), "normal": str(normal),
            "sha256": {"diffuse": sha(color), "normal": sha(normal)}}


def extend_neck(image, boundary, anchor):
    transition = 32
    start = anchor - transition
    rows = np.arange(start, image.shape[0])
    weight = ((rows - start) / transition).clip(0, 1)[:, None, None]
    image[start:] = np.rint(image[start:] * (1 - weight) + image[anchor] * weight).astype(np.uint8)
    return {"uv_boundary_row": boundary, "source_row": anchor}


def complete_atlas(folder, settings, reflectance, sr):
    size = ATLAS * SCALE
    x0, y0, x1, y1 = (i * SCALE for i in settings["bbox_xyxy"])
    crop = np.s_[y0:y1, x0:x1]
    with Image.open(reflectance / "effective_mask_crop.png") as image:
        loss_mask = image.convert("L")
        if (
            loss_mask.size != ((x1 - x0) // SCALE, (y1 - y0) // SCALE)
            or not np.isin(loss_mask, [0, 255]).all()
        ):
            raise ValueError("WildCap loss mask must be binary and match the UV crop")
        solved = np.zeros((size, size), dtype=bool)
        solved[crop] = np.asarray(loss_mask.resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST)) == 255
    forced = face_domain(settings["eyelid_mask"], size)
    known = solved & face_domain(settings["mask"], size) & ~forced
    diffuse = np.zeros((size, size, 4), np.uint8)
    diffuse[crop][..., :3] = rgb(sr / "diffuse_crop_4k.png")
    diffuse[..., 3] = known.astype(np.uint8) * 255
    donor = select_donor(settings["diffuse_database"], settings["normal_database"], diffuse)
    donor_diffuse = rgb(donor["diffuse"], size)
    _, uv, _, _ = load_obj(settings["mesh"])
    boundary = min(size - 1, int(round((1 - uv[:, 1].min()) * size)))
    anchor = boundary - 96
    neck = None
    if boundary > size * 0.9 and np.median(donor_diffuse[boundary]) < 0.5 * np.median(donor_diffuse[anchor]):
        neck = extend_neck(donor_diffuse, boundary, anchor)
    result = complete(donor_diffuse, diffuse, settings["poisson_backend"])
    Image.fromarray(result).save(folder / "diffuse.png")
    del diffuse, result, donor_diffuse

    normal = rgb(donor["normal"], size).copy()
    if neck:
        extend_neck(normal, boundary, anchor)
        values = normal[anchor - 32 :].astype(np.float32) / 127.5 - 1
        values /= np.maximum(np.linalg.norm(values, axis=2, keepdims=True), 1e-8)
        normal[anchor - 32 :] = np.rint((values.clip(-1, 1) + 1) * 127.5).astype(np.uint8)
    sampled = rgb(sr / "normal_crop_4k_OpenGL.png")
    region = known[crop]
    # Transition to the aligned donor at the solve boundary. Keep all values
    # outside the observation mask sourced from that donor.
    weight = (cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 5) / 12).clip(0, 1)[..., None]
    merged = (normal[crop].astype(np.float32) * (1 - weight) + sampled * weight) / 127.5 - 1
    merged /= np.maximum(np.linalg.norm(merged, axis=2, keepdims=True), 1e-8)
    normal[crop][region] = np.rint((merged[region].clip(-1, 1) + 1) * 127.5).astype(np.uint8)
    Image.fromarray(normal).save(folder / "normal_OpenGL.png")
    Image.fromarray((~known).astype(np.uint8) * 255).save(folder / "completion_mask.png")
    Image.fromarray(forced.astype(np.uint8) * 255).save(folder / "forced_completion_mask.png")
    return {
        "known_texels": int(known.sum()),
        "donor_neck_extension": neck,
        "donor": donor,
        "diffuse_donor": {"name": donor["name"], "score": donor["score"], "path": donor["diffuse"],
                         "sha256": donor["sha256"]["diffuse"]},
        "normal_donor": donor["normal"],
    }

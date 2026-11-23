"""Verify actual experiment artifacts, including every original-alpha/hair product."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from autohuman.shared import (
    scan_directory,
    identity_handoff,
    alignment_directory,
)
from autohuman.shared import ROOT, read, write, sha, reconstruction_workspace


def verify_masks(job):
    import numpy as np
    from PIL import Image

    job = Path(job)
    request = read(job / "request.json")
    work = reconstruction_workspace(job)
    masks = read(work / "manifest.json")
    records = masks["frames"]
    hair_pixels = 0
    filled_pixels = 0
    filled_frames = 0
    if int(request["settings"].get("mask_version", 1)) != masks.get("version", 1):
        raise ValueError("Reconstruction used an obsolete mask version")
    for row in records:
        name = row["name"]
        if "alpha" in row:
            info = row["alpha"]
            alpha_path = Path(info["path"])
            if sha(alpha_path) != info["sha256"]:
                raise ValueError("Original alpha changed: " + name)
        else:
            source = reconstruction_workspace(job, "source")
            alpha_path = source / "mask" / name
        with Image.open(alpha_path) as alpha:
            original = np.asarray(alpha.convert("L"), dtype=np.float64) / 255
        hair = (
            np.asarray(Image.open(work / "hair" / name).convert("L"), dtype=np.float64)
            / 255
        )
        actual = np.asarray(Image.open(work / "mask" / name).convert("L"))
        flame = np.ones(original.shape, np.float64)
        if masks.get("version", 1) >= 2:
            info = row["flame"]
            if sha(info["path"]) != info["sha256"]:
                raise ValueError("FLAME mask changed")
            flame = (
                np.asarray(Image.open(info["path"]).convert("L"), dtype=np.float64)
                / 255
            )
        expected = np.rint(original * flame * (1 - hair) * 255).astype(np.uint8)
        if not np.array_equal(actual, expected):
            raise ValueError("No-hair mask formula differs: " + name)
        rgba = np.asarray(Image.open(work / "images" / name))
        if not np.array_equal(rgba[:, :, 3], actual):
            raise ValueError("2DGS camera alpha differs: " + name)
        if sha(row["source"]["path"]) != row["source"]["sha256"]:
            raise ValueError("Original frame changed: " + name)
        hair_pixels += row["hair_pixels"]
    if masks.get("version", 1) >= 2:
        info = masks["flame_manifest"]
        if sha(info["path"]) != info["sha256"]:
            raise ValueError("FLAME manifest changed")
        fitted = read(info["path"])
        topology = fitted["topology"]
        fill_holes = masks.get("version", 1) >= 3
        if topology["synthetic_caps"]:
            raise ValueError(
                "Native eyeballs must be retained without synthetic geometry"
            )
        if bool(topology["post_render_hole_filling"]) != fill_holes:
            raise ValueError("Incorrect FLAME hole-fill policy")
        if any(v != 546 for v in topology["eyeballs_retained"].values()):
            raise ValueError("Both full FLAME eyeballs must be retained")
        fitted_records = {r["name"]: r for r in fitted["frames"]}
        # Audit the selected native IDs and actual decoded meshes, not just Boolean report fields.
        import pickle

        t = read(Path(info["path"]).parent / "topology.json")
        native_ids = np.asarray(t["source_vertex_ids"], dtype=int)
        if sha(t["regions"]["path"]) != t["regions"]["sha256"]:
            raise ValueError("FLAME semantic regions changed")
        regions = pickle.load(open(t["regions"]["path"], "rb"), encoding="latin1")
        for key in ["left_ear", "right_ear", "neck", "scalp"]:
            if np.isin(native_ids, regions[key]).any():
                raise ValueError("Forbidden FLAME region retained: " + key)
        for key in ["left_eyeball", "right_eyeball"]:
            if not np.isin(regions[key], native_ids).all():
                raise ValueError("Native eyeball vertices removed: " + key)
        if set(fitted_records) != {r["name"] for r in records}:
            raise ValueError("Incomplete per-frame FLAME coverage")
        for row in records:
            if row["flame_fit_success"] != fitted_records[row["name"]]["success"]:
                raise ValueError("Fit validity mismatch")
            fitted_row = fitted_records[row["name"]]
            raw_mask = np.asarray(
                Image.open(fitted_row["artifacts"]["mask_raw"]["path"])
            )
            flame_mask = np.asarray(Image.open(fitted_row["artifacts"]["mask"]["path"]))
            from autohuman.reconstruct.flame_region import fill_image_holes

            expected_flame = (
                fill_image_holes(raw_mask) if fill_holes else raw_mask.astype(bool)
            )
            if not np.array_equal(expected_flame, flame_mask > 0):
                raise ValueError("Incorrect FLAME image-space hole filling")
            changed = int(((flame_mask > 0) & ~(raw_mask > 0)).sum())
            filled_pixels += changed
            filled_frames += int(changed > 0)
            if fitted_row.get("holes_filled_pixels", 0) != changed:
                raise ValueError("FLAME fill pixel count mismatch")
            if fill_holes:
                import cv2

                background = np.pad(
                    (flame_mask == 0).astype(np.uint8), 1, constant_values=1
                )
                _, components = cv2.connectedComponents(background, connectivity=8)
                if np.unique(components[background > 0]).size != 1:
                    raise ValueError("An enclosed FLAME mask hole remains")
            if fitted_row["success"]:
                fit = fitted_row["artifacts"]["fit"]
                if sha(fit["path"]) != fit["sha256"]:
                    raise ValueError("Fitted mesh changed")
                with np.load(fit["path"]) as params:
                    if not np.array_equal(params["source_vertex_ids"], native_ids):
                        raise ValueError("Frontal vertex correspondence changed")
                    if not np.array_equal(
                        params["frontal_vertices"], params["full_vertices"][native_ids]
                    ):
                        raise ValueError(
                            "Synthetic geometry was added to frontal FLAME"
                        )
                    if not np.array_equal(params["faces"], np.asarray(t["faces"])):
                        raise ValueError("Frontal topology changed")
    return {
        "passed": True,
        "mask_version": masks.get("version", 1),
        "frames_checked": len(records),
        "excluded_frames": masks["excluded_frames"],
        "hair_pixels": hair_pixels,
        "formula": masks["method"],
        "flame_image_holes_filled": masks.get("version", 1) >= 3,
        "flame_filled_pixels": filled_pixels,
        "flame_frames_with_holes": filled_frames,
    }


def verify(job):
    from PIL import Image

    job = Path(job)
    request = read(job / "request.json")
    manifest = read(scan_directory(job) / "manifest.json")
    mask_report = verify_masks(job)
    for key in ["mesh", "texture", "raw_mesh", "volume_checkpoint"]:
        info = manifest[key]
        if sha(info["path"]) != info["sha256"]:
            raise ValueError("Artifact modified: " + key)
    if (
        Path(manifest["mesh"]["path"]).stat().st_size
        > request["settings"]["max_obj_bytes"]
    ):
        raise ValueError("Mesh exceeds byte budget")
    with Image.open(manifest["texture"]["path"]) as image:
        resolution = request["settings"]["render_resolution"]
        if image.size != (resolution, resolution):
            raise ValueError("Unexpected frontal texture resolution")
    anchors = read(identity_handoff(job) / "identity_alignment.json")
    solved = read(identity_handoff(job) / "identity_solve.json")
    if anchors.get("source_input_obj_sha256") != manifest["mesh"][
        "sha256"
    ] or not anchors.get("import_vertex_positions_verified"):
        raise ValueError("Identity input/import correspondence not verified")
    if not all(solved.get(k) for k in ["accepted", "conformed", "rig_valid"]):
        raise ValueError("Identity did not solve correctly")
    aligned = read(alignment_directory(job) / "solved_alignment.json")
    for key in ["mesh", "identity_conformed"]:
        if sha(aligned[key]["path"]) != aligned[key]["sha256"]:
            raise ValueError("Aligned output changed")
    from autohuman.shared import read_material_state

    material = read_material_state(job)
    stages = material.get("stages", {})
    report = {
        **mask_report,
        "input_obj_bytes": manifest["mesh"]["bytes"],
        "input_vertices": manifest["input_vertices"],
        "input_faces": manifest["input_faces"],
        "identity_solve": solved,
        "uv_projection_resolution": resolution,
        "ict_geometry_used": False,
        "texture_built": stages.get("delight", {}).get("status") == "succeeded",
        "reflectance_complete": stages.get("reflectance", {}).get("status")
        == "succeeded",
    }
    if request.get('eye_crease'):
        from autohuman.crease_contract import verify_second_handoff
        report['eye_crease'] = verify_second_handoff(job, aligned)
    write(job / "verification.json", report)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True, type=Path)
    p.add_argument("--masks-only", action="store_true")
    a = p.parse_args()
    job = a.job.resolve()
    if not job.is_relative_to(ROOT / "runs/autohuman"):
        raise ValueError("Invalid experiment path")
    report = verify_masks(job) if a.masks_only else verify(job)
    if a.masks_only:
        write(job / "mask_verification.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()

"""Durable first/second native solve contracts. No Unreal or GPU dependency."""

import math
import struct
from common import read, sha, write

FIRST_FILES = (
    "identity_mesh_unlit.png",
    "identity_mesh_unlit.json",
    "landmarks.json",
    "solved_lids.json",
    "identity_solve.json",
    "geometry.json",
    "identity_alignment.json",
    "metahuman_face.obj",
    "geometry_assets.json",
    "geometry_assets.zip",
)


def first_dir(folder):
    return folder / "eye_crease" / "first"


def source_hashes(folder):
    cfg = read(folder / "ue_config.json")
    manifest = read(folder / "scan_manifest.json")
    result = {key: sha(cfg["inputs"][key]) for key in ("mesh", "scan_albedo")}
    if (result["mesh"], result["scan_albedo"]) != (
        manifest["mesh"]["sha256"],
        manifest["texture"]["sha256"],
    ):
        raise ValueError("Scan inputs differ from server manifest")
    return {
        **result,
        "request": sha(folder / "request.json"),
        "ue_config": sha(folder / "ue_config.json"),
    }


def first_reference(folder):
    first = first_dir(folder)
    return {
        "schema": 1,
        "stage": "first_native_solve",
        "sources": source_hashes(folder),
        "files": {name: sha(first / name) for name in FIRST_FILES},
    }


def first_geometry_ready(folder):
    try:
        return read(first_dir(folder) / "reference.json") == first_reference(folder)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def write_reference(folder):
    first = first_dir(folder)
    info = read(first / "geometry.json")
    if (
        not read(first / "identity_solve.json")["accepted"]
        or info["mesh"]["sha256"] != sha(first / "metahuman_face.obj")
        or not read(first / "geometry_assets.json")["identities"]
    ):
        raise ValueError("Missing solved Identity, archive or first exported mesh")
    write(first / "reference.json", first_reference(folder))  # last: commit point


def check_points(points, width, height, count=None):
    if (
        not isinstance(points, list)
        or len(points) < 3
        or (count and len(points) != count)
        or any(
            not isinstance(p, list)
            or len(p) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in p)
            or not (0 <= p[0] < width and 0 <= p[1] < height)
            for p in points
        )
    ):
        raise ValueError("Invalid or out-of-frame eye points")


def solved_lids(output, vertex_ids):
    camera = read(output / "identity_mesh_unlit.json")
    tracked = read(output / "landmarks.json")
    width, height = tracked["width"], tracked["height"]
    with (output / "identity_mesh_unlit.png").open("rb") as f:
        header = f.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", header[16:24]) != (width, height):
        raise ValueError("Tracker render dimensions differ from frame")
    # AutoHuman looks along +X. Reject other conventions rather than silently reflecting the image.
    if width != height or max(map(abs, camera["rotation"])) > 1e-4 or not 0 < camera["fov"] < 180:
        raise ValueError("Expected square frontal +X tracker camera")
    vertices = read(output / "identity_alignment.json")["pose_aligned_ue"]
    cx, cy, cz = camera["position"]
    focal = 0.5 * width / math.tan(math.radians(0.5 * camera["fov"]))
    curves, lid_ids, deviations = {}, {}, {}
    for side in ("l", "r"):
        native = "crv_eyelid_upper_" + side
        ids = vertex_ids[native]
        points = []
        for index in ids:
            if type(index) is not int or not 0 <= index < len(vertices):
                raise ValueError("Invalid native lid vertex index")
            x, y, z = vertices[index]
            if x <= cx:
                raise ValueError("Solved lid vertex behind camera")
            points.append(
                [width / 2 + focal * (y - cy) / (x - cx), height / 2 - focal * (z - cz) / (x - cx)]
            )
        check_points(points, width, height)
        # Native upper lids start at the inner canthus. Detector expects the outer canthus first.
        if (points[-1][0] - points[0][0]) * (1 if side == "l" else -1) <= 0:
            raise ValueError("Solved upper lid is mirrored or reversed: " + side)
        target = tracked["curves"][native]
        if not target["active"] or len(target["points"]) < 3:
            raise ValueError("Native tracked upper lid unavailable")
        span = abs(points[-1][0] - points[0][0])
        error = sum(min(math.dist(p, q) for q in target["points"]) for p in points) / len(points)
        if error > 0.35 * span:
            raise ValueError(
                f"Solved lid projection off tracker: {side}, {error:.2f}px vs eye width {span:.2f}"
            )
        key = "crv_lid_upper_" + side
        curves[key], lid_ids[key], deviations[key] = points[::-1], ids[::-1], error
    if min(p[0] for p in curves["crv_lid_upper_l"]) <= max(p[0] for p in curves["crv_lid_upper_r"]):
        raise ValueError("Anatomical left must be image-right in front render")
    write(
        output / "solved_lids.json",
        {
            "schema": 1,
            "source": "pose_aligned_ue",
            "order": "outer_to_inner",
            "width": width,
            "height": height,
            "image_sha256": sha(output / "identity_mesh_unlit.png"),
            "alignment_sha256": sha(output / "identity_alignment.json"),
            "camera_sha256": sha(output / "identity_mesh_unlit.json"),
            "curves": curves,
            "vertex_ids": lid_ids,
            "mean_distance_to_tracked_px": deviations,
        },
    )


def verify_annotation(folder):
    import sys
    from common import ROOT

    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from autohuman.crease_fit import validate_fit

    data = read(folder / "eye_crease/curves.json")
    validate_fit(first_dir(folder), folder / "eye_crease/raw_prediction.json", data)
    for side in ("l", "r"):
        points = data["curves"]["crv_eyecrease_" + side]
        if (points[-1][0] - points[0][0]) * (1 if side == "r" else -1) <= 0:
            raise ValueError("Reversed learned crease")
    return data


def mesh_delta(a, b):
    def vertices(path):
        with path.open(encoding="utf-8") as stream:
            return [
                tuple(map(float, line.split()[1:4])) for line in stream if line.startswith("v ")
            ]

    v, w = vertices(a), vertices(b)
    if not v or len(v) != len(w):
        raise ValueError("First/second face mesh vertex counts differ")
    lengths = [math.dist(p, q) for p, q in zip(v, w)]
    if not all(map(math.isfinite, lengths)) or max(lengths) == 0:
        raise ValueError("Second solve did not yield a finite, changed character mesh")
    return {
        "vertices": len(v),
        "changed_vertices": sum(x > 0 for x in lengths),
        "rms_cm": math.sqrt(sum(x * x for x in lengths) / len(lengths)),
        "max_cm": max(lengths),
    }


def record_second(folder):
    first = first_dir(folder)
    solve, geometry = read(folder / "identity_solve.json"), read(folder / "geometry.json")
    first_mesh, mesh = first / "metahuman_face.obj", folder / "metahuman_face.obj"
    if not solve["accepted"] or geometry["mesh"]["sha256"] != sha(mesh):
        raise ValueError("Second native solve/export not verified")
    applied = read(folder / "eye_crease_applied.json")
    annotation = verify_annotation(folder)
    if applied["annotation_sha256"] != sha(folder / "eye_crease/curves.json") or any(
        not native_matches(applied["curves"][name], points)
        for name, points in annotation["curves"].items()
    ):
        raise ValueError("Second native readback does not match annotation")
    proof = {
        "stage": "second_native_solve",
        "reference_sha256": sha(first / "reference.json"),
        "annotation_sha256": sha(folder / "eye_crease/curves.json"),
        "first_mesh_sha256": sha(first_mesh),
        "second_mesh_sha256": sha(mesh),
        "alignment_sha256": sha(folder / "identity_alignment.json"),
        "mesh_delta": mesh_delta(first_mesh, mesh),
        "applied_curves": applied["curves"],
        "raw_prediction_sha256": annotation["raw_prediction_sha256"],
        "fit": annotation["fit"],
    }
    write(folder / "identity_solve.json", {**solve, "eye_crease": proof})
    write(folder / "geometry.json", {**geometry, "eye_crease": proof})


def second_geometry_matches(folder):
    """Immutable handoff evidence; independent of the worker character's mutable materials."""
    try:
        if not first_geometry_ready(folder):
            return False
        ann = verify_annotation(folder)
        geometry, solve = read(folder / "geometry.json"), read(folder / "identity_solve.json")
        p = geometry["eye_crease"]
        return (
            p == solve["eye_crease"]
            and solve["accepted"]
            and p["stage"] == "second_native_solve"
            and all(
                native_matches(p["applied_curves"][name], points)
                for name, points in ann["curves"].items()
            )
            and p["annotation_sha256"] == sha(folder / "eye_crease/curves.json")
            and p["reference_sha256"] == ann["reference_sha256"]
            and p["alignment_sha256"] == sha(folder / "identity_alignment.json")
            and p["first_mesh_sha256"] == sha(first_dir(folder) / "metahuman_face.obj")
            and p["second_mesh_sha256"]
            == geometry["mesh"]["sha256"]
            == sha(folder / "metahuman_face.obj")
            and p["first_mesh_sha256"] != p["second_mesh_sha256"]
            and p["mesh_delta"]["max_cm"] > 0
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def native_matches(native, points):
    actual = native["points"]
    return (
        native["visible"]
        and native["active"]
        and len(actual) == len(points)
        and all(math.dist(a, b) <= 0.0005 for a, b in zip(actual, points))
    )

"""UE-side validation of the resumed frontal frame and native curve edits."""

import json
import math
from pathlib import Path
import unreal

from common import read, sha, write
from eye_crease_contract import native_matches


def validate_frame(frame, reference):
    camera = read(reference / "identity_mesh_unlit.json")

    def vector(property_name, axes):
        value = frame.get_editor_property(property_name)
        return [getattr(value, axis) for axis in axes]

    for key, actual in [
        ("position", vector("view_location", "xyz")),
        ("target", vector("look_at_location", "xyz")),
        ("rotation", vector("view_rotation", ("pitch", "yaw", "roll"))),
        ("fov", [frame.get_editor_property("camera_view_fov")]),
    ]:
        expected = [camera[key]] if key == "fov" else camera[key]
        if len(expected) != len(actual) or not all(
            math.isclose(a, b, abs_tol=1e-4, rel_tol=0) for a, b in zip(expected, actual)
        ):
            raise RuntimeError("Reloaded native frame differs from detector camera: " + key)
    if not frame.is_front_view or not frame.get_editor_property("use_to_solve"):
        raise RuntimeError("Restored frame must be a front neutral solve frame")


def apply(runtime, annotation_path, reference_directory):
    annotation = read(annotation_path)
    reference = Path(reference_directory)
    frame = runtime.STATE["frame"]
    validate_frame(frame, reference)
    if (
        annotation["reference_sha256"] != sha(reference / "reference.json")
        or (annotation["width"], annotation["height"]) != runtime.STATE["tracking_size"]
    ):
        raise ValueError("Invalid detector reference for native frame")
    bridge = unreal.IdentityPythonLibrary
    contours = lambda: json.loads(bridge.get_frame_contours_json(frame))["curves"]
    before = contours()
    if before != read(reference / "landmarks.json")["curves"]:
        raise ValueError("Restored native contours differ from first solve")
    curves = annotation["curves"]
    runtime.STATE["identity"].modify()
    for side in ("l", "r"):
        points = curves["crv_eyecrease_" + side]
        if not bridge.set_eye_crease(
            frame, side == "l", [unreal.Vector2D(*point) for point in points]
        ):
            raise RuntimeError("Native eye crease update failed: " + side)
    after = contours()
    changed = set()
    for name, points in curves.items():
        for key, expected in (
            (name, points),
            (name + "_start", points[:1]),
            (name + "_end", points[-1:]),
        ):
            if not native_matches(after[key], expected):
                raise RuntimeError("Native eye crease readback mismatch: " + key)
            changed.add(key)
    if set(before) != set(after) or any(before[n] != after[n] for n in set(before) - changed):
        raise RuntimeError("Applying eye crease changed unrelated native contours")
    write(
        runtime.OUTPUT / "eye_crease_applied.json",
        {
            "annotation_sha256": sha(annotation_path),
            "reference_sha256": sha(reference / "reference.json"),
            "curves": {n: after[n] for n in curves},
        },
    )


def stamp_character(runtime):
    """Persistent proof across geometry-only, material changes, publication and independent reload."""
    geometry = read(runtime.OUTPUT / "geometry.json")
    p = geometry["eye_crease"]
    character = runtime.asset(runtime.CHARACTER_NAME)
    tag = {key: p[key] for key in ("reference_sha256", "annotation_sha256", "second_mesh_sha256")}
    tag["face_geometry"] = geometry["face_geometry"]
    unreal.EditorAssetLibrary.set_metadata_tag(character, "AutoHumanEyeCreaseV1", json.dumps(tag))
    if not unreal.EditorAssetLibrary.save_loaded_asset(character, only_if_is_dirty=False):
        raise RuntimeError("Could not persist final eye crease character binding")

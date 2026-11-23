"""Host/server contract for the optional upper eye crease refinement."""

import math

from autohuman.shared import read, sha, identity_handoff, stage_path

DETECTOR_ID = "ffhq12-gap-v2-finetune-7600-v1"
CHECKPOINT_SHA256 = "eebbee246200e76c56b7f11b1dcf92d99f3525badd76e9faab4eeb430952eba3"
INPUTS = ("identity_mesh_unlit.png", "solved_lids.json", "reference.json")


def validate_prediction(first, prediction):
    lids = read(first / "solved_lids.json")
    ref = read(first / "reference.json")
    for name in ("solved_lids.json", "identity_mesh_unlit.png"):
        if ref.get("files", {}).get(name) != sha(first / name):
            raise ValueError("First Identity reference does not match input: " + name)
    expected = {
        "detector_id": DETECTOR_ID,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "reference_sha256": sha(first / "reference.json"),
        "image_sha256": sha(first / "identity_mesh_unlit.png"),
        "landmarks_sha256": sha(first / "solved_lids.json"),
        "width": lids["width"],
        "height": lids["height"],
    }
    for key, value in expected.items():
        if prediction.get(key) != value:
            raise ValueError(f"Eye crease prediction does not match first solve: {key}")
    curves = prediction["curves"]
    if not isinstance(curves, dict) or set(curves) != {"crv_eyecrease_l", "crv_eyecrease_r"}:
        raise ValueError("Expected left and right native eye crease curves")
    valid = prediction.get("valid", {})
    if not isinstance(valid, dict):
        raise ValueError("Missing eye crease validity flags")
    for side in ("l", "r"):
        flags = valid.get(side)
        if (
            not isinstance(flags, list)
            or len(flags) != 12
            or not all(flag is True for flag in flags)
        ):
            raise ValueError(f"Detector could not place all twelve crease points: {side}")
    for key, points in curves.items():
        if (
            not isinstance(points, list)
            or len(points) != 12
            or any(
                not isinstance(p, list)
                or len(p) != 2
                or not all(type(v) in (int, float) and math.isfinite(v) for v in p)
                or not (0 <= p[0] < lids["width"] and 0 <= p[1] < lids["height"])
                for p in points
            )
        ):
            raise ValueError(f"Invalid or out-of-frame points for {key}")


def verify_second_handoff(job, aligned):
    """Check that the server is about to use the character driven by its own prediction."""
    handoff = identity_handoff(job)
    geometry = read(handoff / "geometry.json")
    solved = read(handoff / "identity_solve.json")
    proof = geometry.get("eye_crease", {})
    mesh = sha(handoff / "metahuman_face.obj")
    ref = proof.get("reference_sha256", "")
    if (
        proof.get("stage") != "second_native_solve"
        or proof != solved.get("eye_crease")
        or not solved["accepted"]
        or len(ref) != 64
        or any(c not in "0123456789abcdef" for c in ref)
        or not (
            mesh
            == proof.get("second_mesh_sha256")
            == geometry["mesh"]["sha256"]
            == aligned["target_mesh_sha256"]
        )
        or proof.get("first_mesh_sha256") == mesh
        or proof.get("alignment_sha256") != aligned["identity_alignment_sha256"]
    ):
        raise ValueError("Aligned character is not the verified second Identity solve")
    capture = stage_path(job, "identity", "eye_crease") / ref
    if sha(capture / "curves.json") != proof["annotation_sha256"]:
        raise ValueError("Second solve did not consume the server prediction")
    first = capture / "first"
    from autohuman.crease_fit import validate_fit

    validate_fit(first, capture / "raw_prediction.json", read(capture / "curves.json"))
    if read(first / "reference.json")["files"]["metahuman_face.obj"] != proof["first_mesh_sha256"]:
        raise ValueError("First-solve reference mesh does not match the second-solve handoff")
    return proof

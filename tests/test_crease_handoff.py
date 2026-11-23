import copy
import json
from pathlib import Path
import tempfile
import shutil
import unittest

from autohuman.crease_contract import (
    CHECKPOINT_SHA256,
    DETECTOR_ID,
    validate_prediction,
    verify_second_handoff,
)
from autohuman.shared import sha, read, write, identity_handoff, stage_path


class CreaseHandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.first = Path(tmp.name)
        (self.first / "identity_mesh_unlit.png").write_bytes(b"first solve bytes")
        (self.first / "solved_lids.json").write_text('{"width":128,"height":128}')
        files = {n: sha(self.first / n) for n in ("identity_mesh_unlit.png", "solved_lids.json")}
        (self.first / "reference.json").write_text(json.dumps({"files": files}))
        self.pred = dict(
            detector_id=DETECTOR_ID,
            checkpoint_sha256=CHECKPOINT_SHA256,
            reference_sha256=sha(self.first / "reference.json"),
            width=128,
            height=128,
            image_sha256=files["identity_mesh_unlit.png"],
            landmarks_sha256=files["solved_lids.json"],
            valid={s: [True] * 12 for s in ("l", "r")},
            curves={
                "crv_eyecrease_" + s: [[i + 12.25, 45.75] for i in range(12)] for s in ("l", "r")
            },
        )

    def test_exact_reference_and_subpixel_coordinates(self):
        validate_prediction(self.first, self.pred)
        for field in (
            "image_sha256",
            "landmarks_sha256",
            "reference_sha256",
            "checkpoint_sha256",
            "detector_id",
            "width",
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_prediction(self.first, {**self.pred, field: 0})

    def test_partial_eye_or_invalid_coordinates_never_trigger_a_second_solve(self):
        for point in (None, [1.0, float("nan")], [-1, 10], [128, 0], [False, 2]):
            changed = copy.deepcopy(self.pred)
            changed["curves"]["crv_eyecrease_l"][0] = point
            with self.subTest(point=point), self.assertRaises(ValueError):
                validate_prediction(self.first, changed)
        self.pred["valid"]["r"][2] = False
        with self.assertRaises(ValueError):
            validate_prediction(self.first, self.pred)

    def test_mixed_first_solve_inputs_are_rejected(self):
        (self.first / "identity_mesh_unlit.png").write_bytes(b"other scan capture")
        with self.assertRaises(ValueError):
            validate_prediction(self.first, self.pred)

    def test_materials_require_the_actual_second_mesh_and_predictor_output(self):
        job = self.first / "job"
        write(job / "request.json", {"eye_crease": DETECTOR_ID})
        handoff = identity_handoff(job)
        handoff.mkdir(parents=True)
        ref = read(self.first / "reference.json")
        ref["files"]["metahuman_face.obj"] = "baseline mesh digest"
        write(self.first / "reference.json", ref)
        self.pred["reference_sha256"] = sha(self.first / "reference.json")
        capture = stage_path(job, "identity", "eye_crease") / self.pred["reference_sha256"]
        (capture / "first").mkdir(parents=True)
        for filename in ("reference.json", "identity_mesh_unlit.png", "solved_lids.json"):
            shutil.copyfile(self.first / filename, capture / "first" / filename)
        from autohuman.crease_fit import fitted_annotation

        raw = capture / "raw_prediction.json"
        write(raw, self.pred)
        write(capture / "curves.json", fitted_annotation(capture / "first", raw))
        final = handoff / "metahuman_face.obj"
        final.write_text("second solve mesh")
        proof = dict(
            stage="second_native_solve",
            reference_sha256=self.pred["reference_sha256"],
            annotation_sha256=sha(capture / "curves.json"),
            first_mesh_sha256="baseline mesh digest",
            second_mesh_sha256=sha(final),
            alignment_sha256="alignment digest",
        )
        write(handoff / "geometry.json", {"eye_crease": proof, "mesh": {"sha256": sha(final)}})
        write(handoff / "identity_solve.json", {"eye_crease": proof, "accepted": True})
        aligned = {
            "target_mesh_sha256": sha(final),
            "identity_alignment_sha256": "alignment digest",
        }
        self.assertEqual(verify_second_handoff(job, aligned), proof)
        with self.assertRaises(ValueError):
            verify_second_handoff(job, {**aligned, "target_mesh_sha256": "baseline mesh digest"})
        final.write_text("another plausible mesh")
        with self.assertRaises(ValueError):
            verify_second_handoff(job, aligned)

    def test_fit_interpolates_observations_without_overshooting(self):
        from autohuman.crease_fit import fit_points

        points = [[float(i), float(y)] for i, y in enumerate([1, 2, 4, 8, 7, 4, 4, 3, 4, 5, 2, 1])]
        fitted = fit_points(points)
        self.assertEqual(len(fitted), 45)
        self.assertEqual(fitted[::4], points)
        for i, (a, b) in enumerate(zip(points, points[1:])):
            self.assertTrue(
                all(min(a[1], b[1]) <= y <= max(a[1], b[1]) for x, y in fitted[4 * i : 4 * i + 5])
            )

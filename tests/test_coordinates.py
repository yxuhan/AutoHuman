import tempfile
from pathlib import Path
import unittest
import numpy as np
from autohuman.shared import canonical_transform, apply, write_obj
from autohuman.reconstruct.scan import projection_uv
from autohuman.identity.align import transforms
from autohuman.reconstruct.upstream import selected
from autohuman.reflectance.domain import bounding_box, tight_bounding_box


class CoordinateTests(unittest.TestCase):
    def test_volume_queries_preserve_original_training_coordinates(self):
        raw = np.eye(4)
        raw[:3, :3] *= 0.17
        raw[:3, 3] = [0.1, 0.3, 0.6]
        canonical = np.eye(4)
        canonical[:3, :3] = [[0, 0.8, 0], [-0.8, 0, 0], [0, 0, 0.8]]
        canonical[:3, 3] = [0.5, 0.4, 0.3]
        points = np.random.default_rng(4).normal(size=(128, 3))
        frame = canonical_transform(
            {"world_to_texture": raw}, {"world_to_texture": canonical}
        )
        np.testing.assert_allclose(
            apply(apply(points, frame), canonical), apply(points, raw), atol=1e-12
        )

    def test_projection_uv_has_correct_image_orientation(self):
        uv = projection_uv(np.array([[-1, -1, 0], [1, 1, 9], [0, 0, -3]]), 1.0)
        np.testing.assert_equal(uv, [[0, 0], [1, 1], [0.5, 0.5]])

    def test_verified_import_reflection_round_trip(self):
        rng = np.random.default_rng(7)
        scan = rng.normal(size=(40, 3))
        similarity = np.eye(4)
        similarity[:3, :3] = [[0, -7, 0], [7, 0, 0], [0, 0, 7]]
        similarity[:3, 3] = [2, 3, 9]
        target = apply(scan, similarity)
        imported = np.diag([1, -1, 1, 1])
        raw_to_source = np.eye(4)
        raw_to_source[:3, :3] *= 100
        raw_to_source[:3, 3] = [0, 0, 200]
        manifest = {
            "mesh": {"sha256": "mesh"},
            "source_obj_to_raw_matrix": np.linalg.inv(raw_to_source).tolist(),
        }
        anchors = {
            "schema": 3,
            "import_vertex_positions_verified": True,
            "source_input_obj_sha256": "mesh",
            "target_vertices": target.tolist(),
            "target_vertex_scan_positions": scan.tolist(),
            "source_obj_to_identity_scan_matrix": imported.tolist(),
        }
        actual, conform = transforms(manifest, anchors, target)
        expected = apply(
            apply(scan, np.linalg.inv(imported)), np.linalg.inv(raw_to_source)
        )
        np.testing.assert_allclose(apply(target, actual), expected, atol=1e-12)
        np.testing.assert_allclose(apply(scan, conform), expected, atol=1e-12)
        self.assertLess(np.linalg.det(actual[:3, :3]), 0)
        anchors["source_input_obj_sha256"] = "other"
        with self.assertRaises(ValueError):
            transforms(manifest, anchors, target)

    def test_no_ict_or_wrap_in_experimental_upstream_selection(self):
        self.assertTrue(selected("reg.flame_fit", "canonical"))
        self.assertTrue(selected("reg.canonical_space", "canonical"))
        for step in ["reg.frontal_landmarks", "reg.wrap", "reg.texture_dataset"]:
            self.assertFalse(selected(step, "canonical"))
        self.assertFalse(selected("recon.2dgs.train", "calibrate"))

    def test_wildcap_bbox_contains_mask_without_rescaling_uv(self):
        mask = np.zeros((1024, 1024), dtype=bool)
        mask[188:777, 198:826] = True
        x0, y0, x1, y1 = bounding_box(mask)
        left, top, right, bottom = tight_bounding_box(mask)
        self.assertTrue(
            all(
                64 <= margin < 128
                for margin in (left - x0, top - y0, x1 - right, y1 - bottom)
            )
        )
        self.assertEqual((x0, y0, x1, y1), (128, 96, 896, 864))
        self.assertTrue(all(size % 64 == 0 for size in (x1 - x0, y1 - y0)))
        self.assertEqual(mask.sum(), mask[y0:y1, x0:x1].sum())
        with self.assertRaisesRegex(ValueError, "Empty"):
            bounding_box(np.zeros_like(mask))

    def test_obj_round_trip_does_not_quantize_face_positions(self):
        from autohuman.support.mesh_utils import load_obj

        v = np.array([[0.12345678, 2, 3], [1, 3, 2], [0, 4, 5]])
        uv = projection_uv(v, 5)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.obj"
            write_obj(path, v, uv, [[0, 1, 2]])
            loaded, t, faces, ft = load_obj(path)
            np.testing.assert_allclose(loaded, v, rtol=0, atol=1e-7)
            np.testing.assert_equal(faces, [[0, 1, 2]])
            np.testing.assert_equal(ft, faces)


if __name__ == "__main__":
    unittest.main()

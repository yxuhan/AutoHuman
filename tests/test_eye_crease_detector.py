import unittest
from pathlib import Path
import numpy as np

from autohuman.eye_crease.detector import CHECKPOINT_SHA256, DETECTOR_ID, _frame, file_sha256


class EyeCreaseDetectorContractTest(unittest.TestCase):
    def test_contract_geometry_is_outer_to_inner(self):
        rim = np.array([[100.0, 80.0], [160.0, 70.0], [220.0, 80.0]])
        anchors, up, width, matrix = _frame(rim, "r")
        self.assertEqual(anchors.shape, (12, 2))
        self.assertGreater(width, 0)
        self.assertTrue(np.isfinite(up).all())
        self.assertLess(anchors[0, 0], anchors[-1, 0])
        with self.assertRaisesRegex(ValueError, "ordered"):
            _frame(rim[::-1], "r")

    def test_left_and_right_have_anatomical_order(self):
        r = np.array([[200.0, 80.0], [300.0, 75.0]])
        l = np.array([[500.0, 80.0], [400.0, 75.0]])
        self.assertGreater(_frame(r, "r")[0][-1, 0], _frame(r, "r")[0][0, 0])
        self.assertLess(_frame(l, "l")[0][-1, 0], _frame(l, "l")[0][0, 0])

    def test_subpixel_canthus_backtrack_is_tolerated(self):
        # Actual first-camera solves measured min delta-u of -0.0001812245 (r)
        # and -0.0001518524 (l), i.e. well below one source pixel.
        r = np.column_stack((np.linspace(100.0, 400.0, 31), np.linspace(80.0, 90.0, 31)))
        r[12, 0] = r[11, 0] - 0.0001812245 * 300.0
        l = np.column_stack((np.linspace(500.0, 200.0, 31), np.linspace(80.0, 90.0, 31)))
        l[12, 0] = l[11, 0] + 0.0001518524 * 300.0
        self.assertEqual(_frame(r, "r")[0].shape, (12, 2))
        self.assertEqual(_frame(l, "l")[0].shape, (12, 2))
        rim = np.array([[100.0, 80.0], [150.0, 72.0], [149.95, 72.1], [220.0, 80.0]])
        self.assertEqual(_frame(rim, "r")[0].shape, (12, 2))

    def test_material_backtrack_is_rejected(self):
        rim = np.array([[100.0, 80.0], [150.0, 72.0], [145.0, 72.1], [220.0, 80.0]])
        with self.assertRaisesRegex(ValueError, "single-valued"):
            _frame(rim, "r")

    @unittest.skipUnless(
        Path("models/eye_crease/best.pt").exists(), "private checkpoint not installed"
    )
    def test_checkpoint_identity_if_installed(self):
        self.assertEqual(file_sha256(Path("models/eye_crease/best.pt")), CHECKPOINT_SHA256)

    def test_detector_id_is_pinned(self):
        self.assertEqual(DETECTOR_ID, "ffhq12-gap-v2-finetune-7600-v1")


if __name__ == "__main__":
    unittest.main()

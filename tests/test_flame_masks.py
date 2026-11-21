import unittest
import numpy as np
from autohuman.reconstruct.flame_region import (
    frontal_topology,
    combine_masks,
    fill_image_holes,
)


class FlameMaskTests(unittest.TestCase):
    def test_hole_fill_preserves_exterior_notches_and_soft_alpha_order(self):
        mask = np.zeros((14, 18), bool)
        mask[2:12, 2:16] = True
        mask[5:8, 5:8] = False
        mask[6, 12] = False
        mask[2:6, 10] = False  # Open notch must remain open.
        expected = mask.copy()
        expected[5:8, 5:8] = True
        expected[6, 12] = True
        filled = fill_image_holes(mask)
        np.testing.assert_equal(filled, expected)
        np.testing.assert_equal(fill_image_holes(filled), filled)
        alpha = np.full(mask.shape, 0.5)
        hair = np.zeros(mask.shape)
        hair[6, 6] = 1
        result = combine_masks(alpha, filled, hair)
        self.assertEqual(result[5, 5], 128)
        self.assertEqual(result[6, 6], 0)
        self.assertEqual(result[3, 10], 0)  # Exterior remains unfilled.

    def test_hole_fill_respects_diagonal_exterior_and_image_boundary(self):
        mask = np.ones((7, 7), bool)
        mask[0, 0] = False
        mask[1, 1] = False
        mask[2, 2] = False
        mask[4, 4] = False
        expected = mask.copy()
        expected[4, 4] = True
        np.testing.assert_equal(fill_image_holes(mask), expected)
        for value in [False, True]:
            np.testing.assert_equal(
                fill_image_holes(np.full((3, 4), value)), np.full((3, 4), value)
            )

    def test_only_native_face_and_both_eyeballs_survive_compaction(self):
        # Enough faces to catch accidentally returning a tiny or empty selection.
        grid = np.arange(100).reshape(10, 10)
        faces = []
        for y in range(9):
            for x in range(9):
                a, b, c, d = (
                    grid[y, x],
                    grid[y, x + 1],
                    grid[y + 1, x],
                    grid[y + 1, x + 1],
                )
                faces.extend([[a, b, c], [b, d, c]])
        # Native eyeball triangles and disconnected ear/scalp/neck triangles.
        faces += [
            [100, 101, 102],
            [103, 104, 105],
            [106, 107, 108],
            [109, 110, 111],
            [112, 113, 114],
            [115, 116, 117],
        ]
        regions = {
            "face": np.arange(118),
            "forehead": np.arange(10),
            "left_eyeball": [100, 101, 102],
            "right_eyeball": [103, 104, 105],
            "left_ear": [106, 107, 108],
            "right_ear": [109, 110, 111],
            "scalp": [112, 113, 114],
            "neck": [115, 116, 117],
        }
        ids, selected, report = frontal_topology(faces, regions, 118)
        np.testing.assert_equal(ids, np.arange(106))
        restored = ids[selected]
        self.assertEqual(len(restored), 164)
        self.assertTrue(np.isin([100, 101, 102, 103, 104, 105], restored).all())
        self.assertFalse(np.isin(np.arange(106, 118), restored).any())
        self.assertEqual(
            report["eyeballs_retained"], {"left_eyeball": 3, "right_eyeball": 3}
        )
        self.assertFalse(report["synthetic_caps"])
        self.assertFalse(report["post_render_hole_filling"])
        self.assertEqual(len(np.unique(selected)), len(ids))

    def test_mask_product_retains_soft_alpha_and_excludes_ears_or_hair(self):
        alpha = np.array([[1, 0.5, 1], [0.25, 1, 0.8]])
        flame = np.array([[1, 1, 0], [1, 1, 1]])
        hair = np.array([[0, 0, 0], [0, 1, 0.5]])
        np.testing.assert_equal(
            combine_masks(alpha, flame, hair), [[255, 128, 0], [64, 0, 102]]
        )
        # A failed fit or no face projects no reconstruction foreground.
        np.testing.assert_equal(
            combine_masks(alpha, np.zeros_like(alpha), hair), np.zeros_like(alpha)
        )
        # Bald subjects may legitimately have no hair pixels at all.
        np.testing.assert_equal(
            combine_masks(alpha, flame, np.zeros_like(alpha)),
            np.rint(alpha * flame * 255).astype(np.uint8),
        )

    def test_reject_mismatched_masks_or_invalid_values(self):
        with self.assertRaises(ValueError):
            combine_masks(np.ones((2, 2)), np.ones((2, 3)), np.zeros((2, 2)))
        for bad in [np.nan, 1.01, -0.1]:
            with self.assertRaises(ValueError):
                combine_masks([[bad]], [[1]], [[0]])

    def test_missing_semantic_mask_cannot_fall_back_to_full_head(self):
        with self.assertRaises(ValueError):
            frontal_topology([[0, 1, 2]], {"face": [0, 1, 2]}, 3)


if __name__ == "__main__":
    unittest.main()

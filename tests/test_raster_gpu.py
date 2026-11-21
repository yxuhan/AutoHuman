"""GPU regression: orthographic handedness, visibility and nonlinear per-pixel field."""

import unittest
from unittest.mock import patch
import numpy as np


class RasterTests(unittest.TestCase):
    def test_visible_surface_queries_xyz_instead_of_interpolating_vertex_colors(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        import sys
        from types import ModuleType
        from autohuman.reconstruct.scan import render_volume

        class Field:
            def __init__(self, *args):
                pass

            def render(self, xyz, valid, chunk_size):
                return (
                    torch.cat(
                        [xyz[:, 0:1] ** 2, (xyz[:, 1:2] + 1) / 2, xyz[:, 2:3] + 0.5], 1
                    )
                    * valid
                )

        triangle = np.array([[-0.9, -0.9, 0], [0.9, -0.9, 0], [0, 0.9, 0]], float)
        vertices = np.concatenate([triangle, triangle + [0, 0, 0.2]])
        module = ModuleType("registration.volume_texture")
        module.VolumeTextureAppearance = Field
        with patch.dict(sys.modules, {"registration.volume_texture": module}):
            image, ids = render_volume(vertices, [[0, 1, 2], [3, 4, 5]], None, 64, 1.0)
        self.assertEqual(ids.tolist(), [1])  # +Z surface must occlude the back triangle
        self.assertEqual(int(image[32, 32, 3]), 255)
        self.assertLess(
            int(image[32, 32, 0]), 3
        )  # x² at the pixel; interpolated vertex RGB would be >80
        self.assertAlmostEqual(int(image[32, 32, 2]), 179, delta=1)
        self.assertGreater(
            int(image[20, 32, 1]), int(image[40, 32, 1])
        )  # +Y is at the top


if __name__ == "__main__":
    unittest.main()

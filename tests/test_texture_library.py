from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from autohuman.reflectance.domain import ROOT
from autohuman.shared import read
from autohuman.texture_completion.run import select_donor


class TextureLibraryTests(unittest.TestCase):
    def test_bundled_base_color_selects_its_own_normal(self):
        cfg = read(ROOT / 'autohuman/reflectance/settings.json')
        colors, normals = (ROOT / cfg[k] for k in ('diffuse_database', 'normal_database'))
        with Image.open(colors / 'Ada.png') as img:
            observed = np.array(img.convert('RGBA'))
        observed[:, :, 3] = 255
        pair = select_donor(colors, normals, observed)
        self.assertEqual(Path(pair['diffuse']), colors / 'Ada.png')
        self.assertEqual(Path(pair['normal']), normals / 'Ada.png')

    def test_unpaired_files_are_rejected_before_matching(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for kind, stem in [('base_color', 'a'), ('normal', 'b')]:
                (root / kind).mkdir()
                Image.new('RGB', (8, 8)).save(root / kind / (stem + '.png'))
            with self.assertRaisesRegex(ValueError, 'Unpaired texture names'):
                select_donor(root / 'base_color', root / 'normal', None)

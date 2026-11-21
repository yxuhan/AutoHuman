import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from autohuman.support.appearance import sheets


class BundledCatalogTests(unittest.TestCase):
    def test_build_qwen_candidates_from_bundled_assets(self):
        root = Path(__file__).resolve().parents[1] / "data/appearance/appearance_v1"
        catalog = json.loads((root / "catalog.json").read_text(encoding="utf-8"))
        self.assertEqual(catalog["patterns"], [f"Iris{i:03d}" for i in range(1, 10)])
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            sheets(catalog, root, output)
            for name in ("iris_patterns", "iris_colors", "skin", "skin_full_palette"):
                with Image.open(output / (name + ".png")) as image:
                    image.verify()

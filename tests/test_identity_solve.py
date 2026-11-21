"""Warning handling follows UE's warning-only enum, without accepting bad rigs."""
from enum import Enum
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class Codes(Enum):
    NONE = 0
    SOLVE_FAILED = 25
    BROWS_FAILED = 26
    BROWS_PROJECTION_WARNING = 30


class IdentitySolveTests(unittest.TestCase):
    def exercise(self, code, conformed=True, rig_valid=True):
        saved = Mock()
        unreal = SimpleNamespace(IdentityErrorCode=Codes, ConformType=SimpleNamespace(SOLVE=1),
            EditorAssetLibrary=SimpleNamespace(save_loaded_asset=saved),
            EditorLoadingAndSavingUtils=SimpleNamespace(get_dirty_content_packages=lambda:[]))
        with patch.dict(sys.modules, {"unreal":unreal, "character_common":SimpleNamespace()}):
            spec=importlib.util.spec_from_file_location("creation_solve_test",ROOT/'metahuman_identity/creation_runtime.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        face=Mock();face.conform.return_value=code;face.get_editor_property.return_value=conformed
        face.is_conformal_rig_valid.return_value=rig_valid
        with tempfile.TemporaryDirectory() as d:
            module.OUTPUT=Path(d);module.ASSETS='/Game/Test';module.STATE.update(identity=Mock(),face=face)
            should_pass=code in (Codes.NONE,Codes.BROWS_PROJECTION_WARNING) and conformed and rig_valid
            if should_pass:
                module.solve_identity();saved.assert_called_once()
            else:
                with self.assertRaisesRegex(RuntimeError,'Identity Solve failed'):module.solve_identity()
                saved.assert_not_called()
            report=json.loads((Path(d)/'identity_solve.json').read_text())
            self.assertEqual(report['accepted'],should_pass)
            self.assertEqual(report['warning_only'],code==Codes.BROWS_PROJECTION_WARNING)

    def test_valid_face_solve_accepts_only_the_native_brow_warning(self):
        for code in Codes:
            with self.subTest(code=code):self.exercise(code)

    def test_warning_does_not_hide_missing_geometry_or_invalid_rig(self):
        for code in (Codes.NONE,Codes.BROWS_PROJECTION_WARNING):
            for conformed,rig_valid in [(False,True),(True,False),(False,False)]:
                with self.subTest(code=code,conformed=conformed,rig_valid=rig_valid):
                    self.exercise(code,conformed,rig_valid)


if __name__=='__main__':unittest.main()

"""Offline tests of native-stage coordinate, proof, and restart contracts (no fake UE solves)."""

from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "client"), str(ROOT / "metahuman_identity"), str(ROOT)]
from common import read, write, sha
import eye_crease_contract as contract
from eye_crease_stages import prepare
from autohuman.crease_contract import CHECKPOINT_SHA256, DETECTOR_ID


class UEContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = Path(tmp.name)
        self.first = contract.first_dir(self.job)
        self.first.mkdir(parents=True)

    def test_solved_projection_not_tracker_coordinates(self):
        first = self.first
        write(
            first / "identity_mesh_unlit.json",
            {"rotation": [0, 0, 0], "position": [0, 0, 0], "fov": 90},
        )
        (first / "identity_mesh_unlit.png").write_bytes(
            b"\x89PNG\r\n\x1a\n" + bytes(8) + struct.pack(">II", 128, 128)
        )
        xyz = [[64, y, z] for y, z in [(10, 0), (16, 3), (22, 2), (-10, 0), (-16, 3), (-22, 2)]]
        write(first / "identity_alignment.json", {"pose_aligned_ue": xyz})
        ids = {"crv_eyelid_upper_l": [0, 1, 2], "crv_eyelid_upper_r": [3, 4, 5]}
        tracked = {
            k: {"active": True, "points": [[65 + xyz[i][1], 64 - xyz[i][2]] for i in v]}
            for k, v in ids.items()
        }
        write(first / "landmarks.json", {"curves": tracked, "width": 128, "height": 128})
        contract.solved_lids(first, ids)
        lids = read(first / "solved_lids.json")
        self.assertEqual(lids["vertex_ids"]["crv_lid_upper_l"], [2, 1, 0])
        self.assertAlmostEqual(lids["curves"]["crv_lid_upper_r"][0][0], 42)
        self.assertAlmostEqual(lids["mean_distance_to_tracked_px"]["crv_lid_upper_l"], 1)
        self.assertNotEqual(
            lids["curves"]["crv_lid_upper_l"], tracked["crv_eyelid_upper_l"]["points"][::-1]
        )
        write(
            first / "identity_mesh_unlit.json",
            {"rotation": [0, 180, 0], "position": [0, 0, 0], "fov": 90},
        )
        with self.assertRaisesRegex(ValueError, "frontal"):
            contract.solved_lids(first, ids)

    def setup_reference(self):
        first, j = self.first, self.job
        cfg = {"asset_directory": "/Game/Personalized/Test", "inputs": {}}
        write(j / "request.json", {"eye_crease": DETECTOR_ID})
        for k in ("mesh", "scan_albedo"):
            (j / k).write_text(k)
            cfg["inputs"][k] = str(j / k)
        write(j / "ue_config.json", cfg)
        write(
            j / "scan_manifest.json",
            {"mesh": {"sha256": sha(j / "mesh")}, "texture": {"sha256": sha(j / "scan_albedo")}},
        )
        for name in contract.FIRST_FILES:
            (first / name).write_bytes(b"test")
        (first / "metahuman_face.obj").write_text("v 1 2 3\n")
        write(first / "identity_solve.json", {"accepted": True})
        write(first / "geometry.json", {"mesh": {"sha256": sha(first / "metahuman_face.obj")}})
        write(first / "solved_lids.json", {"width": 128, "height": 128})
        name = "Personalized/Test/Identity.uasset"
        digest = sha(first / "identity_mesh_unlit.png")
        write(first / "geometry_assets.json", {"identities": {"Test": {}}, "files": {name: digest}})
        with zipfile.ZipFile(first / "geometry_assets.zip", "w") as zipf:
            zipf.writestr(name, b"test")
        contract.write_reference(j)
        points = {
            f"crv_eyecrease_{s}": [[80 - i if s == "l" else 20 + i, 33.25] for i in range(12)]
            for s in "lr"
        }
        ann = {
            "width": 128,
            "height": 128,
            "detector_id": DETECTOR_ID,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "reference_sha256": sha(first / "reference.json"),
            "image_sha256": sha(first / "identity_mesh_unlit.png"),
            "landmarks_sha256": sha(first / "solved_lids.json"),
            "valid": {s: [True] * 12 for s in "lr"},
            "curves": points,
        }
        from autohuman.crease_fit import fitted_annotation

        raw = j / "eye_crease/raw_prediction.json"
        write(raw, ann)
        ann = fitted_annotation(first, raw)
        write(j / "eye_crease/curves.json", ann)
        return cfg, name, ann

    def test_restarts_from_archived_identity_not_stale_worker(self):
        cfg, name, _ = self.setup_reference()
        content = self.job / "Content"
        path = content / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b"wrong")
        (path.parent / "residue").touch()
        other = content / "Other.uasset"
        other.touch()
        prepare("geometry_second", self.job, cfg, content)
        self.assertEqual(path.read_bytes(), b"test")
        self.assertFalse((path.parent / "residue").exists())
        self.assertTrue(other.exists())
        (self.first / "geometry_assets.zip").write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "first archive"):
            prepare("geometry_second", self.job, cfg, content)

    def test_final_proof_and_identity_inputs_invalidate_caches(self):
        cfg, name, ann = self.setup_reference()
        j = self.job
        self.assertTrue(contract.first_geometry_ready(j))
        self.assertFalse(contract.second_geometry_matches(j))
        mesh = j / "metahuman_face.obj"
        mesh.write_text("v 1 2 3.5\n")
        write(j / "geometry.json", {"mesh": {"sha256": sha(mesh)}})
        write(j / "identity_solve.json", {"accepted": True})
        write(j / "identity_alignment.json", {})
        write(
            j / "eye_crease_applied.json",
            {
                "annotation_sha256": sha(j / "eye_crease/curves.json"),
                "curves": {
                    k: {"active": True, "visible": True, "points": v}
                    for k, v in ann["curves"].items()
                },
            },
        )
        contract.record_second(j)
        self.assertTrue(contract.second_geometry_matches(j))
        self.assertEqual(read(j / "geometry.json")["eye_crease"]["mesh_delta"]["max_cm"], 0.5)
        mesh.write_text("v 1 2 3.6\n")
        self.assertFalse(contract.second_geometry_matches(j))
        (j / "scan_albedo").write_text("replaced")
        self.assertFalse(contract.first_geometry_ready(j))

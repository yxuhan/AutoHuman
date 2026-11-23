from pathlib import Path, PurePosixPath
import tempfile
import unittest

from autohuman.cli import effective_settings
from autohuman.shared import qwen_environment, server_settings, sha, video_candidates


class RequestTests(unittest.TestCase):
    def test_bald_flag_overrides_settings_without_changing_other_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp) / "settings.json"
            settings.write_text('{"bald_edit": false, "iterations": 12}')

            without_flag = effective_settings(settings)
            with_flag = effective_settings(settings, bald=True)

            self.assertFalse(without_flag["bald_edit"])
            self.assertTrue(with_flag["bald_edit"])
            self.assertEqual(with_flag["iterations"], 12)

    def test_bald_flag_matches_saved_request_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp) / "settings.json"
            settings.write_text('{"bald_edit": false}')
            saved = {"bald_edit": True}

            self.assertEqual(saved, effective_settings(settings, bald=True))
            self.assertNotEqual(saved, effective_settings(settings))

    def test_bald_flag_preserves_existing_enabled_setting(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp) / "settings.json"
            settings.write_text('{"bald_edit": true}')

            self.assertEqual(
                effective_settings(settings), effective_settings(settings, bald=True)
            )

    def test_int8_is_default_but_bf16_is_supported(self):
        qwen = {"model": "models/qwen-test", "python": "/opt/bin/python"}

        def mode(**overrides):
            return qwen_environment({"qwen_image": {**qwen, **overrides}})[
                "QWEN_IMAGE_ACCELERATION"
            ]

        self.assertEqual(mode(), "int8")
        self.assertEqual(mode(acceleration="bf16"), "bf16")
        with self.assertRaises(ValueError):
            mode(acceleration="automatic")

    def test_changed_server_settings_cannot_reuse_cached_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "server.yaml"
            cfg.write_text("qwen_image: {acceleration: int8}\n")
            request = {"server_config": str(cfg), "server_config_sha256": sha(cfg)}
            self.assertEqual(
                server_settings(request)["qwen_image"]["acceleration"], "int8"
            )
            cfg.write_text("qwen_image: {acceleration: bf16}\n")
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                server_settings(request)

    def test_video_is_scoped_to_remote_job_on_any_client_os(self):
        job = PurePosixPath("/srv/AutoHuman/runs/autohuman/Subject01")
        video = job / "inputs/video.mov"
        self.assertEqual(video_candidates(job, str(video)), (video,))
        with self.assertRaises(ValueError):
            video_candidates(job, str(job.parent / "Other/inputs/video.mov"))

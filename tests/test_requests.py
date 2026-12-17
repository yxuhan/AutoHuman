from pathlib import Path, PurePosixPath
import tempfile
import unittest
from unittest import mock

from autohuman.cli import effective_settings
from autohuman.shared import qwen_environment, server_settings, sha, video_candidates


class RequestTests(unittest.TestCase):
    def test_endpoint_is_bound_to_nondefault_api_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp) / 'settings.json'
            settings.write_text('{"iterations":12}')
            beijing = effective_settings(settings, low_vram=True)
            singapore = effective_settings(settings, low_vram=True,
                                           qwen_base_url='https://dashscope-intl.aliyuncs.com/')
            self.assertNotIn('qwen_base_url', beijing)
            self.assertEqual(singapore['qwen_base_url'], 'https://dashscope-intl.aliyuncs.com')
            self.assertNotEqual(beijing, singapore)
            self.assertEqual(effective_settings(settings), effective_settings(
                settings, qwen_base_url='https://dashscope-intl.aliyuncs.com'))

    def test_low_vram_config_reuses_geo_without_resolving_local_qwen(self):
        from autohuman.conda_env import resolve_config
        cfg = {'conda_envs': {'geo': 'autohuman-geo', 'rdf': 'autohuman-rdf', 'qwen': 'autohuman-qwen'},
               'qwen_image': {'model': 'unused-local-model'}}
        def interpreter(name):
            if name == 'autohuman-qwen':
                raise AssertionError('API profile must not require the local Qwen environment')
            return '/envs/' + name + '/bin/python'
        with mock.patch('autohuman.conda_env.python_for', side_effect=interpreter):
            resolved = resolve_config(cfg, Path('/srv/AutoHuman'), low_vram=True)
        self.assertEqual(resolved['paths']['vlm_python'], '/envs/autohuman-geo/bin/python')
        self.assertEqual(resolved['qwen_image']['python'], '/envs/autohuman-geo/bin/python')
        self.assertEqual(cfg['conda_envs']['qwen'], 'autohuman-qwen')

    def test_bundled_default_and_preserved_local_config_use_actual_file_hash(self):
        from autohuman.shared import server_config_path
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / 'configs').mkdir()
            default = root / 'configs/default.yaml'
            local = root / 'configs/server.local.yaml'
            default.write_text('qwen_image: {acceleration: int8}\n')
            with mock.patch('autohuman.shared.ROOT', root):
                self.assertEqual(server_config_path('configs/default.yaml'), default)
                local.write_text('qwen_image: {acceleration: bf16}\n')
                self.assertEqual(server_config_path('configs/default.yaml'), local)
                request = {'server_config': 'configs/default.yaml', 'server_config_sha256': sha(local)}
                self.assertEqual(server_settings(request)['qwen_image']['acceleration'], 'bf16')
                local.write_text('qwen_image: {acceleration: int8}\n')
                with self.assertRaisesRegex(ValueError, 'configuration changed'):
                    server_settings(request)

    def test_default_settings_leave_feature_flags_to_cli(self):
        import json

        settings = Path(__file__).resolve().parents[1] / "autohuman/settings.json"
        saved = json.loads(settings.read_text())
        self.assertNotIn("bald_edit", saved)
        self.assertNotIn("eye_crease", saved)
        self.assertFalse(effective_settings(settings)["bald_edit"])
        self.assertTrue(effective_settings(settings, bald=True)["bald_edit"])
        self.assertEqual(json.loads(settings.read_text()), saved)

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
            saved = {"bald_edit": True, "qwen_image_acceleration": "int8"}

            self.assertEqual(saved, effective_settings(settings, bald=True))
            self.assertNotEqual(saved, effective_settings(settings))

    def test_bald_requires_flag_even_with_enabled_setting(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp) / "settings.json"
            settings.write_text('{"bald_edit": true}')

            self.assertFalse(effective_settings(settings)["bald_edit"])
            self.assertTrue(effective_settings(settings, bald=True)["bald_edit"])
            self.assertEqual(settings.read_text(), '{"bald_edit": true}')

    def test_bald_defaults_to_disabled_when_setting_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp) / "settings.json"
            settings.write_text('{"iterations": 12}')

            self.assertEqual(
                effective_settings(settings), {"iterations": 12, "bald_edit": False}
            )
            self.assertEqual(
                effective_settings(settings, bald=True),
                {"iterations": 12, "bald_edit": True, "qwen_image_acceleration": "int8"},
            )

    def test_local_bald_mode_is_bound_to_job_and_overrides_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text('{"qwen_image_acceleration": "bf16"}')
            cfg = Path(tmp) / "server.yaml"
            fast = effective_settings(path, bald=True)
            offload = effective_settings(path, bald=True, qwen_cpu_offload=True)
            self.assertNotEqual(fast, offload)
            for mode in ("int8", "bf16"):
                cfg.write_text(f"qwen_image: {{model: test, python: python, acceleration: {mode}}}\n")
                request = {"server_config": str(cfg), "server_config_sha256": sha(cfg)}
                for settings, expected in ((fast, "int8"), (offload, "bf16"), ({"bald_edit": True}, mode)):
                    server = server_settings({**request, "settings": settings})
                    self.assertEqual(qwen_environment(server)["QWEN_IMAGE_ACCELERATION"], expected)
                self.assertEqual(sha(cfg), request["server_config_sha256"])

    def test_offload_only_applies_to_local_bald(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text('{"qwen_image_acceleration": "bf16"}')
            for options in ({}, {"bald": True, "low_vram": True}):
                standard = effective_settings(path, **options)
                self.assertNotIn("qwen_image_acceleration", standard)
                self.assertEqual(standard, effective_settings(path, qwen_cpu_offload=True, **options))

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

    def test_low_vram_is_opt_in_and_bound_to_saved_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp) / "settings.json"
            settings.write_text('{"iterations": 12}')
            standard = effective_settings(settings)
            low = effective_settings(settings, low_vram=True)
            self.assertNotIn("low_vram", standard)
            self.assertTrue(low["low_vram"])
            self.assertEqual(low["low_vram_profile"], "qwen-api-v3")
            self.assertFalse(low["bald_edit"])
            self.assertNotEqual(standard, low)
            self.assertEqual(low, effective_settings(settings, low_vram=True))
            self.assertEqual(settings.read_text(), '{"iterations": 12}')

    def test_low_vram_forces_unquantized_bald_without_changing_server_config(self):
        server = {"qwen_image": {"model": "models/qwen-test", "python": "/opt/bin/python", "acceleration": "int8"}}
        low = qwen_environment(server, low_vram=True)
        self.assertEqual(low["QWEN_IMAGE_ACCELERATION"], "bf16")
        self.assertEqual(low["AUTOHUMAN_LOW_VRAM"], "1")
        normal = qwen_environment(server)
        self.assertEqual(normal["QWEN_IMAGE_ACCELERATION"], "int8")
        self.assertEqual(normal["AUTOHUMAN_LOW_VRAM"], "0")
        self.assertEqual(server["qwen_image"]["acceleration"], "int8")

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

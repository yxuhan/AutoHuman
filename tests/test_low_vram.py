import copy
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest import mock

from autohuman.low_vram import (
    accumulate_texture_source, appearance_placement, checkpoint_prior,
    environment, requested, texture_command,
    release_cuda_cache,
)


class ProfileTests(unittest.TestCase):
    def test_profile_does_not_leak_between_jobs(self):
        with mock.patch.dict(os.environ, environment(True)):
            self.assertTrue(requested())
            with mock.patch.dict(os.environ, environment(False)):
                self.assertFalse(requested())

    def test_parent_cache_cleanup_does_not_initialize_cuda(self):
        cuda = SimpleNamespace(is_initialized=mock.Mock(return_value=False), empty_cache=mock.Mock())
        with mock.patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}):
            release_cuda_cache()
            cuda.empty_cache.assert_not_called()
            cuda.is_initialized.return_value = True
            release_cuda_cache()
            cuda.empty_cache.assert_called_once_with()

    def test_appearance_offload_keeps_the_default_placement_opt_in(self):
        self.assertEqual(appearance_placement(False), {"device_map": {"": "cuda:0"}})
        self.assertEqual(appearance_placement(True),
                         {"device_map": "auto", "max_memory": {0: "6GiB", "cpu": "96GiB"}})

    def test_texture_command_preserves_arguments_and_python_flags(self):
        arguments = ["--data_root", "a path", "--variant", "", "--device", "1"]
        for flags in ([], ["-u", "-B"]):
            cmd = ["python", *flags, "upstream.py", *arguments]
            wrapped = list(map(str, texture_command(cmd, "uv")))
            self.assertEqual(wrapped[:1+len(flags)], ["python", *flags])
            self.assertEqual(wrapped[-len(arguments):], arguments)
            self.assertTrue(wrapped[1+len(flags)].endswith("texture_train.py"))

    def test_bald_low_vram_bypasses_quantization_and_does_not_tile_vae(self):
        from autohuman.reconstruct import qwen_edit
        pipe = SimpleNamespace()
        factory = mock.Mock(return_value=pipe)
        modules = {"torch": SimpleNamespace(bfloat16="bf16"),
                   "diffusers": SimpleNamespace(QwenImage21Pipeline=SimpleNamespace(from_pretrained=factory))}
        with mock.patch.dict(sys.modules, modules), mock.patch.object(qwen_edit, "offload_bald_pipeline") as offload:
            self.assertIs(qwen_edit.load_pipeline(Path("model"), "int8", "cuda:0", True), pipe)
        factory.assert_called_once_with(Path("model"), dtype="bf16", local_files_only=True)
        offload.assert_called_once_with(pipe, "cuda:0")

    def test_bald_wrapper_forwards_nested_texture_separator_unchanged(self):
        from autohuman.reconstruct.bald_views import parse_args
        for low_vram in (False, True):
            command = ["python", "-u", "train.py", "--img_root", "image path", "--mask_root", "mask path"]
            if low_vram:
                command = list(map(str, texture_command(command, "volume")))
            args = parse_args(["--workspace", "work path", "--command", *command])
            self.assertEqual(args.workspace, Path("work path"))
            self.assertEqual(args.command, command)
        with self.assertRaises(SystemExit):
            parse_args(["--workspace", "work path", "--command"])

    def test_bald_child_uses_saved_environment_even_with_int8_default(self):
        from autohuman.reconstruct.qwen_edit import parse_args
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);(root/"model_index.json").write_text('{}');image=root/"frame.png";image.touch()
            with mock.patch.dict(os.environ, {**environment(True), "QWEN_IMAGE_ACCELERATION": "int8"}):
                args = parse_args(["--model", str(root), "--inputs", str(image), "--out_dir", str(root/"out")])
            self.assertTrue(args.low_vram)
            self.assertEqual(args.acceleration, "bf16")

    def test_unknown_upstream_loop_fails_before_running_training(self):
        with self.assertRaisesRegex(RuntimeError, "training loop changed"):
            accumulate_texture_source("print('changed upstream')", "img")


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch numerical checks run in the server environment")
class NumericalTests(unittest.TestCase):
    def test_microbatch_preserves_updates_and_gradient_mean_for_short_batches(self):
        import torch

        for key in ("img", "pixels"):
            source = '''class Trainer:
    def optimize(self):
        optimizer = self.optimizer
        grad_scaler = self.scaler
        for i in range(2):
            for data in self.dataloader:
                self.seen.append(len(data["KEY"]))
                loss = (self.network(data["KEY"]) - data["target"]).square().mean()
                optimizer.zero_grad()
                grad_scaler.scale(loss).backward()
                grad_scaler.step(optimizer)
                grad_scaler.update()

            if i % opt.vis_freq == 0:
                self.validations += 1
'''.replace("KEY", key)
            modified = accumulate_texture_source(source, key)
            torch.manual_seed(6)
            initial = torch.nn.Linear(3, 2).double()
            batches = [{key: torch.randn(n, 3, dtype=torch.double),
                        "target": torch.randn(n, 2, dtype=torch.double),
                        "names": [str(i) for i in range(n)]} for n in (4, 4, 2)]
            states, trainers = [], []
            for program in (source, modified):
                namespace = {"opt": SimpleNamespace(vis_freq=1)}
                exec(compile(program, "fixture.py", "exec"), namespace)
                trainer = namespace["Trainer"]()
                trainer.network = copy.deepcopy(initial)
                trainer.optimizer = torch.optim.Adam(trainer.network.parameters(), lr=.01)
                trainer.scaler = SimpleNamespace(scale=lambda loss: loss,
                    step=lambda optimizer: optimizer.step(), update=mock.Mock())
                trainer.dataloader = batches;trainer.seen=[];trainer.validations=0
                trainer.optimize()
                states.append(trainer.network.state_dict());trainers.append(trainer)
            for name in states[0]:
                torch.testing.assert_close(states[0][name], states[1][name], rtol=1e-12, atol=1e-12)
            self.assertEqual(trainers[0].scaler.update.call_count, 6)
            self.assertEqual(trainers[1].scaler.update.call_count, 6)
            self.assertEqual(trainers[1].seen, [1]*20)
            self.assertEqual(trainers[1].validations, 2)

    def test_checkpoint_keeps_frozen_prior_input_gradients_and_rng(self):
        import torch
        from torch import nn

        class DBlock(nn.Module):
            def __init__(self):super().__init__();self.linear=nn.Linear(3, 3)
            def forward(self, x, cond):
                return torch.nn.functional.dropout(self.linear(x)+cond["bias"], p=.2, training=True).tanh()
        class UBlock(DBlock):
            pass
        class Prior(nn.Module):
            def __init__(self):super().__init__();self.down=DBlock();self.up=UBlock()
            def forward(self, x, cond):return self.up(self.down(x, cond), cond)
        torch.manual_seed(18)
        baseline=Prior().double().requires_grad_(False)
        wrapped=copy.deepcopy(baseline)
        self.assertEqual(checkpoint_prior(wrapped), 2)
        self.assertEqual(checkpoint_prior(wrapped), 2)
        x=torch.randn(2, 3, dtype=torch.double)
        cond={"bias": torch.randn(1, 3, dtype=torch.double)}
        results=[]
        for model in (baseline, wrapped):
            torch.manual_seed(42)
            value=x.clone().requires_grad_();output=model(value, cond);output.square().sum().backward()
            results.append((output.detach(), value.grad))
        for expected, actual in zip(*results):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in wrapped.parameters()))


if __name__ == "__main__":
    unittest.main()

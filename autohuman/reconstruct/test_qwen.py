"""Offline regression tests for both Qwen profiles and calibrated pixel coordinates."""
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from autohuman.reconstruct.qwen_edit import load_pipeline, pad_view, parse_args


class QwenTests(unittest.TestCase):
    def test_even_and_odd_padding_preserves_every_pixel(self):
        def dimensions(area, ratio):
            width = math.sqrt(area * ratio)
            return round(width/32)*32, round(width/ratio/32)*32, None

        for w, h in ((65, 78), (96, 64), (45, 97), (720, 960)):
            pixels = np.random.default_rng(7).integers(256, size=(h, w, 4), dtype=np.uint8)
            padded, (l, t, r, b), side = pad_view(Image.fromarray(pixels), 32, dimensions)
            self.assertEqual((w+l+r, h+t+b), padded.size)
            self.assertEqual(padded.size, dimensions(side**2, padded.width/padded.height)[:2])
            np.testing.assert_array_equal(np.array(padded)[t:t+h, l:l+w], pixels)
            np.testing.assert_array_equal(np.array(padded)[0, 0], pixels[0, 0])
            np.testing.assert_array_equal(np.array(padded)[-1, -1], pixels[-1, -1])

    def test_default_profile_and_cli_override(self):
        with TemporaryDirectory() as tmp:
            model = Path(tmp)
            index = model / 'model_index.json'
            index.write_text('{}')
            image = model / 'frame.png'
            image.touch()
            args = ['--inputs', str(image), '--out_dir', str(model/'out')]
            with patch.dict(os.environ, {'QWEN_IMAGE_MODEL': str(model)}, clear=True):
                self.assertEqual(parse_args(args).acceleration, 'int8')
                self.assertEqual(parse_args(args + ['--acceleration', 'bf16']).acceleration, 'bf16')
                with patch.dict(os.environ, {'QWEN_IMAGE_ACCELERATION': 'bf16'}):
                    self.assertEqual(parse_args(args).acceleration, 'bf16')
                    self.assertEqual(parse_args(args + ['--acceleration', 'int8']).acceleration, 'int8')

    def test_profile_placement(self):
        model = Path('model')
        for profile in ('int8', 'bf16'):
            modules = {name: Mock() for name in ('diffusers', 'transformers', 'torch')}
            with patch.dict(sys.modules, modules):
                pipe = load_pipeline(model, profile, 'cuda:1')
            loader = modules['diffusers'].QwenImage21Pipeline.from_pretrained
            kwargs = {'dtype': modules['torch'].bfloat16, 'local_files_only': True}
            enc = modules['transformers'].Qwen3VLForConditionalGeneration.from_pretrained
            if profile == 'bf16':
                enc.assert_not_called()
                pipe.enable_model_cpu_offload.assert_called_once_with(device='cuda:1')
                pipe.to.assert_not_called()
            else:
                bnb = modules['transformers'].BitsAndBytesConfig
                bnb.assert_called_once_with(load_in_8bit=True)
                enc.assert_called_once_with(model/'text_encoder', quantization_config=bnb.return_value,
                                            device_map={'': 'cuda:1'}, **kwargs)
                kwargs['text_encoder'] = enc.return_value
                pipe.vae.enable_tiling.assert_called_once_with()
                pipe.to.assert_called_once_with('cuda:1')
                pipe.enable_model_cpu_offload.assert_not_called()
            loader.assert_called_once_with(model, **kwargs)


if __name__ == '__main__':
    unittest.main()

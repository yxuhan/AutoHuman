"""Edit calibrated views with a local Qwen-Image-2.1-Turbo checkpoint."""
import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from autohuman.low_vram import requested, offload_bald_pipeline


DEFAULT_PROMPT = (
    "Make the person completely bald. Remove all scalp hair and stray hairs crossing the face. "
    "Preserve identity, facial geometry, expression, pose, lighting, framing, eyebrows and eyelashes exactly."
)


def pad_view(image, multiple, calculate_dimensions):
    import numpy as np
    from PIL import Image

    width, height = image.size
    extra_x, extra_y = -width % multiple, -height % multiple
    left, top = extra_x // 2, extra_y // 2
    right, bottom = extra_x - left, extra_y - top
    padded = Image.fromarray(np.pad(np.asarray(image.convert("RGBA")),
                                    ((top, bottom), (left, right), (0, 0)), mode="edge"))
    pw, ph = padded.size
    area_side = round(math.sqrt(pw * ph))
    for delta in range(65):
        for side in (area_side - delta, area_side + delta):
            if side > 0 and calculate_dimensions(side**2, pw / ph)[:2] == (pw, ph):
                return padded, (left, top, right, bottom), side
    raise ValueError(f"Cannot preserve conditioning resolution for padded size {pw}x{ph}")


def load_pipeline(model, acceleration, device, low_vram=False):
    import torch
    from diffusers import QwenImage21Pipeline

    kwargs = {"dtype": torch.bfloat16, "local_files_only": True}
    if low_vram:
        pipe = QwenImage21Pipeline.from_pretrained(model, **kwargs)
        offload_bald_pipeline(pipe, device)
    elif acceleration == "int8":
        from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        # Only the multimodal conditioning encoder is quantized, not the denoiser.
        kwargs["text_encoder"] = Qwen3VLForConditionalGeneration.from_pretrained(
            model / "text_encoder", quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map={"": device}, **kwargs,
        )
        pipe = QwenImage21Pipeline.from_pretrained(model, **kwargs)
        pipe.to(device)
        pipe.vae.enable_tiling()
    elif acceleration == "bf16":
        pipe = QwenImage21Pipeline.from_pretrained(model, **kwargs)
        pipe.enable_model_cpu_offload(device=device)
    else:
        raise ValueError(f"Unknown acceleration profile: {acceleration}")
    return pipe


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--out_dir", type=Path, required=True, help="New output directory")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--model", default=os.environ.get("QWEN_IMAGE_MODEL"), type=Path,
                        help="Local Diffusers-format Qwen-Image-2.1-Turbo directory (or QWEN_IMAGE_MODEL)")
    parser.add_argument("--acceleration", choices=("bf16", "int8"),
                        default=os.environ.get("QWEN_IMAGE_ACCELERATION", "int8"))
    parser.add_argument("--steps", type=int, default=8, help="Turbo uses the schedule in its model_index.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--low-vram", action="store_true", default=requested(),
                        help="Keep BF16 weights and VAE execution; offload text/transformer layers to CPU")
    args = parser.parse_args(argv)
    if not args.low_vram and (not args.model or not (args.model / "model_index.json").is_file()):
        parser.error("Set --model or QWEN_IMAGE_MODEL to a local Diffusers model directory")
    if len({p.stem for p in args.inputs}) != len(args.inputs):
        parser.error("Input images must have distinct stems")
    if not all(p.is_file() for p in args.inputs):
        parser.error("One or more input files do not exist")
    if args.acceleration not in ("bf16", "int8"):
        parser.error("QWEN_IMAGE_ACCELERATION must be bf16 or int8")
    if args.low_vram:
        args.acceleration = "bf16"
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.low_vram:
        from autohuman.qwen_api import bald_main
        return bald_main(args)
    import torch
    from PIL import Image
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    load_started = time.monotonic()
    pipe = load_pipeline(args.model, args.acceleration, args.device, args.low_vram)
    multiple = pipe.vae_scale_factor * 2
    manifest = dict(model=str(args.model), acceleration=args.acceleration, low_vram=args.low_vram, prompt=args.prompt,
                    requested_steps=args.steps, seed=args.seed, padding_multiple=multiple,
                    model_load_seconds=round(time.monotonic() - load_started, 2), images=[])
    for path in args.inputs:
        started = time.monotonic()
        with Image.open(path) as image:
            width, height = image.size
            padded, (left, top, right, bottom), resolution = pad_view(image, multiple, calculate_dimensions)
        torch.cuda.synchronize(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
        before = time.monotonic()
        generated = pipe(prompt=args.prompt, image=padded, width=padded.width, height=padded.height,
                         output_resolution=resolution, num_inference_steps=args.steps, use_kv_cache=True,
                         generator=torch.Generator(device="cpu").manual_seed(args.seed)).images[0]
        torch.cuda.synchronize(args.device)
        after = time.monotonic()
        if generated.size != padded.size:
            raise ValueError(f"Unexpected generated size {generated.size}; expected {padded.size}")
        cropped = generated.crop((left, top, left + width, top + height))
        original = out / f"{path.stem}_original{path.suffix.lower()}"
        edited = out / f"{path.stem}_bald.png"
        shutil.copy2(path, original)
        cropped.save(edited)
        finished = time.monotonic()
        manifest["images"].append(dict(input=str(path), original_copy=original.name, edited=edited.name,
            original_size=[width, height], padded_size=list(padded.size), output_size=list(cropped.size),
            padding_ltrb=[left, top, right, bottom], conditioning_output_resolution=resolution,
            preprocessing_seconds=round(before-started, 2), inference_seconds=round(after-before, 2),
            postprocessing_seconds=round(finished-after, 2), total_image_seconds=round(finished-started, 2),
            peak_allocated_gib=round(torch.cuda.max_memory_allocated(args.device) / 2**30, 2)))
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        print(f"Saved {edited.name} ({width}x{height}); inference {after - before:.2f}s", flush=True)


if __name__ == "__main__":
    main()

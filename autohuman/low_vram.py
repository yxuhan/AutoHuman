"""Faithful memory profile; imports GPU libraries only inside GPU helpers."""
import functools
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_FLAG = "AUTOHUMAN_LOW_VRAM"
PROFILE = "qwen-api-v3"


def requested():
    return os.environ.get(ENV_FLAG, "0") == "1"


def environment(enabled):
    # Explicitly clear inherited flags for ordinary jobs in a reused daemon.
    return {ENV_FLAG: "1" if enabled else "0"}


def request_settings(enabled):
    return {"low_vram": True, "low_vram_profile": PROFILE} if enabled else {}


def appearance_placement(enabled):
    if enabled:
        return {"device_map": "auto", "max_memory": {0: "6GiB", "cpu": "96GiB"}}
    return {"device_map": {"": "cuda:0"}}


def release_cuda_cache():
    """Release inactive parent allocations before a GPU subprocess starts."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        import gc
        gc.collect()
        torch.cuda.empty_cache()


def offload_bald_pipeline(pipe, device):
    import torch
    from diffusers.hooks import apply_group_offloading

    for component in (pipe.text_encoder, pipe.transformer):
        apply_group_offloading(
            component, onload_device=torch.device(device), offload_device=torch.device("cpu"),
            offload_type="leaf_level", use_stream=False,
        )
    # Keep the original VAE execution: tiling can change generated pixels.
    pipe.vae.to(device)


def checkpoint_prior(model):
    import torch
    from torch.utils.checkpoint import checkpoint

    count = 0
    for module in model.modules():
        if type(module).__name__ not in ("DBlock", "UBlock"):
            continue
        count += 1
        if getattr(module, "_autohuman_checkpointed", False):
            continue
        original = module.forward

        @functools.wraps(original)
        def forward(*args, _forward=original, **kwargs):
            if not torch.is_grad_enabled():
                return _forward(*args, **kwargs)
            # DPS still needs the input gradient with frozen model weights.
            return checkpoint(_forward, *args, use_reentrant=False, **kwargs)

        module.forward = forward
        module._autohuman_checkpointed = True
    if not count:
        raise RuntimeError("Low-VRAM checkpointing requires WildCap DBlock/UBlock modules")
    return count


def texture_command(command, kind):
    if kind not in ("volume", "uv"):
        raise ValueError("Unknown texture optimizer: " + kind)
    index = 1
    while index < len(command) and str(command[index]) in ("-u", "-B"):
        index += 1
    if index >= len(command):
        raise ValueError("Texture command lacks a Python script")
    return [*command[:index], ROOT / "autohuman/reconstruct/texture_train.py",
            "--kind", kind, "--", *command[index + 1:]]


def accumulate_texture_source(source, key):
    """Adapt the pinned STFR loop without changing a third-party checkout.

    Retain batch-4 sampling/order and one optimizer/scaler update per batch.
    Each view contributes its mean loss divided by the actual batch length,
    including a final short batch. Validation and losses remain upstream code.
    Fail before execution if the pinned loop no longer has the expected shape.
    """
    if key not in ("img", "pixels"):
        raise ValueError("Unknown texture batch key: " + key)
    anchor = "            for data in self.dataloader:\n"
    if source.count(anchor) != 1:
        raise RuntimeError("STFR training loop changed; review the low-VRAM adapter")
    start = source.index(anchor)
    end_marker = "\n            if i % opt.vis_freq"
    try:
        end = source.index(end_marker, start)
    except ValueError as exc:
        raise RuntimeError("STFR validation boundary changed") from exc
    body = source[start + len(anchor):end]
    for line in ("                optimizer.zero_grad()\n",
                 "                grad_scaler.step(optimizer)\n",
                 "                grad_scaler.update()\n"):
        if body.count(line) != 1:
            raise RuntimeError("STFR optimizer updates changed; review gradient accumulation")
        body = body.replace(line, "")
    backward = "grad_scaler.scale(loss).backward()"
    if body.count(backward) != 1:
        raise RuntimeError("STFR backward pass changed")
    body = body.replace(backward, f"grad_scaler.scale(loss / len(batch['{key}'])).backward()")
    body = "\n".join("    " + line if line else line for line in body.split("\n"))
    loop = ("            for batch in self.dataloader:\n"
            "                optimizer.zero_grad()\n"
            f"                for index in range(len(batch['{key}'])):\n"
            "                    data = {key: value[index:index+1] for key, value in batch.items()}\n"
            + body + "\n                grad_scaler.step(optimizer)\n"
            "                grad_scaler.update()\n")
    return source[:start] + loop + source[end:]

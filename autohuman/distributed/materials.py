"""Durable material stages for the direct MetaHuman workflow."""

import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from autohuman.shared import (
    alignment_directory,
    read_material_state,
    write_material_state,
)
from autohuman.shared import ROOT, artifact, read, sha, utc, write

PACKAGE = ROOT / "autohuman"


def run(job, state, delight_only):
    from autohuman.shared import server_settings
    from autohuman.shared import qwen_environment

    request = read(job / "request.json")
    from autohuman.low_vram import environment, PROFILE, release_cuda_cache
    low_vram = request["settings"].get("low_vram", False)
    os.environ.update(environment(low_vram))
    device = request["device"]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    from autohuman.delight.build_texture import build_texture
    from autohuman.delight.run import delight_views
    from autohuman.mask_texture.run import prepare
    from autohuman.reflectance.domain import material_settings, prepare_wildcap_crop
    from autohuman.texture_completion.run import complete_atlas

    server = server_settings(request)
    if request["settings"].get("bald_edit", False):
        os.environ.update(qwen_environment(server, low_vram))
    aligned = read(alignment_directory(job) / 'solved_alignment.json')
    if request.get('eye_crease'):
        from autohuman.crease_contract import verify_second_handoff
        verify_second_handoff(job, aligned)
    settings = material_settings(
        server,
        request.get("native_materials", {}),
        aligned["mesh"]["path"],
    )
    keys = (
        ("mesh",)
        if delight_only
        else (
            "mesh",
            "mask",
            "eyelid_mask",
            "diffusion_config",
            "diffusion_weights",
            "rcan_weights",
            "init_normal",
            "loss_exclusion",
        )
    )
    inputs = {
        "settings": settings,
        "server_delight": server["delight"],
        "files": {key: sha(settings[key]) for key in keys},
    }
    key = "delight_inputs" if delight_only else "inputs"
    if low_vram:
        inputs["low_vram_profile"] = PROFILE
    if key in state and state[key] != inputs:
        raise ValueError("Material inputs changed. Use a new job name.")
    state[key] = inputs
    write_material_state(job, state)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(device),
        K_DIFFUSION_USE_COMPILE="0",
        PYTHONDONTWRITEBYTECODE="1",
    )
    cuda = Path(server["paths"]["cuda_home"])
    env["CUDA_HOME"] = str(cuda)
    env["PATH"] = os.pathsep.join(
        (
            str(cuda / "bin"),
            str(Path(settings["python"]).parent),
            str(Path(sys.executable).parent),
            env.get("PATH", ""),
        )
    )

    def stage(name, operation, outputs=()):
        entry = state["stages"].get(name, {})
        if entry.get("status") == "succeeded":
            for item in entry["files"]:
                if sha(item["path"]) != item["sha256"]:
                    raise ValueError("Stage output was modified: " + item["path"])
            return Path(entry["output"])
        attempt = uuid.uuid4().hex[:12]
        output = job / "stages" / name / attempt
        output.mkdir(parents=True)
        log = job / "logs" / f"{name}_{attempt}.log"
        entry = {
            "status": "running",
            "output": str(output),
            "log": str(log),
            "started": utc(),
        }
        state["stages"][name] = entry
        state.update(current_step=name)
        write_material_state(job, state)
        try:
            if low_vram:
                release_cuda_cache()
            with (
                log.open("w", encoding="utf-8") as stream,
                contextlib.redirect_stdout(stream),
            ):
                operation(output, stream)
            entry.update(
                status="succeeded",
                ended=utc(),
                exit_code=0,
                files=[artifact(output / p) for p in ("manifest.json", *outputs)],
            )
        except Exception as exc:
            entry.update(
                status="failed",
                ended=utc(),
                error=str(exc),
                exit_code=getattr(exc, "returncode", None),
            )
            raise
        finally:
            write_material_state(job, state)
        return output

    def child(script, output, stream, arguments):
        if low_vram and script == "wildcap.py":
            arguments = [*arguments, "--low-vram"]
        cmd = [
            settings["python"],
            "-u",
            "-B",
            PACKAGE / "reflectance" / script,
            "--output",
            output,
            *arguments,
        ]
        subprocess.run(
            list(map(str, cmd)),
            cwd=ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=14400,
        )

    def delight_stage(out, log):
        print(f"[{utc()}] OpenDelight views", flush=True)
        delight_views(job, out / "views", server, device, log)
        print(f"[{utc()}] Build native UV texture", flush=True)
        texture = out / "texture"
        texture.mkdir()
        build_texture(job, texture, out / "views", server, device, log)
        write(out / "manifest.json", read(texture / "manifest.json"))

    delight_output = stage(
        "delight",
        delight_stage,
        (
            "views/manifest.json",
            "texture/manifest.json",
            "texture/texture/image/00150/uv.png",
            "texture/gbuffer.json",
            "texture/transforms.json",
        ),
    )
    views, texture = delight_output / "views", delight_output / "texture"
    delight = read(texture / "manifest.json")["texture"]
    if delight_only:
        return {"delight_texture": delight, "inputs": inputs}
    mask_config = {**server["mask_texture"], "device_index": 0}
    mask = stage(
        "mask_texture",
        lambda out, log: prepare(out, texture, settings, mask_config),
        (
            "estimated_mask.png",
            "symmetric_mask.png",
            "filled_holes_lr.png",
            "solve_mask_lr.png",
            "observed_lr.png",
        ),
    )
    from autohuman.appearance.run import select_skin

    skin = stage(
        "appearance",
        lambda out, log: select_skin(job, out, views, texture, server, device, log),
    )

    def reflectance_stage(out, log):
        crop = out / "input"
        crop.mkdir()
        print(f"[{utc()}] Prepare WildCap crop", flush=True)
        prepare_wildcap_crop(mask, crop)
        config = crop / "manifest.json"
        print(f"[{utc()}] WildCap diffuse and normal", flush=True)
        child(
            "wildcap.py",
            out,
            log,
            ["--input", config, "--appearance", skin / "manifest.json"],
        )
        print(f"[{utc()}] RCAN x4", flush=True)
        sr = out / "sr"
        sr.mkdir()
        child("super_resolution.py", sr, log, ["--input", config, "--reflectance", out])

    reflectance = stage(
        "reflectance",
        reflectance_stage,
        (
            "input/manifest.json",
            "input/observed_lr.png",
            "input/solve_mask_lr.png",
            "input/init_normal_lr.png",
            "input/generic_mask_crop.png",
            "diffuse_lr.png",
            "normal_lr_OpenGL.png",
            "effective_mask_lr.png",
            "effective_mask_crop.png",
            "sr/manifest.json",
            "sr/diffuse_crop_4k.png",
            "sr/normal_crop_4k_OpenGL.png",
        ),
    )
    config, sr = reflectance / "input/manifest.json", reflectance / "sr"
    cfg = read(config)

    def finish(out, log):
        report = complete_atlas(out, cfg, reflectance, sr)
        write(out / "manifest.json", report)

    completion = stage(
        "texture_completion",
        finish,
        (
            "diffuse.png",
            "normal_OpenGL.png",
            "completion_mask.png",
            "forced_completion_mask.png",
        ),
    )
    result = {
        "diffuse": artifact(completion / "diffuse.png"),
        "normal": artifact(completion / "normal_OpenGL.png"),
        "completion_mask": artifact(completion / "completion_mask.png"),
        "bbox_xyxy_1k": cfg["bbox_xyxy"],
        "forced_completion_mask": artifact(completion / "forced_completion_mask.png"),
        "appearance": artifact(skin / "manifest.json"),
        "delight_texture": delight,
        "mask_method": cfg["mask_method"],
        "completion": read(completion / "manifest.json"),
        "wildcap": read(reflectance / "manifest.json"),
        "inputs": inputs,
    }
    return result


def work(job, delight_only):
    with (job / ".materials.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        previous = read_material_state(job)
        state = {
            **previous,
            "status": "running",
            "pid": os.getpid(),
            "current_step": "wait_gpu",
            "started": utc(),
            "stages": previous.get("stages", {}),
        }
        write_material_state(job, state)
        try:
            gpu = read(job / "request.json")["device"]
            with (ROOT / f".tools/autohuman_gpu_{gpu}.lock").open("a") as device:
                fcntl.flock(device, fcntl.LOCK_EX)
                state["result"] = run(job, state, delight_only)
            state.update(status="ready", current_step=None, delight_only=delight_only)
        except Exception as exc:
            name = state["current_step"]
            log = state["stages"].get(name, {}).get("log")
            state.update(status="failed", error=f"{exc}. Stage log: {log}")
            traceback.print_exc()
        write_material_state(job, {**state, "ended": utc()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "status", "work"))
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--delight-only", action="store_true")
    args = parser.parse_args()
    job = args.job.resolve(strict=True)
    if job.parent != ROOT / "runs/autohuman":
        raise ValueError("Invalid material job path")
    if args.action == "work":
        work(job, args.delight_only)
        return
    state = read_material_state(job)
    needs_run = state["status"] != "ready" or (
        state.get("delight_only") and not args.delight_only
    )
    if args.action == "start" and needs_run:
        with (job / ".materials.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if state["status"] != "running":
                    state = {**state, "status": "pending", "current_step": "starting"}
            else:
                command = [
                    sys.executable,
                    "-u",
                    "-B",
                    __file__,
                    "work",
                    "--job",
                    str(job),
                ]
                if args.delight_only:
                    command.append("--delight-only")
                with (job / "logs/material_worker.log").open("a") as log:
                    subprocess.Popen(
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                state = {**state, "status": "pending", "current_step": "starting"}
    print(json.dumps(state))


if __name__ == "__main__":
    main()

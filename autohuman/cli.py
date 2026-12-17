"""Create a personalized MetaHuman from a video using a Linux GPU server and Unreal Editor."""

import argparse
import os
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "client"), str(ROOT)]
from autohuman.shared import read, write, utc, video_candidates
from autohuman.crease_contract import DETECTOR_ID, INPUTS
from autohuman.crease_fit import validate_fit
from autohuman.qwen_api import DEFAULT_BASE_URL, normalize_base_url, runtime_environment
from common import lock, sha
from transport import SSH
from workflow import (
    ue_stage,
    local_geometry_ready,
    publish,
    apply_final_materials,
    archive_geometry,
    restore_geometry,
)


def message(text):
    print(time.strftime("[%H:%M:%S] ") + text, flush=True)


def effective_settings(path, bald=False, low_vram=False, qwen_base_url=DEFAULT_BASE_URL,
                       qwen_cpu_offload=False):
    from autohuman.low_vram import request_settings

    settings = read(path)
    settings["bald_edit"] = bald
    settings.pop("low_vram", None)
    settings.pop("low_vram_profile", None)
    settings.pop("qwen_base_url", None)
    settings.pop("qwen_image_acceleration", None)
    if bald and not low_vram:
        settings["qwen_image_acceleration"] = "bf16" if qwen_cpu_offload else "int8"
    settings.update(request_settings(low_vram))
    if low_vram and normalize_base_url(qwen_base_url) != DEFAULT_BASE_URL:
        settings["qwen_base_url"] = normalize_base_url(qwen_base_url)
    return settings


def ensure_video(ssh, job, info, local_path):
    if local_path and sha(local_path) != info["sha256"]:
        raise ValueError("Input video changed; use a new experiment name")
    paths = video_candidates(job, info["path"])
    status = ssh.code(
        "import json,hashlib;from pathlib import Path\n"
        f"paths={list(map(str, paths))!r}\n"
        "def digest(p):\n"
        " h=hashlib.sha256()\n"
        " with p.open('rb') as stream:\n"
        "  for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)\n"
        " return h.hexdigest()\n"
        "print(json.dumps({n:digest(Path(n)) for n in paths if Path(n).is_file()}))"
    )
    if info["sha256"] in status.values():
        return
    if status:
        raise ValueError(
            "Server video has a different checksum; use a new experiment name"
        )
    if not local_path:
        raise FileNotFoundError(
            "Server video is missing; rerun with --video and the original file"
        )
    message("Uploading video to " + str(paths[0]))
    uploaded = ssh.upload(local_path, paths[0], immutable=True)
    if uploaded["sha256"] != info["sha256"]:
        raise ValueError("Video checksum changed during upload")


def solve_with_eye_creases(folder, cfg, ssh, remote, receipt):
    from workflow import first_geometry_ready, second_geometry_matches

    first = folder / 'eye_crease/first'
    if not first_geometry_ready(folder):
        message('First Identity solve: capturing the textured frontal scan and fitted upper eyelids...')
        ue_stage('geometry_first', folder, cfg)
    if not first_geometry_ready(folder):
        raise RuntimeError('Invalid first Identity solve; see the geometry_first logs')
    reference_hash = sha(first / 'reference.json')
    stage = remote / 'stages/identity' / sha(receipt)[:12] / 'eye_crease' / reference_hash
    for name in INPUTS:
        ssh.upload(first / name, stage / 'first' / name, immutable=True)
    message('Detecting eye creases from the textured scan and the first-solve upper eyelids...')
    artifacts = json.loads(ssh.run([ssh.python, ssh.root / 'autohuman/distributed/eye_crease.py',
                                    '--job', remote, '--reference-sha256', reference_hash], timeout=3600))
    for key, filename in [('raw','raw_prediction.json'), ('raw_overlay','raw_overlay.png'),
                          ('curves','curves.json'), ('overlay','overlay.png')]:
        ssh.download(artifacts[key], folder / 'eye_crease' / filename)
    validate_fit(first, folder/'eye_crease/raw_prediction.json', read(folder/'eye_crease/curves.json'))
    message('Second Identity solve: applying the predicted eye creases to the native frame...')
    ue_stage('geometry_second', folder, cfg)
    if not second_geometry_matches(folder):
        raise RuntimeError('Second Identity solve did not produce a matching geometry handoff')


def render_preview(folder, cfg, materials=False, compare=None):
    python = (
        Path(cfg["ue"]["engine"])
        / "Engine/Binaries/ThirdParty/Python3/Win64/python.exe"
    )
    command = [
        str(python),
        "-B",
        str(ROOT / "autohuman/identity/preview.py"),
        "--job",
        str(folder),
    ]
    if materials:
        command.append("--materials")
    if compare:
        command.extend(["--compare", str(compare)])
    host_log = compare / "host.log" if compare else folder / "preview_host.log"
    for attempt in range(2):
        with host_log.open("w", encoding="utf-8") as log:
            try:
                result = subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=cfg["ue"].get("stage_timeout", 1800),
                )
                failed = result.returncode != 0
            except subprocess.TimeoutExpired:
                managed = folder / "managed_worker.json"
                if managed.exists():
                    from windows_process import identity

                    worker = read(managed)
                    if Path(worker["project"]).resolve() == (
                        ROOT / ".local/ue_worker/MHPWorker.uproject"
                    ).resolve() and identity(worker["pid"]) == worker.get("identity"):
                        subprocess.run(
                            ["taskkill", "/PID", str(worker["pid"]), "/T", "/F"],
                            capture_output=True,
                        )
                failed = True
        if not failed:
            return
        if attempt == 0:
            for path in [
                host_log,
                compare / "ue.log" if compare else folder / "ue_preview.log",
            ]:
                if path.exists():
                    shutil.copy2(path, path.with_name(path.stem + "_attempt1.log"))
            message(
                "UE preview failed; retrying once in a fresh managed worker. Diagnostics retained."
            )
        else:
            raise RuntimeError("UE preview failed twice; see " + str(host_log))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(ROOT / "configs/local.json"))
    p.add_argument("--name", required=True)
    p.add_argument("--video", help="Local video; independent extraction, no ICT/Wrap")
    p.add_argument("--settings", default=str(ROOT / "autohuman/settings.json"))
    p.add_argument(
        "--device",
        type=int,
        default=0,
        help="Physical server CUDA device for a new experiment",
    )
    p.add_argument('--eye-crease', action='store_true',
                   help='Refine the first Identity solve with automatically detected upper eye creases')
    p.add_argument('--bald', action='store_true',
                   help='Enable Qwen hair removal for calibrated views (disabled by default)')
    p.add_argument('--qwen-cpu-offload', action='store_true',
                   help='Use BF16 with CPU offloading for local --bald instead of INT8 (recommended for 24 GB GPUs)')
    p.add_argument('--low-vram', action='store_true',
                   help='Use Qwen APIs, WildCap checkpointing and texture gradient accumulation')
    p.add_argument('--qwen-api-key', '--qwen_api_key', dest='qwen_api_key',
                   default=os.environ.get('DASHSCOPE_API_KEY'),
                   help='DashScope API key for the selected region; defaults to DASHSCOPE_API_KEY (never saved)')
    p.add_argument('--qwen-base-url', '--qwen_base_url', dest='qwen_base_url',
                   default=DEFAULT_BASE_URL,
                   help='Qwen API host with or without https://, no path (default: Beijing, %(default)s)')
    p.add_argument("--status", action="store_true")
    p.add_argument(
        "--compare-only",
        action="store_true",
        help="Render calibrated comparison for a completed job",
    )
    p.add_argument(
        "--geometry-only",
        action="store_true",
        help="Skip material inference and import",
    )
    p.add_argument(
        "--build-texture",
        action="store_true",
        help="Build OpenDelight RGB in solved UV, without material inference",
    )
    p.add_argument("--no-publish", action="store_true")
    p.add_argument(
        "--masks-only",
        action="store_true",
        help="Fit every frame and export mask diagnostics; skip reconstruction and UE",
    )
    p.add_argument('--mesh-resolution',help='TSDF mesh resolution: auto or integer >=64; overrides settings')
    p.add_argument('--mesh-target-mb',type=float,help='Auto mesh PLY target in decimal MB (default 5)')
    a = p.parse_args()
    try:
        a.qwen_base_url = normalize_base_url(a.qwen_base_url)
    except ValueError as exc:
        p.error(str(exc))
    if a.mesh_resolution is not None and a.mesh_resolution != 'auto':
        try:
            a.mesh_resolution=int(a.mesh_resolution)
            if a.mesh_resolution<64:raise ValueError()
        except ValueError:p.error('--mesh-resolution must be auto or an integer >=64')
    if a.mesh_target_mb is not None:
        import math
        if not math.isfinite(a.mesh_target_mb) or a.mesh_target_mb<=0:p.error('--mesh-target-mb must be finite and positive')
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,55}", a.name):
        p.error(
            "Use a name starting with a letter and at most 56 letters/digits/underscores"
        )
    if sum((a.geometry_only, a.build_texture, a.masks_only, a.compare_only)) > 1:
        p.error("Choose at most one partial-run mode")
    if a.eye_crease and a.masks_only:
        p.error('--eye-crease requires an Identity solve, not --masks-only')
    if a.device < 0:
        p.error("--device must be nonnegative")
    full_materials = not (a.geometry_only or a.build_texture or a.masks_only)
    needs_qwen = full_materials or (a.bald and not a.masks_only)
    if a.low_vram and needs_qwen and not (a.status or a.compare_only) and not (a.qwen_api_key or '').strip():
        p.error('--low-vram requires --qwen-api-key or DASHSCOPE_API_KEY for Qwen stages')
    cfg = read(a.config)
    ssh = SSH(cfg["remote"])
    remote = ssh.root / "runs/autohuman" / a.name
    folder = ROOT / ".local/autohuman" / a.name

    def remote_run(command, action):
        if a.low_vram and a.qwen_api_key and action == 'start':
            return ssh.run_with_env(command, runtime_environment(a.qwen_api_key, a.qwen_base_url))
        return ssh.run(command)

    def rpc(action):
        return json.loads(
            remote_run(
                [
                    ssh.python,
                    ssh.root / "autohuman/distributed/server.py",
                    action,
                    "--job",
                    remote,
                ], action
            )
        )

    def material_rpc(action):
        command = [
            ssh.python,
            ssh.root / "autohuman/distributed/materials.py",
            action,
            "--job",
            remote,
        ]
        if a.build_texture:
            command.append("--delight-only")
        return json.loads(remote_run(command, action))

    if a.status:
        state = rpc("status")
        if state["status"] == "ready" and state["result"].get("kind") != "masks":
            state["materials"] = material_rpc("status")
        print(json.dumps(state, indent=2))
        return
    folder.mkdir(parents=True, exist_ok=True)
    with lock(folder / ".client.lock"):
        if a.compare_only:
            from autohuman.compare_render.client import compare_job

            result = read(folder / "result.json")
            result["compare_render"] = compare_job(
                folder, cfg, ssh, remote, render_preview
            )
            write(folder / "result.json", result)
            ssh.upload(folder / "result.json", remote / "result.json")
            return
        settings = effective_settings(a.settings, a.bald, a.low_vram, a.qwen_base_url,
                                      qwen_cpu_offload=a.qwen_cpu_offload)
        if a.low_vram:
            message('Low VRAM: Qwen image/vision APIs, FP32 prior checkpointing, texture gradient accumulation')
        if a.mesh_resolution is not None:settings['mesh_resolution']=a.mesh_resolution
        if a.mesh_target_mb is not None:settings['mesh_target_mb']=a.mesh_target_mb
        if (folder / "local_config.json").exists() and read(
            folder / "local_config.json"
        ) != cfg:
            raise ValueError(
                "Local configuration changed; use original config or a new experiment name"
            )
        write(folder / "local_config.json", cfg)
        receipt = folder / "request.json"
        video = Path(a.video).resolve(strict=True) if a.video else None
        server_config = cfg["remote"].get("config", "configs/default.yaml")
        config_sha = ssh.code(
            f"import json,sys; sys.path.insert(0, {str(ssh.root)!r}); "
            "from autohuman.shared import server_config_path,sha; "
            f"print(json.dumps(sha(server_config_path({server_config!r}))))"
        )
        if receipt.exists():
            request = read(receipt)
            if a.eye_crease and request.get('eye_crease') != DETECTOR_ID:
                raise ValueError('Existing job did not request this eye crease detector; use a new name')
            if a.masks_only and not request.get("masks_only"):
                raise ValueError("Existing job is not a mask-only experiment")
            if request.get("masks_only") and a.build_texture:
                raise ValueError(
                    "Mask-only jobs cannot build texture; create a new full experiment"
                )
            if video and not request.get("video"):
                raise ValueError(
                    "Existing job has no input video; use a new experiment name"
                )
            if request["server_config_sha256"] != config_sha:
                raise ValueError("Server configuration changed; use a new job name")
            # Older jobs used the server YAML alone. Preserve their request and cached stages.
            if not a.qwen_cpu_offload and "qwen_image_acceleration" not in request["settings"]:
                settings.pop("qwen_image_acceleration", None)
            if request["settings"] != settings:
                raise ValueError("Settings changed; use a new experiment name")
        else:
            if not video:
                p.error("A new job requires --video")
            request = {
                "server_config": server_config,
                "server_config_sha256": config_sha,
                "settings": settings,
                "device": a.device,
                "gs_port": 6041 + a.device,
            }
            if a.eye_crease:
                request['eye_crease'] = DETECTOR_ID
            if a.masks_only:
                request["masks_only"] = True
            if cfg.get("native_materials"):
                request["native_materials"] = cfg["native_materials"]
            if video:
                request["video"] = {
                    "path": str(remote / "inputs" / ("video" + video.suffix.lower())),
                    "sha256": sha(video),
                }
        if request.get("video"):
            ensure_video(ssh, remote, request["video"], video)
        if not receipt.exists():
            write(receipt, request)
        ssh.upload(receipt, remote / "request.json", immutable=True)
        state = rpc("start")
        last = None
        while state["status"] not in ("ready", "failed"):
            current = state.get("current_step", state["status"])
            if current != last:
                message("Server: " + str(current))
                last = current
            time.sleep(20)
            state = rpc("status")
        if state["status"] == "failed":
            raise RuntimeError(
                "Server preparation failed: "
                + str(state.get("error"))
                + "; logs: "
                + str(remote / "logs")
            )
        if request.get("masks_only"):
            result = state["result"]
            for key in ["manifest", "contact_sheet", "flame_contact_sheet"]:
                if key in result:
                    ssh.download(
                        result[key],
                        folder
                        / (
                            "masks_" + Path(result[key]["path"]).name
                            if key == "manifest"
                            else key + ".jpg"
                        ),
                    )
            for row in result["examples"]:
                for key, info in row.items():
                    if key != "name":
                        ssh.download(
                            info,
                            folder / "mask_examples" / key / Path(info["path"]).name,
                        )
            result["verification"] = json.loads(
                ssh.run(
                    [
                        ssh.python,
                        ssh.root / "autohuman/distributed/verify.py",
                        "--job",
                        remote,
                        "--masks-only",
                    ],
                    timeout=180,
                )
            )
            write(folder / "result.json", result)
            message("MASKS READY: " + str(folder / "contact_sheet.jpg"))
            return
        manifest = state["result"]
        write(folder / "scan_manifest.json", manifest)
        for key, name in [("mesh", "scan.obj"), ("texture", "scan.png")]:
            ssh.download(manifest[key], folder / name)
        (folder / "scan.mtl").write_text(
            "newmtl volume_frontal\nKd 1 1 1\nmap_Kd scan.png\n", encoding="ascii"
        )
        ue_cfg = {
            "asset_directory": cfg["ue"]
            .get("asset_root", "/Game/Personalized")
            .rstrip("/")
            + "/"
            + a.name,
            "identity_name": "Identity_" + a.name,
            "character_name": a.name,
            "output_directory": str(folder),
            "inputs": {
                "mesh": str(folder / "scan.obj"),
                "scan_albedo": str(folder / "scan.png"),
            },
            "scan_camera": {"axis": "x", "sign": -1, "fov": 20},
            "appearance_enabled": True,
            "iris_seed": 0,
        }
        refine_eyes = bool(request.get('eye_crease'))
        if refine_eyes:
            if request['eye_crease'] != DETECTOR_ID:
                raise ValueError('Unsupported eye crease detector for this saved request')
            ue_cfg['eye_crease_detector'] = DETECTOR_ID
        write(folder / "ue_config.json", ue_cfg)
        preview = folder / "preview.json"
        applied = folder / "materials.json"
        if applied.is_file() and not full_materials:
            raise ValueError(
                "This job already has native materials. Use a different name for a geometry-only test."
            )
        final = folder / "final_assets.json"
        old_preview = read(preview) if preview.is_file() else {}
        content = ROOT / ".local/ue_worker/Content"
        final_ready = (
            full_materials
            and applied.is_file()
            and final.is_file()
            and (folder / "geometry.json").is_file()
            and old_preview.get("materials_sha256") == sha(applied)
            and old_preview.get("geometry_sha256") == sha(folder / "geometry.json")
            and read(folder / "geometry.json")["source_mesh_sha256"]
            == manifest["mesh"]["sha256"]
            and all(
                (content / name).is_file() and sha(content / name) == digest
                for name, digest in read(final)["files"].items()
            )
        )
        if refine_eyes:
            from workflow import second_geometry_matches
            if applied.exists() and not (folder/'geometry_recovery.json').is_file() and not second_geometry_matches(folder):
                raise ValueError('Existing material/recovery data lacks a verified second solve; refusing to mix geometry')
            final_ready = final_ready and second_geometry_matches(folder)
        if not final_ready and (not local_geometry_ready(folder) or (refine_eyes and not second_geometry_matches(folder))):
            recovery = folder / "geometry_recovery.json"
            if recovery.is_file():
                with lock(
                    ROOT / ".local/ue.lock",
                    timeout=cfg["ue"].get("stage_timeout", 1800),
                ):
                    restore_geometry(folder, {"client_geometry": read(recovery)}, ssh)
            elif refine_eyes:
                solve_with_eye_creases(folder, cfg, ssh, remote, receipt)
            else:
                message("Solving the direct no-hair 2DGS scan in MetaHuman Identity...")
                ue_stage("geometry", folder, cfg)
        if refine_eyes and not second_geometry_matches(folder):
            raise ValueError('Refusing to align or publish anything but the verified second solve')
        handoff = {}
        remote_handoff = remote / "stages/identity" / sha(receipt)[:12] / "handoff"
        handoff_files = [
            "metahuman_face.obj",
            "identity_alignment.json",
            "geometry.json",
            "identity_solve.json",
        ]
        if refine_eyes:
            handoff_files.append('eye_crease_applied.json')
        for name in handoff_files:
            handoff[name] = ssh.upload(folder / name, remote_handoff / name)
        if (
            full_materials
            and not final_ready
            and not (folder / "geometry_recovery.json").exists()
        ):
            with lock(
                ROOT / ".local/ue.lock", timeout=cfg["ue"].get("stage_timeout", 1800)
            ):
                bundle = archive_geometry(folder)
            for path in (folder / "geometry_assets.json", bundle):
                handoff[path.name] = ssh.upload(path, remote_handoff / path.name)
            write(folder / "geometry_recovery.json", handoff)
        message("Exporting solved meshes into the original 2DGS coordinate frame...")
        report = json.loads(
            ssh.run(
                [ssh.python, ssh.root / "autohuman/identity/align.py", "--job", remote],
                timeout=180,
            )
        )
        logs = folder / "logs/geometry"
        logs.mkdir(parents=True, exist_ok=True)
        for key in ["mesh", "identity_conformed"]:
            ssh.download(report[key], logs / Path(report[key]["path"]).name)
        write(logs / "solved_alignment.json", report)
        material_report = None
        if full_materials or a.build_texture:
            state = material_rpc("start")
            last = None
            while state["status"] not in ("ready", "failed"):
                current = state.get("current_step", state["status"])
                if current != last:
                    message("Materials: " + str(current))
                    last = current
                time.sleep(15)
                state = material_rpc("status")
            if state["status"] == "failed":
                raise RuntimeError(
                    f"Native material stage failed: {state.get('error')}"
                )
            material_report = state["result"]
            if material_report["inputs"]["files"]["mesh"] != report["mesh"]["sha256"]:
                raise RuntimeError("Material maps belong to a different solved mesh")
            ssh.download(
                material_report["delight_texture"], folder / "metahuman_delight.png"
            )
            write(folder / "material_stages.json", state["stages"])
            for name, entry in state["stages"].items():
                if entry.get("status") == "succeeded":
                    attempt = Path(entry["output"]).name
                    ssh.download(
                        entry["files"][0],
                        folder / "stages" / name / attempt / "manifest.json",
                    )
        if full_materials:
            for key, name in [
                ("diffuse", "diffuse.png"),
                ("normal", "normal_OpenGL.png"),
                ("completion_mask", "completion_mask.png"),
                ("appearance", "appearance.json"),
            ]:
                ssh.download(material_report[key], folder / name)
            final_ready = final_ready and read(applied) == material_report
            write(applied, material_report)
            if not final_ready:
                message(
                    "Applying native diffuse and body skin, then importing the tangent normal..."
                )
                apply_final_materials(folder, cfg, ssh, remote / "stages")
        expected_views = [
            "metahuman_final.png",
            "metahuman_left45.png",
            "metahuman_right45.png",
        ]
        if full_materials and not final_ready:
            message("Rendering the character with its completed materials...")
            render_preview(folder, cfg, materials=True)
        elif (
            not preview.exists()
            or old_preview.get("geometry_sha256") != sha(folder / "geometry.json")
            or not all((folder / name).is_file() for name in expected_views)
        ):
            message("Rendering the solved character with native MetaHuman materials...")
            render_preview(folder, cfg)
        result = {
            "geometry": read(folder / "geometry.json"),
            "alignment": report,
            "preview": read(preview),
            "server_job": str(remote),
            "source": request,
            "completed": utc(),
            "materials": material_report,
        }
        if refine_eyes:
            result['eye_crease'] = read(folder / 'geometry.json')['eye_crease']
        result["verification"] = json.loads(
            ssh.run(
                [
                    ssh.python,
                    ssh.root / "autohuman/distributed/verify.py",
                    "--job",
                    remote,
                ],
                timeout=180,
            )
        )
        if not a.no_publish:
            message(
                "Publishing the character and independently verifying saved assets..."
            )
            with lock(
                ROOT / ".local/ue.lock", timeout=cfg["ue"].get("stage_timeout", 1800)
            ):
                result["publication"] = publish(folder, cfg)
                result["publication"]["material_maps"] = (
                    ["diffuse", "normal"] if full_materials else []
                )
                if full_materials:
                    character = result["geometry"]["character"]
                    saved = read(folder / "reload.json")["characters"][character][
                        "contract"
                    ]
                    if (
                        saved["normal"]["sha256"] != material_report["normal"]["sha256"]
                        or saved["diffuse_sha256"]
                        != material_report["diffuse"]["sha256"]
                    ):
                        raise RuntimeError(
                            "Published character material contract differs from server output"
                        )
        write(folder / "verification.json", result["verification"])
        write(folder / "result.json", result)
        if full_materials:
            from autohuman.compare_render.client import compare_job

            message("Rendering calibrated comparison views...")
            result["compare_render"] = compare_job(
                folder, cfg, ssh, remote, render_preview
            )
            write(folder / "result.json", result)
        ssh.upload(folder / "result.json", remote / "result.json")
        message("DONE: " + str(folder / "result.json"))


if __name__ == "__main__":
    main()

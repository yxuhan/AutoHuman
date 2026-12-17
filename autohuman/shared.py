import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact(path):
    p = Path(path).resolve(strict=True)
    return {"path": str(p), "sha256": sha(p), "bytes": p.stat().st_size}


def write(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, p)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def reconstruction_stage(job):
    return job / "stages/reconstruct" / sha(job / "request.json")[:12]


def reconstruction_workspace(job, name="reconstruction"):
    return reconstruction_stage(job) / name


def stage_path(job, stage, name):
    return job / "stages" / stage / sha(job / "request.json")[:12] / name


def identity_handoff(job):
    return stage_path(job, "identity", "handoff")


def alignment_directory(job):
    return stage_path(job, "identity", "geometry")


def scan_directory(job):
    return stage_path(job, "reconstruct", "identity_input")


def source_record(job):
    return stage_path(job, "reconstruct", "source.json")


def video_candidates(job, recorded_path):
    recorded = type(job)(recorded_path)
    if recorded.parent != job / "inputs" or recorded.stem != "video":
        raise ValueError("Recorded video is outside the job input directory")
    return (recorded,)


def server_config_path(path):
    """Use a machine-specific full config when the bundled default is selected."""
    path = (ROOT / path).resolve()
    local = ROOT / 'configs/server.local.yaml'
    if path == (ROOT / 'configs/default.yaml').resolve() and local.is_file():
        return local
    return path


def server_settings(request):
    import yaml

    path = server_config_path(request["server_config"])
    if sha(path) != request["server_config_sha256"]:
        raise ValueError("Server configuration changed; use a new job name")
    from autohuman.conda_env import resolve_config
    settings = request.get("settings", {})
    cfg = resolve_config(yaml.safe_load(path.read_text(encoding="utf-8")), ROOT,
                         low_vram=settings.get("low_vram", False))
    if "qwen_image_acceleration" in settings:
        cfg["qwen_image"]["acceleration"] = settings["qwen_image_acceleration"]
    return cfg


def qwen_environment(server, low_vram=False):
    from autohuman.low_vram import environment

    cfg = server["qwen_image"]
    mode = cfg.get("acceleration", "int8")
    if mode not in ("bf16", "int8"):
        raise ValueError("qwen_image.acceleration must be bf16 or int8")
    if low_vram:
        mode = "bf16"
    return {
        **environment(low_vram),
        "QWEN_IMAGE_MODEL": str(ROOT / cfg["model"]),
        "QWEN_IMAGE_PYTHON": cfg["python"],
        "QWEN_IMAGE_ACCELERATION": mode,
    }


def read_material_state(job):
    state = read(job / "status.json")
    return state.get("materials", {"status": "pending"})


def write_material_state(job, material):
    status = job / "status.json"
    state = read(status)
    state["materials"] = material
    write(status, state)


def apply(points, matrix):
    import numpy as np

    return np.asarray(points) @ np.asarray(matrix)[:3, :3].T + np.asarray(matrix)[:3, 3]


def canonical_transform(source_appearance, canonical_appearance):
    import numpy as np

    a = np.asarray(source_appearance["world_to_texture"], float)
    b = np.asarray(canonical_appearance["world_to_texture"], float)
    transform = np.linalg.solve(b, a)
    if not np.isfinite(transform).all() or not np.allclose(transform[3], [0, 0, 0, 1]):
        raise ValueError("Invalid canonical frame")
    return transform


def write_obj(path, vertices, uv, faces):
    with Path(path).open("w", encoding="ascii", newline="\n") as f:
        f.write("mtllib scan.mtl\nusemtl volume_frontal\n")
        for p in vertices:
            f.write("v " + " ".join(format(float(x), ".8g") for x in p) + "\n")
        for p in uv:
            f.write("vt " + " ".join(format(float(x), ".8g") for x in p) + "\n")
        for t in faces:
            f.write("f " + " ".join(f"{i + 1}/{i + 1}" for i in t) + "\n")

"""Optimize OpenDelight RGB in the solved MetaHuman's native UV0 atlas."""

import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image

from autohuman.shared import alignment_directory
from autohuman.shared import ROOT, artifact, read, reconstruction_workspace, sha, write
from autohuman.low_vram import texture_command


def build_texture(job, output, views, server, device, log):
    mesh = read(alignment_directory(job) / "solved_alignment.json")["mesh"]
    if sha(mesh["path"]) != mesh["sha256"]:
        raise ValueError("Aligned mesh changed")
    for folder in ("image", "mask"):
        (output / folder).mkdir()
    shutil.copy2(mesh["path"], output / "metahuman.obj")
    manifest = read(views / "manifest.json")
    frames = []
    for row in manifest["views"]:
        name = row["name"]
        if sha(row["delighted"]["path"]) != row["delighted"]["sha256"]:
            raise ValueError("OpenDelight view changed: " + name)
        with Image.open(row["delighted"]["path"]) as image:
            alpha = np.minimum(
                np.asarray(image.getchannel("A")),
                np.asarray(Image.open(reconstruction_workspace(job) / "mask" / name).convert("L")),
            )
            if not (alpha >= 128).any():
                continue
            image.putalpha(Image.fromarray(alpha))
            image.save(output / "image" / name)
            Image.fromarray(alpha).save(output / "mask" / name)
        frames.append({**row["frame"], "file_path": str(output / "image" / name)})
    if len(frames) < 3:
        raise ValueError("Insufficient OpenDelight views after combining masks")
    write(output / "transforms.json", {**manifest["camera"], "frames": frames})
    python = server["paths"]["stfr_python"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), TORCH_HOME=server["paths"]["stfr_torch_home"])
    env["PATH"] = str(Path(python).parent) + os.pathsep + env.get("PATH", "")
    commands = [
        [python, ROOT / "autohuman/delight/gbuffer.py", "--data-root", output],
        [
            python,
            ROOT / "external/STFR/texture/build_texture.py",
            "--data_root",
            output,
            "--mesh_name",
            "metahuman.obj",
            "--variant",
            "",
            "--device",
            str(device),
        ],
    ]
    low_vram = read(job / "request.json")["settings"].get("low_vram", False)
    if low_vram:
        commands[-1] = texture_command(commands[-1], "uv")
    for command in commands:
        subprocess.run(
            list(map(str, command)), env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=3600
        )
    texture = artifact(output / "texture/image/00150/uv.png")
    write(
        output / "manifest.json",
        {
            "texture": texture,
            "mesh": mesh,
            "view_count": len(frames),
            "input_views": artifact(views / "manifest.json"),
            "content": "OpenDelight RGB on the solved MetaHuman UV0",
            "low_vram": low_vram,
        },
    )

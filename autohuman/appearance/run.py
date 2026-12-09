"""Qwen selection from the calibrated original frames of the texture views."""

import itertools
import os
from pathlib import Path
import subprocess

import numpy as np
import yaml

from autohuman.shared import scan_directory
from autohuman.shared import ROOT, read, sha, write


def select_skin(job, output, views, texture, server, device, log):
    transform = np.asarray(read(scan_directory(job) / "manifest.json")["raw_to_canonical_matrix"])
    used = {Path(frame["file_path"]).name for frame in read(texture / "transforms.json")["frames"]}
    rows = [row for row in read(views / "manifest.json")["views"] if row["name"] in used]
    if len(rows) < 3:
        raise ValueError("At least three calibrated texture views are required for appearance selection")
    cameras = np.array([(transform @ np.array(row["frame"]["transform_matrix"]))[:3, 3] for row in rows])
    yaw = np.degrees(np.arctan2(cameras[:, 0], cameras[:, 2]))
    pitch = np.degrees(np.arctan2(cameras[:, 1], np.hypot(cameras[:, 0], cameras[:, 2])))

    def cost(group):
        delta = (yaw[list(group)] - [0, 45, -45] + 180) % 360 - 180
        return float(np.sum(delta**2 + 0.05 * pitch[list(group)] ** 2))

    indices = min(itertools.permutations(range(len(rows)), 3), key=cost)
    photos = [rows[i]["captured"] for i in indices]
    for image in photos:
        if sha(image["path"]) != image["sha256"]:
            raise ValueError("Qwen reference frame changed: " + image["path"])
    cfg = {**server, "appearance": {**server["appearance"], "enabled": True, "device": str(device)}}
    cfg["appearance"]["model"] = str(ROOT / cfg["appearance"]["model"])
    low_vram = read(job / "request.json")["settings"].get("low_vram", False)
    cfg["appearance"]["low_vram"] = low_vram
    effective = output / "effective.yaml"
    effective.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    python = cfg["paths"]["vlm_python"]
    command = [
        python,
        "-u",
        "-B",
        ROOT / "autohuman/support/appearance.py",
        "--config",
        effective,
        "--output",
        output / "qwen",
        "--images",
        *(image["path"] for image in photos),
    ]
    env = dict(os.environ, PATH=str(Path(python).parent) + os.pathsep + os.environ.get("PATH", ""))
    if low_vram:
        command.append("--low-vram")
    subprocess.run(
        list(map(str, command)), env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800
    )
    selection = read(output / "qwen/manifest.json")
    selection["selected_views"] = [
        {"name": rows[i]["name"], "yaw": float(yaw[i]), "pitch": float(pitch[i])} for i in indices
    ]
    write(output / "manifest.json", selection)

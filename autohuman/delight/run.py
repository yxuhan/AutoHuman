"""OpenDelight on the calibrated refinement views of a direct reconstruction."""

import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from autohuman.reconstruct.bald_views import edit_views

from autohuman.shared import source_record
from autohuman.shared import ROOT, artifact, read, reconstruction_workspace, write


def delight_views(job, output, server, device, log):
    source = Path(read(source_record(job))["stfr"])
    meta = read(source / "refinement/sample/select_sharp.json")
    captured = output / "captured"
    captured.mkdir(parents=True)
    edited = output / "edited"
    edited.mkdir()
    work = reconstruction_workspace(job)
    request = read(job / "request.json")
    use_bald = request["settings"].get("bald_edit", False)
    bald = work / "bald_views/edited"
    if use_bald and not (bald / "complete").is_file():
        bald = edit_views(source, work)
    frames = []
    for frame in meta["frames"]:
        name = Path(frame["file_path"]).name
        alpha = np.asarray(Image.open(reconstruction_workspace(job) / "mask" / name).convert("L"))
        if not (alpha >= 128).any():
            continue
        rgb = np.asarray(Image.open(source / "raw_frames" / name).convert("RGB"))
        Image.fromarray(np.dstack((rgb, alpha))).save(captured / name)
        input_path = bald / (Path(name).stem + "_bald.png") if use_bald else source / "raw_frames" / name
        with Image.open(input_path) as image:
            if image.size != (int(meta["w"]), int(meta["h"])):
                raise ValueError("Edited view does not match calibrated image dimensions: " + name)
            image.convert("RGB").save(edited / name)
        frames.append(frame)
    if len(frames) < 3:
        raise ValueError("Insufficient calibrated views")
    paths, settings = server["paths"], server["delight"]
    python = paths["opendelight_python"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), TORCH_HOME=paths["opendelight_torch_home"])
    env["PATH"] = str(Path(python).parent) + os.pathsep + env.get("PATH", "")
    command = [
        python,
        "-u",
        ROOT / "autohuman/delight/opendelight_infer.py",
        "--data_root",
        edited,
        "--save_root",
        output / "results",
        "--device",
        str(device),
    ]
    for key in ("img_size", "data_idx", "skin_mask", "use_enhancer"):
        command.extend(["--" + key, settings[key]])
    subprocess.run(
        list(map(str, command)),
        cwd=ROOT / "external/OpenDelight",
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        check=True,
        timeout=3600,
    )
    images = output / "results/opendelight/delight"
    rows = []
    for frame in frames:
        name = Path(frame["file_path"]).name
        path = images / name
        with Image.open(path) as image:
            if image.mode != "RGBA" or image.size != (int(meta["w"]), int(meta["h"])):
                raise ValueError("Unexpected OpenDelight view: " + str(path))
            if image.getchannel("A").getextrema()[1] < 128:
                continue
        rows.append(
            {"name": name, "frame": frame, "captured": artifact(captured / name), "delighted": artifact(path)}
        )
    if len(rows) < 3:
        raise ValueError("Insufficient usable OpenDelight outputs")
    write(
        output / "manifest.json",
        {"views": rows, "camera": {key: value for key, value in meta.items() if key != "frames"}},
    )

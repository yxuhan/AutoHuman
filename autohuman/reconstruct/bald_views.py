"""Prepare edited texture inputs using the original reconstruction masks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageChops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--command", nargs=argparse.REMAINDER, required=True)
    args = parser.parse_args()
    work = args.workspace
    edited = edit_views(work, work)
    names = view_names(work)
    command = args.command
    image_index = command.index("--img_root") + 1
    mask_index = command.index("--mask_root") + 1
    visibility = Path(command[mask_index])
    rgb_dir = edited.parent / "rgb"
    mask_dir = edited.parent / "mask"
    rgb_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)
    for name in names:
        with (Image.open(edited / (Path(name).stem + "_bald.png")) as image,
              Image.open(work / "mask" / name) as mask,
              Image.open(visibility / name) as visible):
            image.convert("RGB").save(rgb_dir / name)
            ImageChops.multiply(mask.convert("L"), visible.convert("L")).save(mask_dir / name)
    command[image_index] = str(rgb_dir)
    command[mask_index] = str(mask_dir)
    subprocess.run(command, check=True)


def view_names(work):
    sample = work / "refinement/sample"
    frames = json.loads((sample / "select_sharp.json").read_text())["frames"]
    return [Path(frame["file_path"]).name for frame in frames]


def edit_views(source, work):
    names = view_names(source)
    root = work / "bald_views"
    root.mkdir(exist_ok=True)
    edited = root / "edited"
    if not (edited / "complete").is_file():
        import tempfile

        with tempfile.TemporaryDirectory(dir=root) as temp:
            attempt = Path(temp) / "edit"
            subprocess.run([
                os.environ.get("QWEN_IMAGE_PYTHON", sys.executable),
                Path(__file__).with_name("qwen_edit.py"),
                "--out_dir", attempt, "--inputs", *(source / "raw_frames" / name for name in names),
            ], check=True)
            (attempt / "complete").touch()
            attempt.rename(edited)
    return edited


if __name__ == "__main__":
    main()

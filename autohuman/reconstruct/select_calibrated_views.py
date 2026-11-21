"""Select sharp views from the images registered by COLMAP."""
import argparse
import json
from math import ceil
from pathlib import Path
from shutil import copy2


def select_frames(frames, sharpness, num_views):
    if not frames or num_views < 1:
        raise ValueError("View selection requires calibrated frames and a positive view count")

    by_name = {Path(frame["file_path"]).name: frame for frame in frames}
    if len(by_name) != len(frames):
        raise ValueError("Calibrated frames have duplicate image names")
    missing = sorted(by_name.keys() - sharpness.keys())
    if missing:
        raise ValueError(f"Missing sharpness scores for calibrated images: {', '.join(missing)}")

    names = sorted(by_name)
    interval = ceil(len(names) / num_views)
    winners = [
        max(names[start:start + interval], key=sharpness.__getitem__)
        for start in range(0, len(names), interval)
    ]
    return [(name, by_name[name]) for name in winners]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--img_root", type=Path, required=True)
    parser.add_argument("--cam_path", type=Path, required=True)
    parser.add_argument("--save_root", type=Path, required=True)
    parser.add_argument("--num_view", type=int, default=16)
    args = parser.parse_args()

    import torch

    metadata = json.loads(args.cam_path.read_text(encoding="utf-8"))
    sharpness = torch.load(args.save_root / "sharpness.pkl", map_location="cpu", weights_only=True)
    frames = metadata["frames"]
    selected = select_frames(frames, sharpness, args.num_view)
    images = args.save_root / "image"
    images.mkdir(parents=True, exist_ok=True)
    for name, _ in selected:
        copy2(args.img_root / name, images / name)
    metadata["frames"] = [frame for _, frame in selected]
    (args.save_root / "select_sharp.json").write_text(json.dumps(metadata, indent=4), encoding="utf-8")
    print(f"Selected {len(selected)} views from {len(frames)} calibrated frames.")


if __name__ == "__main__":
    main()

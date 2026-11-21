"""Run the trained six-channel RCAN x4 on overlapping native UV tiles."""

import argparse
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from autohuman.reflectance.rcan import MaterialRCAN
from autohuman.shared import artifact, read, write


def load_rgb(path):
    with Image.open(path) as image:
        return to_tensor(image.convert("RGB")).cuda()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--reflectance", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cfg = read(args.input)
    folder = args.reflectance
    model = MaterialRCAN()
    weights = torch.load(cfg["rcan_weights"], map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model = model.eval().cuda()

    x0, y0, x1, y1 = cfg["bbox_xyxy"]
    image = torch.cat((load_rgb(folder / "diffuse_lr.png"), load_rgb(folder / "normal_lr_OpenGL.png"))) * 255
    width, height = x1 - x0, y1 - y0
    if image.shape[-2:] == (1024, 1024):
        image = image[:, y0:y1, x0:x1]
    if image.shape[-2:] != (height, width):
        raise ValueError("Reflectance maps do not match the UV crop")
    output = image.new_empty((6, 4 * (y1 - y0), 4 * (x1 - x0)))
    with torch.inference_mode():
        for y in range(0, height, 64):
            for x in range(0, width, 64):
                ymin, xmin = max(0, y - 32), max(0, x - 32)
                tile = image[:, ymin : y + 96, xmin : x + 96]
                sr = model(tile[None])[0] / 255
                sy, sx = 4 * (y - ymin), 4 * (x - xmin)
                oy, ox = 4 * y, 4 * x
                output[:, oy : oy + 256, ox : ox + 256] = sr[:, sy : sy + 256, sx : sx + 256]
    diffuse = args.output / "diffuse_crop_4k.png"
    normal = args.output / "normal_crop_4k_OpenGL.png"
    save_image(output[:3], diffuse)
    save_image((F.normalize(output[3:6] * 2 - 1, dim=0) + 1) / 2, normal)
    write(
        args.output / "manifest.json",
        {
            "diffuse": artifact(diffuse),
            "normal": artifact(normal),
            "bbox_xyxy_1k": cfg["bbox_xyxy"],
            "scale": 4,
        },
    )


if __name__ == "__main__":
    main()

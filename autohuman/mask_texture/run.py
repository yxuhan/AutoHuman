"""Fit native UV alpha against calibrated per-view visibility."""

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from autohuman.reconstruct.flame_region import fill_image_holes
from autohuman.reflectance.domain import ATLAS, bounding_box, face_domain
from autohuman.shared import read, write


def optimize_alpha(texture, cfg):
    # The material worker exposes only the requested physical GPU.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    kernel_size = int(cfg["erosion_size"])
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("erosion_size must be a positive odd integer")
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    uvs, visibility, alphas = [], [], []
    for row in read(texture / "gbuffer.json")["frames"]:
        name = row["name"]
        with Image.open(texture / "mask" / name) as image:
            alpha = cv2.erode(np.asarray(image.convert("L")), kernel).astype(np.float32) / 255
        with Image.open(texture / "uv_visibility" / name) as image:
            vis = np.asarray(image.convert("L"), dtype=np.float32) / 255
        uv = torch.load(
            texture / "uv" / (name.rsplit(".", 1)[0] + ".pkl"), map_location="cpu", weights_only=True
        )
        if uv.shape != (1, 2, *alpha.shape) or vis.shape != alpha.shape or not torch.isfinite(uv).all():
            raise ValueError("Invalid UV, visibility or alpha: " + name)
        uvs.append(uv[0].permute(1, 2, 0).contiguous())
        visibility.append(torch.from_numpy(vis[None]))
        alphas.append(torch.from_numpy(alpha[None]))
    uvs, visibility, alphas = (torch.stack(values).to(device) for values in (uvs, visibility, alphas))
    torch.manual_seed(int(cfg["seed"]))
    size = int(cfg["optimization_resolution"])
    estimated = torch.zeros((1, 1, size, size), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([estimated], lr=float(cfg["learning_rate"]))
    for _ in range(int(cfg["iterations"])):
        for batch in torch.randperm(len(uvs)).split(int(cfg["batch_size"])):
            pred = F.grid_sample(
                estimated.expand(len(batch), -1, -1, -1),
                uvs[batch],
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            vis = visibility[batch]
            loss = F.l1_loss(pred * vis, alphas[batch] * vis)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    confidence = F.interpolate(estimated.detach(), size=(ATLAS, ATLAS), mode="bilinear", align_corners=False)[
        0, 0
    ]
    binary = (confidence > float(cfg["threshold"])).cpu().numpy().astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
    accepted = stats[:, cv2.CC_STAT_AREA] > int(cfg["min_component_area"])
    accepted[0] = False
    return accepted[labels]


def prepare(output, texture, settings, cfg):
    estimated = optimize_alpha(texture, cfg)
    symmetric = estimated & estimated[:, ::-1]
    filled = fill_image_holes(symmetric)
    domain = face_domain(settings["mask"], ATLAS)
    final = filled & domain
    if not final.any():
        raise ValueError("Final WildCap alpha is empty")
    with Image.open(read(texture / "manifest.json")["texture"]["path"]) as image:
        rgb = image.convert("RGB")
    if rgb.size != (ATLAS, ATLAS):
        raise ValueError("OpenDelight UV texture must match the 1K prior")
    for name, values in (
        ("estimated_mask.png", estimated),
        ("symmetric_mask.png", symmetric),
        ("filled_holes_lr.png", filled & ~symmetric),
        ("solve_mask_lr.png", final),
    ):
        Image.fromarray(values.astype(np.uint8) * 255).save(output / name)
    rgb.save(output / "observed_lr.png")
    write(
        output / "manifest.json",
        {
            **settings,
            "bbox_xyxy": list(bounding_box(domain)),
            "mask_method": "fill_enclosed_holes_after_horizontal_flip_intersection_times_generic_mask",
            "filled_texels": int((final & ~symmetric).sum()),
            "optimization": cfg,
            "valid_texels": int(final.sum()),
        },
    )

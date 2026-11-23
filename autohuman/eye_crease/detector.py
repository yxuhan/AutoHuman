"""Offline FFHQ12 eye-crease gap detector.

The model consumes a clean RGB image and an upper-lid polyline in original-image
pixels. It returns twelve fixed outer-to-inner crease points. It does not infer
whether a crease exists beyond those queries.
"""

from __future__ import annotations
import hashlib
import math
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image, ImageDraw

WIDTH, HEIGHT = 280, 140
N_RAYS, N_BINS = 12, 64
GAP_MIN, GAP_MAX = 0.001, 0.5
EYE_W = WIDTH / 1.60
ARCH = "v2-dinos14-feature-ray64-v1"
DETECTOR_ID = "ffhq12-gap-v2-finetune-7600-v1"
CHECKPOINT_SHA256 = "eebbee246200e76c56b7f11b1dcf92d99f3525badd76e9faab4eeb430952eba3"
BACKBONE_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


class _Patch(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 384, 14, 14)
        self.patch_size = 14

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_heads = 6
        self.qkv = nn.Linear(384, 1152)
        self.proj = nn.Linear(384, 384)

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, 6, c // 6).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        return self.proj(y)


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(384, 1536)
        self.fc2 = nn.Linear(1536, 384)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(384, eps=1e-6)
        self.attn = _Attn()
        self.ls1 = nn.Module()
        self.ls1.gamma = nn.Parameter(torch.ones(384))
        self.norm2 = nn.LayerNorm(384, eps=1e-6)
        self.mlp = _MLP()
        self.ls2 = nn.Module()
        self.ls2.gamma = nn.Parameter(torch.ones(384))

    def forward(self, x):
        x = x + self.ls1.gamma * self.attn(self.norm1(x))
        return x + self.ls2.gamma * self.mlp(self.norm2(x))


class DINOv2Small(nn.Module):
    """The inference subset of DINOv2 ViT-S/14, with compatible state keys."""

    def __init__(self):
        super().__init__()
        self.patch_embed = _Patch()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 384))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1370, 384))
        self.mask_token = nn.Parameter(torch.zeros(1, 384))
        self.blocks = nn.ModuleList([_Block() for _ in range(12)])
        self.norm = nn.LayerNorm(384, eps=1e-6)

    def _pos(self, x, w, h):
        p = self.pos_embed.float()
        cls, p = p[:, :1], p[:, 1:]
        m = int(math.sqrt(p.shape[1]))
        w0, h0 = w // 14, h // 14
        # DINOv2's historical +0.1 scale-factor interpolation is intentional.
        p = F.interpolate(
            p.reshape(1, m, m, 384).permute(0, 3, 1, 2),
            scale_factor=((h0 + 0.1) / m, (w0 + 0.1) / m),
            mode="bicubic",
            antialias=False,
        )
        if p.shape[-2:] != (h0, w0):
            p = F.interpolate(p, size=(h0, w0), mode="bicubic", antialias=False)
        return torch.cat((cls, p.permute(0, 2, 3, 1).reshape(1, -1, 384)), 1).to(x.dtype)

    def forward_features(self, x):
        _, _, h, w = x.shape
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), 1)
        x = x + self._pos(x, w, h)
        out = []
        for i, b in enumerate(self.blocks):
            x = b(x)
            if i in (5, 11):
                out.append(
                    self.norm(x)[:, 1:].transpose(1, 2).reshape(x.shape[0], 384, h // 14, w // 14)
                )
        return out


def _conv(a, b, k=3):
    return nn.Sequential(
        nn.Conv2d(a, b, k, padding=k // 2, bias=False), nn.GroupNorm(8, b), nn.GELU()
    )


class GapNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = DINOv2Small()
        self.fuse = _conv(768, 96, 1)
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            _conv(96, 64),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            _conv(64, 32),
        )
        self.score = nn.Sequential(nn.Conv2d(65, 32, 1), nn.GELU(), nn.Conv2d(32, 1, 1))
        self.register_buffer("bins", torch.linspace(GAP_MIN, GAP_MAX, N_BINS))

    def forward(self, image, anchors, ray):
        a, z = self.backbone.forward_features(image)
        feat = self.decoder(self.fuse(torch.cat((a, z), 1)))
        xy = anchors.float()[:, :, None, :]
        cand = xy + self.bins[None, None, :, None] * ray.float()[:, None, None, :]
        grid = lambda q: 2 * (q + 0.5) / q.new_tensor([WIDTH, HEIGHT]) - 1
        ok = (
            torch.isfinite(cand).all(-1)
            & (cand[..., 0] >= 0)
            & (cand[..., 0] <= WIDTH - 1)
            & (cand[..., 1] >= 0)
            & (cand[..., 1] <= HEIGHT - 1)
            & (ray.square().sum(-1) > 0)[:, None, None]
        )
        candf = F.grid_sample(
            feat,
            grid(torch.where(ok[..., None], cand, torch.zeros_like(cand))).reshape(
                image.shape[0], -1, 1, 2
            ),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).reshape(image.shape[0], 32, N_RAYS, N_BINS)
        rim = (
            F.grid_sample(
                feat,
                grid(
                    torch.where(torch.isfinite(xy).all(-1)[..., None], xy, torch.zeros_like(xy))
                ).reshape(image.shape[0], -1, 1, 2),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            .reshape(image.shape[0], 32, N_RAYS, 1)
            .expand_as(candf)
        )
        gaps = self.bins.reshape(1, 1, 1, N_BINS).expand(image.shape[0], 1, N_RAYS, N_BINS)
        return self.score(torch.cat((candf, rim, gaps), 1)).squeeze(1).float(), ok


def _frame(rim, side):
    p = np.asarray(rim, dtype=np.float64)
    if (
        p.ndim != 2
        or p.shape[1] != 2
        or len(p) < 2
        or not np.isfinite(p).all()
        or side not in ("l", "r")
    ):
        raise ValueError("upper lid must be a finite outer-to-inner XY polyline")
    d = p[-1] - p[0]
    if d[0] * (1 if side == "r" else -1) <= 0:
        raise ValueError("upper lid must be ordered outer-to-inner")
    w = float(np.linalg.norm(d))
    if w < 8:
        raise ValueError("upper lid chord is too short")
    e = d / w
    n = np.array([e[1], -e[0]])
    n *= 1 if n[1] < 0 else -1
    # Native tracked rims can contain a sub-pixel canthus fold. Remove only
    # local backtracks <= 1 source pixel; a material fold is malformed input.
    u = (p - p[0]) @ e / w
    clean = [p[0]]
    for point, cur, prev in zip(p[1:-1], u[1:-1], u[:-1]):
        if cur <= (clean[-1] - p[0]) @ e / w:
            if ((clean[-1] - p[0]) @ e / w - cur) * w <= 1.0:
                continue
            raise ValueError("upper lid must be single-valued and ordered")
        clean.append(point)
    while len(clean) > 1 and (u[-1] - (clean[-1] - p[0]) @ e / w) * w < 0:
        if ((clean[-1] - p[0]) @ e / w - u[-1]) * w > 1.0:
            raise ValueError("upper lid must be single-valued and ordered")
        clean.pop()
    clean.append(p[-1])
    p = np.asarray(clean)
    u = (p - p[0]) @ e / w
    v = (p - p[0]) @ n
    q = np.linspace(0, 1, N_RAYS)
    heights = np.interp(q, u, v)
    anchors = p[0] + (q * w)[:, None] * e + heights[:, None] * n
    axes = np.stack([e, -n]) * (EYE_W / w)
    origin = EYE_W * np.array([0.35, 0.52]) - 0.5
    matrix = np.column_stack([axes, origin - axes @ p[0]])
    return anchors, n, w, matrix


def _tensor(rgb, matrix, device):
    x = (
        cv2.warpAffine(
            rgb, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        ).astype(np.float32)
        / 255
    )
    return (
        torch.from_numpy(
            np.ascontiguousarray(((x - MEAN) / STD).transpose(2, 0, 1), dtype=np.float32)
        )
        .unsqueeze(0)
        .to(device)
    )


class EyeCreaseDetector:
    def __init__(self, checkpoint, device="cuda"):
        self.checkpoint = Path(checkpoint)
        self.device = torch.device(device)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint not found: {self.checkpoint}")
        got = file_sha256(self.checkpoint)
        if got != CHECKPOINT_SHA256:
            raise ValueError(f"checkpoint SHA256 mismatch: expected {CHECKPOINT_SHA256}, got {got}")
        ck = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        if (
            ck.get("signature", {}).get("arch") != ARCH
            or ck["signature"].get("weights_sha256") != BACKBONE_SHA256
        ):
            raise ValueError("incompatible eye-crease checkpoint signature")
        self.model = GapNet()
        self.model.load_state_dict(ck["model"], strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, rgb, side, rim):
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or rgb.dtype != np.uint8
        ):
            raise ValueError("rgb must be uint8 HxWx3")
        anchors, up, width, matrix = _frame(rim, side)
        a = anchors @ matrix[:, :2].T + matrix[:, 2]
        ray = matrix[:, :2] @ (up * width)
        logits, ok = self.model(
            _tensor(rgb, matrix, self.device),
            torch.from_numpy(a).float().to(self.device).reshape(1, N_RAYS, 2),
            torch.from_numpy(ray).float().to(self.device).reshape(1, 2),
        )
        logits = logits.masked_fill(~ok, -torch.inf)
        peak = logits.argmax(-1)
        near = (
            torch.arange(N_BINS, device=self.device)[None, None, :] - peak[..., None]
        ).abs() <= 2
        weights = logits.masked_fill(~near, -torch.inf).softmax(-1)
        gap = (weights * self.model.bins).sum(-1)[0].cpu().numpy()
        valid = ok.any(-1)[0].cpu().numpy()
        pts = anchors + gap[:, None] * (width * up)
        h, w = rgb.shape[:2]
        valid &= (pts >= 0).all(1) & (pts <= np.array([w - 1, h - 1])).all(1)
        return np.where(valid[:, None], pts, np.nan), valid, gap


def render_overlay(rgb, lids, preds, path):
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    for side, col in (("r", "yellow"), ("l", "yellow")):
        d.line([tuple(map(float, p)) for p in lids[side]], fill=col, width=3)
    for side, col in (("r", "red"), ("l", "red")):
        p = preds[side]
        good = np.isfinite(p).all(1)
        if good.sum() >= 2:
            d.line([tuple(map(float, x)) for x in p[good]], fill=col, width=2)
        for x in p[good]:
            d.ellipse((x[0] - 2, x[1] - 2, x[0] + 2, x[1] + 2), fill=col)
    im.save(path)

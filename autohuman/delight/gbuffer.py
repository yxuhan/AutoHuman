"""Calibrated native-UV gbuffer with real face visibility and no ICT masks."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from autohuman.shared import ROOT, read, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True, type=Path)
    a = p.parse_args()
    import numpy as np, torch, trimesh
    from PIL import Image
    from autohuman.support.mesh_utils import load_obj

    sys.path.insert(0, str(ROOT / "external/STFR/texture"))
    from mesh_renderer import MeshRenderer

    v, uv, f, ft = load_obj(a.data_root / "metahuman.obj")
    if (ft < 0).any() or (uv < 0).any() or (uv > 1).any():
        raise ValueError("Valid native UV0 required")
    normals = np.asarray(trimesh.Trimesh(v, f, process=False).vertex_normals).copy()
    # Duplicate corners to retain independent UVs on every native UV seam.
    vertices = torch.tensor(v[f].reshape(-1, 3), device="cuda", dtype=torch.float32)[None]
    normal = torch.tensor(normals[f].reshape(-1, 3), device="cuda", dtype=torch.float32)[None]
    tex = torch.tensor(uv[ft].reshape(-1, 2), device="cuda", dtype=torch.float32)[None] * 2 - 1
    tex[:, :, 1] *= -1
    faces = torch.arange(len(f) * 3, device="cuda").reshape(1, -1, 3)
    meta = read(a.data_root / "transforms.json")
    h, w = int(meta["h"]), int(meta["w"])
    intrinsic = torch.tensor(
        [[meta["fl_x"] / w, 0, meta["cx"] / w], [0, meta["fl_y"] / h, meta["cy"] / h], [0, 0, 1]],
        device="cuda",
        dtype=torch.float32,
    )[None]
    renderer = MeshRenderer("cuda:0")
    records = []
    for folder in ["uv", "uv_mask", "uv_vis", "uv_visibility"]:
        (a.data_root / folder).mkdir(exist_ok=True)
    with torch.inference_mode():
        for frame in meta["frames"]:
            name = Path(frame["file_path"]).name
            pose = torch.tensor(frame["transform_matrix"], device="cuda", dtype=torch.float32)[None]
            front = (((pose[:, :3, 3][:, None] - vertices) * normal).sum(-1, keepdim=True) > 0).float()
            attrs = torch.cat([tex, front], -1)
            image, _ = renderer.render_mesh(
                {"faces": faces, "vertice": vertices, "attributes": attrs, "size": (h, w)},
                intrinsic,
                torch.linalg.inv(pose)[:, :3],
            )
            alpha = (
                torch.tensor(
                    np.asarray(Image.open(a.data_root / "mask" / name).convert("L")).copy(),
                    device="cuda",
                    dtype=torch.float32,
                )
                / 255
            )
            visibility = image[:, 2:3].clamp(0, 1)
            valid = visibility * alpha[None, None]
            Image.fromarray((visibility[0, 0].cpu().numpy() * 255).round().astype(np.uint8)).save(
                a.data_root / "uv_visibility" / name
            )
            torch.save(image[:, :2].detach().cpu(), a.data_root / "uv" / (Path(name).stem + ".pkl"))
            Image.fromarray((valid[0, 0].cpu().numpy() * 255).round().astype(np.uint8)).save(
                a.data_root / "uv_mask" / name
            )
            vis = torch.cat([(image[:, :2] + 1) * 0.5, torch.zeros_like(valid)], 1) * valid
            Image.fromarray((vis[0].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)).save(
                a.data_root / "uv_vis" / name
            )
            records.append({"name": name, "valid_pixels": int((valid > 0.5).sum().item())})
    if not records or max(r["valid_pixels"] for r in records) < 1000:
        raise RuntimeError("Solved mesh does not project into the calibrated face views")
    write(
        a.data_root / "gbuffer.json",
        {"frames": records, "native_uv_seams_preserved": True, "ict_masks_used": False},
    )


if __name__ == "__main__":
    main()

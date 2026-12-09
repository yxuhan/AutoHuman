"""Fit a native-UV diffuse/normal pair to the observed OpenDelight texture.

AutoHuman supplies geometry, conditioning, masks and the six-channel posterior
fitting loop. The denoiser, noise schedule, resizer and split-sum lighting are
loaded from the user's WildCap installation, not packaged here.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from autohuman.shared import read, sha, write
from autohuman.low_vram import requested, checkpoint_prior


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "appearance", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--dps_steps", type=int, default=1000)
    p.add_argument("--init_add_noise_step", type=int, default=600)
    p.add_argument("--n_dpps", type=int, default=20)
    p.add_argument("--eta", type=float, default=1.0)
    p.add_argument("--pho_scale", type=float, default=1.0)
    p.add_argument("--sr_scale", type=int, default=1)
    p.add_argument("--shade_init", type=int, choices=(0, 1), default=1)
    p.add_argument("--sche_light", type=int, choices=(0, 1), default=1)
    p.add_argument("--opt_light_iter", type=int, default=300)
    p.add_argument("--light_res", type=int, default=96)
    p.add_argument("--vis_freq", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--low-vram", action="store_true", default=requested(),
                   help="Checkpoint FP32 UNet blocks while retaining DPS input gradients")
    return p.parse_args()


def observed_domain(folder, cfg):
    """Verify the crop and exclude non-observed texels from photometric fitting."""
    import numpy as np
    from PIL import Image

    box = tuple(cfg["bbox_xyxy"])
    if box != (128, 96, 896, 864):
        raise ValueError("The trained loss exclusion requires the 768-pixel native UV crop [128,96,896,864]")

    def binary(path):
        with Image.open(path) as image:
            values = np.asarray(image.convert("L"))
        if values.shape != (box[3] - box[1], box[2] - box[0]) or not np.isin(values, (0, 255)).all():
            raise ValueError(f"Expected binary mask in crop coordinates: {path}")
        return values == 255

    observation = binary(folder / "solve_mask_lr.png")
    exclusions = binary(cfg["loss_exclusion"])
    if not np.array_equal(exclusions, exclusions[:, ::-1]):
        raise ValueError("The WildCap loss exclusion must be symmetric")
    valid = observation & ~exclusions
    if not valid.any():
        raise ValueError("No observed texels remain for reflectance fitting")
    return valid, int((observation & exclusions).sum())


def object_normals(mesh, box):
    import numpy as np
    import torch
    import trimesh
    from autohuman.support.mesh_utils import load_obj, rasterize

    vertices, uv, faces, corners = load_obj(mesh)
    if (corners < 0).any() or not np.isfinite(uv).all():
        raise ValueError("Solved mesh lacks complete UV0 corner coordinates")
    uv[:, 1] = 1 - uv[:, 1]
    triangles, weights = rasterize(uv, corners, 1024)
    x0, y0, x1, y1 = box
    triangles, weights = triangles[y0:y1, x0:x1], weights[y0:y1, x0:x1]
    visible = triangles >= 0
    normals = trimesh.Trimesh(vertices, faces, process=False).vertex_normals
    atlas = np.zeros((*visible.shape, 3), dtype="float32")
    atlas[visible] = (normals[faces[triangles[visible]]] * weights[visible, :, None]).sum(axis=1)
    return torch.nn.functional.normalize(
        torch.from_numpy(atlas).permute(2, 0, 1)[None].cuda(), dim=1
    ), visible


def build_prior(cfg, box, low_vram=False):
    import k_diffusion as k
    import torch
    from autohuman.reflectance.coordinates import position_encoding, uv_grid

    spec = k.config.load_config(cfg["diffusion_config"])
    conf = spec["model"]
    if conf["input_channels"] != 6 or spec["cond"]["cond_channels"] != 18:
        raise ValueError("Expected six native material channels and 18 UV conditioning channels")
    net = k.config.make_model(spec).eval().requires_grad_(False)
    net.load_state_dict(
        torch.load(cfg["diffusion_weights"], map_location="cpu", weights_only=True)["model_ema"], strict=True
    )
    if low_vram:
        blocks = checkpoint_prior(net)
        print(f"Low VRAM: FP32 prior checkpointing on {blocks} UNet blocks", flush=True)
    prior = k.layers.Denoiser(net.cuda(), data_channel=6, sigma_data=conf["sigma_data"])
    x0, y0, x1, y1 = box
    coords = position_encoding(uv_grid(4 * y0, 4 * x0, y1 - y0, x1 - x0), spec["cond"]["pos_enc_freq"])
    return prior, coords[None].cuda(), conf


def candidate_update(proposal, sigma_up, count, lighting, expected, mask):
    """DDPS: select the perturbation with lowest observed photometric residual."""
    import torch

    noise = torch.randn((count, *proposal.shape[1:]), device=proposal.device, dtype=proposal.dtype)
    candidates = proposal + sigma_up * noise
    scores = (((candidates[:, :3] + 1) * 0.5 * lighting - expected) * mask).square().sum(dim=(1, 2, 3))
    return candidates[scores.argmin()].unsqueeze(0)


def fit(options):
    upstream = ROOT / "external/WildCap"
    if not (upstream / "k_diffusion/config.py").is_file():
        raise FileNotFoundError(f"Install the pinned WildCap checkout at {upstream}")
    sys.path.insert(0, str(upstream))
    import k_diffusion as k
    import kornia
    import numpy as np
    from PIL import Image
    import torch
    from torch.nn import functional as F
    from torchvision.transforms.functional import to_tensor
    from torchvision.utils import save_image
    from tqdm import tqdm
    from utils.lighting import TexelGridLighting
    from utils.resizer import Resizer

    if not (
        2 <= options.init_add_noise_step <= options.dps_steps + 1
        and options.n_dpps > 0
        and options.vis_freq > 0
        and options.sr_scale > 0
    ):
        raise ValueError("Invalid posterior or image sampling schedule")
    cfg = read(options.input)
    box = cfg["bbox_xyxy"]
    out, folder = options.output, options.input.parent
    out.mkdir(exist_ok=True, parents=True)
    write(
        out / "options.json",
        {key: str(value) if isinstance(value, Path) else value for key, value in vars(options).items()},
    )
    torch.manual_seed(options.seed)
    np.random.seed(options.seed)
    valid, excluded = observed_domain(folder, cfg)
    alpha = Image.fromarray(valid.astype("uint8") * 255)
    alpha.save(out / "effective_mask_crop.png")
    atlas = Image.new("L", (1024, 1024))
    atlas.paste(alpha, tuple(box[:2]))
    atlas.save(out / "effective_mask_lr.png")
    mask = to_tensor(alpha)[None].cuda()

    def rgb(name):
        with Image.open(folder / name) as image:
            if image.size != alpha.size:
                raise ValueError(f"Input dimensions do not match native crop: {name}")
            return to_tensor(image.convert("RGB"))[None].cuda()

    def blur(tensor):
        return kornia.filters.gaussian_blur2d(tensor, (3, 3), (0.8, 0.8))

    target = blur(rgb("observed_lr.png").pow(2.2))
    seed_normal = F.normalize(2 * rgb("init_normal_lr.png") - 1, dim=1)
    skin_rgb = read(options.appearance)["skin"]["rgb_srgb_uint8"]
    skin = target.new_tensor(skin_rgb).reshape(1, 3, 1, 1) / 255
    diffuse0 = skin.pow(2.2).expand_as(target)
    normal, covered = object_normals(cfg["mesh"], box)
    save_image((normal + 1) * 0.5, out / "object_normal.png")
    Image.fromarray(covered.astype("uint8") * 255).save(out / "object_normal_coverage.png")
    prior, coords, model = build_prior(cfg, box, getattr(options, "low_vram", False))
    sigmas = k.sampling.get_sigmas_karras(
        options.dps_steps, model["sigma_min"], model["sigma_max"], rho=7.0, device=target.device
    )[-options.init_add_noise_step :]
    initial_shade = ((target / (diffuse0 + 1e-8)) * mask).sum((2, 3)) / mask.sum()
    light = TexelGridLighting(
        device="cuda",
        seg=torch.zeros_like(mask),
        main_light_type="splitsum",
        init_shade=initial_shade[0],
        use_init_shade=bool(options.shade_init),
        operator=blur,
        envlight_path="",
        resolution=options.light_res,
    )
    light_opts = [
        torch.optim.Adam(light.main_light.parameters(), lr=0.01),
        torch.optim.Adam([light.sp_light], lr=0.01),
    ]
    schedules = [torch.optim.lr_scheduler.ExponentialLR(opt, 0.995) for opt in light_opts]
    downsample = Resizer(in_shape=mask.shape, scale_factor=1.0 / options.sr_scale).cuda()

    def photo_error(image):
        return F.mse_loss(downsample(mask * image), downsample(mask * target), reduction="sum")

    latent = torch.cat((2 * diffuse0 - 1, seed_normal), dim=1)
    latent = latent + sigmas[0] * torch.randn_like(latent)
    last = len(sigmas) - 2
    for i in tqdm(range(last + 1)):
        noisy = latent.detach().requires_grad_(True)
        sigma, following = sigmas[i], sigmas[i + 1]
        clean = prior(torch.cat((noisy, coords), dim=1), sigma.reshape(1))
        diffuse = (clean[:, :3] + 1) * 0.5
        shaded, _, _ = light(diffuse, normal, detach=True, baseline=True)
        gradient = torch.autograd.grad(photo_error(shaded), noisy)[0].detach() * mask
        # Match the reference solver's decade-wise gradient cap.
        peak = gradient.abs().max()
        if not torch.isfinite(peak):
            raise FloatingPointError("Non-finite posterior gradient")
        if peak > 0.1:
            gradient *= 10.0 ** (-torch.ceil(torch.log10(peak / 0.1)))

        # The trained baseline omits spatial shadows and disables gradient/TV
        # penalties. Keep its main-light/spatial-light optimizer schedule.
        rendered, shade, main_shade = light(diffuse.detach(), normal, baseline=True)
        idx = int(i > 100)
        if i <= options.opt_light_iter:
            opt = light_opts[idx]
            opt.zero_grad(set_to_none=True)
            (photo_error(rendered) + ((shade - main_shade).relu() * mask).square().sum()).backward()
            opt.step()
            if options.sche_light:
                schedules[idx].step()

        with torch.no_grad():
            lower, stochastic = k.sampling.get_ancestral_step(sigma, following, eta=options.eta)
            dt = lower - sigma
            latent = noisy + k.sampling.to_d(noisy, sigma, clean) * dt - options.pho_scale * gradient
            if following > 0:
                projected, illumination, _ = light((noisy[:, :3] + 1) * 0.5, normal, baseline=True)
                ratio = dt / sigma
                latent = candidate_update(
                    latent,
                    stochastic,
                    options.n_dpps,
                    illumination,
                    (1 + ratio) * projected - ratio * target,
                    mask,
                )
            if i % options.vis_freq == 0 or i == last:
                snapshot = out / f"{i:05d}"
                snapshot.mkdir(exist_ok=True)
                srgb = diffuse.clamp_min(0).pow(1 / 2.2)
                mean = (srgb * mask).sum(dim=(2, 3), keepdim=True) / mask.sum()
                corrected = srgb * (skin / mean.clamp_min(1e-8))
                tangent = (F.normalize(clean[:, 3:6], dim=1) + 1) * 0.5
                save_image(corrected, snapshot / "diff_sr.png")
                save_image(tangent, snapshot / "normal_sr.png")
                save_image(shaded.clamp_min(0).pow(1 / 2.2), snapshot / "shading_sr.png")
                save_image(shade / shade.max().clamp_min(1e-8), snapshot / "shade.png")
                save_image(main_shade / shade.max().clamp_min(1e-8), snapshot / "shade_main.png")
                torch.save(light.state_dict(), snapshot / "envmap.pth")
    from shutil import copyfile

    copyfile(snapshot / "diff_sr.png", out / "diffuse_lr.png")
    copyfile(snapshot / "normal_sr.png", out / "normal_lr_OpenGL.png")
    write(
        out / "manifest.json",
        {
            "channels": ["diffuse", "normal"],
            "steps": last + 1,
            "final_iteration": last,
            "vis_freq": options.vis_freq,
            "skin_rgb_srgb_uint8": skin_rgb,
            "photometric_target": "OpenDelight RGB",
            "bbox_xyxy_1k": box,
            "loss_mask": "effective_mask_crop.png",
            "loss_exclusion_sha256": sha(cfg["loss_exclusion"]),
            "excluded_loss_texels": excluded,
            "low_vram": getattr(options, "low_vram", False),
        },
    )


if __name__ == "__main__":
    fit(cli())

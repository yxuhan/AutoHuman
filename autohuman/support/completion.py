"""Diffuse donor matching and masked Poisson completion."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FORCED_MASK = ROOT / 'data/materials/eyelid_completion_mask.png'


def database(directory):
    paths = [p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    result = {}
    for p in paths:
        key = p.stem.casefold()
        if key in result:
            raise ValueError(f"Duplicate database identity {p.stem}")
        result[key] = p
    return result


def rgb(path, resolution=None):
    img = np.asarray(Image.open(path).convert("RGB"))
    if resolution is not None and img.shape[:2] != (resolution, resolution):
        interpolation = cv2.INTER_CUBIC if img.shape[0] < resolution else cv2.INTER_AREA
        img = cv2.resize(img, (resolution, resolution), interpolation=interpolation)
    return img


def rank_candidates(paths, observed_rgba, match_size):
    # Area-weighted masked downsampling avoids transparent black bleeding into
    # comparisons along the observed boundary.
    observed = observed_rgba[:, :, :3].astype(np.float32) / 255
    coverage = observed_rgba[:, :, 3].astype(np.float32) / 255
    shape = (match_size, match_size)
    weights = cv2.resize(coverage, shape, interpolation=cv2.INTER_AREA)
    numer = cv2.resize(observed * coverage[:, :, None], shape, interpolation=cv2.INTER_AREA)
    target = numer / np.maximum(weights[:, :, None], 1e-8)
    valid = weights >= 0.95
    if valid.sum() < 100:
        raise ValueError("Observed mask is too small for reliable database matching")
    scores = []
    for name, path in paths.items():
        candidate = rgb(path, match_size).astype(np.float32) / 255
        # Gaussian smoothing emphasizes skin tone and broad face appearance,
        # while per-pixel differences still account for spatial face features.
        target_smooth = cv2.GaussianBlur(target, (0, 0), 2.0)
        candidate_smooth = cv2.GaussianBlur(candidate, (0, 0), 2.0)
        diff = np.abs(target_smooth[valid] - candidate_smooth[valid])
        score = float(np.mean(diff))
        scores.append((score, name, path))
    return sorted(scores)


def complete(donor, observed_rgba, backend):
    height, width = donor.shape[:2]
    known_full = observed_rgba[:, :, 3] >= 128
    if known_full.all() or not known_full.any():
        raise ValueError("Expected both observed and missing texels")

    # Solve Δ(output - donor) = 0 in missing regions with Dirichlet values
    # output - donor = observed - donor on every known pixel. This applies
    # donor gradients only outside the observed region, including holes.
    # A coarse-to-fine Jacobi solve carries broad color changes over the atlas;
    # fine-grid iterations propagate the exact boundary into missing pixels.
    delta = observed_rgba[:, :, :3].astype(np.float32) - donor.astype(np.float32)
    sizes = []
    size = 64
    while size < width:
        sizes.append(size)
        size *= 2
    sizes.append(width)
    kernel = np.array([[0, .25, 0], [.25, 0, .25], [0, .25, 0]], dtype=np.float32)
    correction = None
    cv2.setNumThreads(8)
    if backend == "fpie-openmp":
        from fpie.process import GridProcessor
    for size in sizes:
        if size == width:
            known = known_full
            boundary = delta
        else:
            coverage = cv2.resize(known_full.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
            weighted = cv2.resize(delta * known_full[:, :, None], (size, size), interpolation=cv2.INTER_AREA)
            known = coverage >= 0.5
            boundary = weighted / np.maximum(coverage[:, :, None], 1e-6)
        if correction is None:
            correction = np.broadcast_to(boundary[known].mean(axis=0), (size, size, 3)).copy()
        else:
            correction = cv2.resize(correction, (size, size), interpolation=cv2.INTER_LINEAR)
        correction[known] = boundary[known]
        iterations = 300 if size <= 512 else 120
        if backend == "fpie-openmp":
            source = donor.astype(np.float32) if size == width else cv2.resize(
                donor, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
            initial = source + correction
            initial[known] = source[known] + boundary[known]
            processor = GridProcessor(gradient="src", backend="openmp", n_cpu=8, grid_x=8, grid_y=8)
            processor.reset(source, (~known).astype(np.uint8) * 255, initial, (0, 0), (0, 0))
            result, _ = processor.step(iterations)
            correction = result.astype(np.float32) - source
            del processor, source, initial, result
        else:
            for _ in range(iterations):
                correction = cv2.filter2D(correction, -1, kernel, borderType=cv2.BORDER_REPLICATE)
                correction[known] = boundary[known]
        print(f"  Poisson grid {size}: {iterations} iterations", flush=True)
    output = np.clip(np.rint(donor.astype(np.float32) + correction), 0, 255).astype(np.uint8)
    output[known_full] = observed_rgba[:, :, :3][known_full]
    if not np.array_equal(output[known_full], observed_rgba[:, :, :3][known_full]):
        raise RuntimeError("Observed pixels were modified")
    return output

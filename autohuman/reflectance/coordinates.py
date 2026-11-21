"""UV positional encoding used by the trained MetaHuman prior."""

import torch


def position_encoding(uv, frequencies=4):
    """Encode UV in checkpoint order: raw coordinates then sine/cosine per frequency."""
    coords = 2 * uv - 1
    out = [coords]
    for i in range(frequencies):
        out.extend([torch.sin(coords * (2**i)), torch.cos(coords * (2**i))])
    return torch.cat(out, dim=0)


def uv_grid(y0, x0, height=64, width=64):
    # LR texel centers correspond to HR centers x0+2+4*j; origins may be fractional at 1K.
    y, x = torch.meshgrid(
        torch.arange(height, dtype=torch.float32), torch.arange(width, dtype=torch.float32), indexing="ij"
    )
    return torch.stack([(x0 + 4 * x + 2) / 4096, 1 - (y0 + 4 * y + 2) / 4096])

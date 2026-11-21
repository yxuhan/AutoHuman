from pathlib import Path

import numpy as np
from numba import njit


def load_obj(path):
    vertices, uv, faces, face_uv = [], [], [], []
    for line in Path(path).read_text().splitlines():
        pieces = line.split()
        if not pieces:
            continue
        if pieces[0] == 'v':
            vertices.append(list(map(float, pieces[1:4])))
        elif pieces[0] == 'vt':
            uv.append(list(map(float, pieces[1:3])))
        elif pieces[0] == 'f':
            corners = []
            for token in pieces[1:]:
                part = token.split('/')
                v = int(part[0])
                t = int(part[1]) if len(part) > 1 and part[1] else 0
                corners.append((v - 1 if v > 0 else len(vertices) + v,
                                t - 1 if t > 0 else len(uv) + t if t < 0 else -1))
            for index in range(1, len(corners) - 1):
                triangle = [corners[0], corners[index], corners[index + 1]]
                faces.append([corner[0] for corner in triangle])
                face_uv.append([corner[1] for corner in triangle])
    return (np.asarray(vertices, np.float64), np.asarray(uv, np.float64),
            np.asarray(faces, np.int64), np.asarray(face_uv, np.int64))


@njit(cache=True)
def rasterize(uv, faces, size):
    ids = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 3), np.float32)
    for index in range(len(faces)):
        a, b, c = uv[faces[index, 0]], uv[faces[index, 1]], uv[faces[index, 2]]
        lo = np.floor(np.minimum(np.minimum(a, b), c) * size - .5).astype(np.int64)
        hi = np.ceil(np.maximum(np.maximum(a, b), c) * size - .5).astype(np.int64)
        e1, e2 = b - a, c - a
        det = e1[0] * e2[1] - e1[1] * e2[0]
        if abs(det) < 1e-16:
            continue
        for y in range(max(0, lo[1]), min(size - 1, hi[1]) + 1):
            for x in range(max(0, lo[0]), min(size - 1, hi[0]) + 1):
                dx, dy = (x + .5) / size - a[0], (y + .5) / size - a[1]
                w1 = (dx * e2[1] - dy * e2[0]) / det
                w2 = (e1[0] * dy - e1[1] * dx) / det
                w0 = 1 - w1 - w2
                if min(w0, w1, w2) >= -1e-8:
                    ids[y, x] = index
                    bary[y, x, 0], bary[y, x, 1], bary[y, x, 2] = w0, w1, w2
    return ids, bary


def similarity(source, target):
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < 3:
        raise ValueError("Similarity needs corresponding Nx3 points")
    x, y = source - source.mean(0), target - target.mean(0)
    if np.linalg.matrix_rank(x) < 2 or not np.isfinite([source, target]).all():
        raise ValueError("Invalid similarity anchors")
    u, s, vt = np.linalg.svd(y.T @ x)
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    rotation = (u * sign) @ vt
    scale = float(s @ sign / np.sum(x * x))
    if scale <= 0:
        raise ValueError("Nonpositive alignment scale")
    transform = np.eye(4)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = target.mean(0) - scale * rotation @ source.mean(0)
    return transform


def write_obj(path,vertices,uv,faces,face_uv,material=None):
    with Path(path).open('w') as f:
        f.write('# Geometry diagnostic; coordinates described in manifest.json\n')
        if material:f.write('mtllib identity_input.mtl\nusemtl skin\n')
        for p in vertices:f.write('v '+' '.join(format(float(x),'.12g') for x in p)+'\n')
        for p in uv:f.write('vt '+' '.join(format(float(x),'.12g') for x in p)+'\n')
        for v,t in zip(faces,face_uv):f.write('f '+' '.join(f'{a+1}/{b+1}' for a,b in zip(v,t))+'\n')

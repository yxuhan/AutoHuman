"""Convert the detector's ordered subpixel samples to native dense contour points."""

from pathlib import Path

from autohuman.shared import read, sha, write

FIT_ID = "pchip-pixels-4x-v1"
SUBDIVISIONS = 4


def _endpoint(a, b):
    slope = (3 * a - b) / 2
    if slope * a <= 0:
        return 0.0
    return 3 * a if a * b < 0 and abs(slope) > 3 * abs(a) else slope


def _interpolate(values):
    # Each detector ray is equally spaced in eye-chord coordinates.
    d = [b - a for a, b in zip(values, values[1:])]
    slopes = [_endpoint(d[0], d[1])]
    slopes.extend(2 * a * b / (a + b) if a * b > 0 else 0.0 for a, b in zip(d, d[1:]))
    slopes.append(_endpoint(d[-1], d[-2]))
    result = []
    for i, delta in enumerate(d):
        for j in range(SUBDIVISIONS):
            t = j / SUBDIVISIONS
            result.append(
                values[i]
                + t
                * (
                    slopes[i]
                    + t
                    * (
                        3 * delta
                        - 2 * slopes[i]
                        - slopes[i + 1]
                        + t * (slopes[i] + slopes[i + 1] - 2 * delta)
                    )
                )
            )
    return [*result, values[-1]]


def fit_points(points):
    x, y = zip(*points)
    return [list(p) for p in zip(_interpolate(x), _interpolate(y))]


def fitted_annotation(first, raw_path):
    from autohuman.crease_contract import validate_prediction

    raw = read(raw_path)
    validate_prediction(first, raw)
    keys = (
        "detector_id",
        "checkpoint_sha256",
        "reference_sha256",
        "image_sha256",
        "landmarks_sha256",
        "width",
        "height",
    )
    return {
        **{key: raw[key] for key in keys},
        "fit": FIT_ID,
        "raw_prediction_sha256": sha(raw_path),
        "curves": {key: fit_points(points) for key, points in raw["curves"].items()},
    }


def validate_fit(first, raw_path, fitted):
    expected = fitted_annotation(first, raw_path)
    if expected != fitted:
        raise ValueError(
            "Native contours differ from the fitted, first-solve-bound raw predictions"
        )


def save_fit(first, raw_path, output):
    from PIL import Image, ImageDraw

    output = Path(output)
    fitted = fitted_annotation(first, raw_path)
    raw = read(raw_path)
    lids = read(first / "solved_lids.json")["curves"]
    with Image.open(first / "identity_mesh_unlit.png") as image:
        overlays = [image.convert("RGB"), image.convert("RGB")]
    for canvas, is_fit in zip(overlays, (False, True)):
        draw = ImageDraw.Draw(canvas)
        for side in ("l", "r"):
            curve = "crv_eyecrease_" + side
            draw.line(list(map(tuple, lids["crv_lid_upper_" + side])), fill="yellow", width=2)
            if is_fit:
                draw.line(list(map(tuple, fitted["curves"][curve])), fill="lime", width=3)
            for x, y in raw["curves"][curve]:
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="red")
        canvas.save(output.with_name("overlay.png" if is_fit else "raw_overlay.png"))
    write(output, fitted)
    return fitted

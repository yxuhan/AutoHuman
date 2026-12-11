"""Read-only checks for a configured AutoHuman Linux server. Never installs packages or weights."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROBES = {
    "stfr_python": "import torch, cv2, yaml, open3d, tinycudann, pytorch3d._C, diff_surfel_rasterization, simple_knn._C",
    "opendelight_python": "import torch, cv2, mediapipe, onnxruntime, ibug.face_alignment, ibug.face_detection",
    "realdenseface_python": "import torch, nvdiffrast.torch; from common import fix_chumpy; import flame_solver.cuda_ext",
    "reflectance_python": "import torch, nvdiffrast.torch, dctorch, einops",
    "vlm_python": "import torch; from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument(
        "--bald", action="store_true", help="Check optional Qwen hair removal dependencies"
    )
    parser.add_argument('--low-vram', action='store_true',
                        help='Check the API profile without local Qwen models or dependencies')
    args = parser.parse_args()
    import yaml

    sys.path.insert(0, str(ROOT))
    from autohuman.conda_env import resolve_config
    from autohuman.shared import server_config_path
    cfg = resolve_config(yaml.safe_load(server_config_path(args.config).read_text()), ROOT,
                         low_vram=args.low_vram)
    paths = cfg["paths"]
    errors = []

    def check(label, fn):
        try:
            result = fn()
            print(f"OK   {label}: {result}")
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            errors.append(label)
            print(f"FAIL {label}: {exc}")
            if getattr(exc, "stderr", None):
                print(exc.stderr.strip())

    def command(argv, cwd=ROOT, env=None):
        return subprocess.run(
            argv, cwd=cwd, env=env, text=True, capture_output=True, check=True
        ).stdout.strip()

    def pinned(name, revision):
        checkout = ROOT / "external" / name
        if not (checkout / ".git").exists():
            raise ValueError(f"missing checkout: {checkout}")
        head = command(["git", "rev-parse", "HEAD"], checkout)
        if head != revision:
            raise ValueError(f"expected {revision}, found {head}")
        status = subprocess.run(
            ["git", "submodule", "status", "--recursive"],
            cwd=checkout,
            text=True,
            capture_output=True,
            check=True,
        ).stdout
        if any(line and line[0] != " " for line in status.splitlines()):
            raise ValueError("initialize/update pinned submodules")
        return head

    sources = json.loads((ROOT / "requirements/sources.json").read_text())
    for name, (_, revision) in sources.items():
        check(name, lambda: pinned(name, revision))

    def probe(python, imports, cwd=ROOT):
        imports += "; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
        return command(
            [python, "-B", "-c", imports],
            cwd,
            {
                **os.environ,
                "PATH": str(Path(python).parent) + os.pathsep + os.environ["PATH"],
            },
        )

    for key, imports in PROBES.items():
        if args.low_vram and key == 'vlm_python':
            continue
        cwd = ROOT / "external/RealDenseFace" if key == "realdenseface_python" else ROOT
        check(key, lambda: probe(paths[key], imports, cwd))
    if args.bald and not args.low_vram:
        qwen = cfg["qwen_image"]
        imports = "import torch; from diffusers import QwenImage21Pipeline"
        if qwen.get("acceleration", "int8") == "int8":
            imports += "; import bitsandbytes"
        check("qwen_image", lambda: probe(qwen["python"], imports))
        check(
            "Qwen image model",
            lambda: (ROOT / qwen["model"] / "model_index.json").resolve(strict=True),
        )
    print(
        "Model/data checksums: python autohuman/resources.py (separate; reads large files)."
    )
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())

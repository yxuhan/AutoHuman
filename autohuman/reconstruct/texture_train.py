"""Run pinned STFR texture training with one-view gradient accumulation."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from autohuman.low_vram import accumulate_texture_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("volume", "uv"), required=True)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    folder, key = ("refinement", "img") if args.kind == "volume" else ("texture", "pixels")
    script = ROOT / "external/STFR" / folder / "build_texture.py"
    source = accumulate_texture_source(script.read_text(encoding="utf-8"), key)
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *arguments]
    print(f"Low VRAM: {args.kind} texture microbatch=1, original effective batch and precision", flush=True)
    exec(compile(source, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})


if __name__ == "__main__":
    main()

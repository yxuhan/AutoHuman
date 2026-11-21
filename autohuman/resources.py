"""Verify the pinned local resource groups without fetching or modifying files."""

import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autohuman.shared import ROOT, read, sha


def group(path):
    if path.startswith("models/realdenseface/"):
        return "geometry"
    if path.startswith("models/Qwen3.5-9B/"):
        return "appearance"
    return "materials"


def tree_digest(folder):
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    entries = sorted((p.relative_to(folder).as_posix(), p) for p in files)
    digest = hashlib.sha256()
    for name, path in entries:
        digest.update(f"{name}\0{sha(path)}\n".encode())
    return {"files": len(entries), "sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group",
        choices=("geometry", "appearance", "materials"),
        help="Default: all groups",
    )
    args = parser.parse_args()
    manifest = read(ROOT / "autohuman/resources.json")
    failures = []
    for name, digest in manifest["sha256"].items():
        if args.group and group(name) != args.group:
            continue
        path = ROOT / name
        if not path.is_file() or sha(path) != digest:
            failures.append(name)
    if args.group in (None, "materials"):
        for directory, expected in manifest["trees"].items():
            try:
                matches = tree_digest(ROOT / directory) == expected
            except FileNotFoundError:
                matches = False
            if not matches:
                failures.append(directory)
    if failures:
        raise SystemExit("Missing or mismatched resources:\n" + "\n".join(failures))
    print(
        f"Verified pinned {args.group or 'geometry, appearance and materials'} resources."
    )


if __name__ == "__main__":
    main()

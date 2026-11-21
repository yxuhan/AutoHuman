"""Calibrated comparisons for native-UV jobs."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from autohuman.shared import ROOT, alignment_directory, artifact, identity_handoff, read_material_state, read, sha, utc, write
from autohuman.compare_render.camera import camera_ue
from autohuman.compare_render.sheets import KINDS, ensure_alignments, make_sheets


def prepare(job, out):
    stages = read_material_state(job)["stages"]
    delight = Path(stages["delight"]["output"])
    views_root, texture = delight / "views", delight / "texture"
    aligned = read(alignment_directory(job) / "solved_alignment.json")
    transform = np.linalg.inv(aligned["character_to_reconstruction_matrix"])
    meta = read(texture / "transforms.json")
    images = {row["name"]: row for row in read(views_root / "manifest.json")["views"]}
    anchors = read(identity_handoff(job) / "identity_alignment.json")
    center = np.mean(anchors["target_vertices"], axis=0)
    views = []
    for frame in meta["frames"]:
        name = Path(frame["file_path"]).name
        camera = camera_ue(frame["transform_matrix"], transform,
                           {"scale": 1, "rotation": np.eye(3), "translation": [0, 0, 0]})
        if (center - camera["position_cm"]) @ camera["forward"] <= 0:
            raise ValueError(f"Camera points away from the solved head: {name}")
        captured, delighted = (images[name][kind] for kind in ("captured", "delighted"))
        for item in (captured, delighted):
            if sha(item["path"]) != item["sha256"]:
                raise ValueError("Comparison source frame changed")
        views.append({"name": Path(name).stem, "source_frame": name, "width": int(meta["w"]),
                      "height": int(meta["h"]), "intrinsics": {
                          k: float(frame[field] if field in frame else meta[field])
                          for k, field in (("fx", "fl_x"), ("fy", "fl_y"), ("cx", "cx"), ("cy", "cy"))},
                      "camera_ue": camera, "captured": captured, "opendelight": delighted})
    request = {"views": views, "render_mode": "UE GBuffer BaseColor",
               "mesh_sha256": aligned["target_mesh_sha256"]}
    write(out / "input.json", request)
    return {"input": artifact(out / "input.json")}


def finish(job, out):
    request = read(out / "input.json")
    views = request["views"]
    with zipfile.ZipFile(out / "ue_renders.zip") as bundle:
        report = json.loads(bundle.read("ue_report.json"))
        if report["input_manifest_sha256"] != sha(out / "input.json"):
            raise ValueError("UE render camera manifest mismatch")
        if set(report["frames"]) != {v["name"] for v in views}:
            raise ValueError("UE render frame list mismatch")
        alignment_views = []
        for view in views:
            # OpenDelight computed its alignment on the edited RGB input.
            edited = Path(view["opendelight"]["path"]).parents[3] / "edited" / view["source_frame"]
            alignment_views.append({**view, "captured": artifact(edited)})
        alignments = ensure_alignments(job, {**request, "views": alignment_views}, out)
        cells = []
        for view in views:
            name = view["name"]
            paths = {kind: out / kind / (name + ".png") for kind in KINDS}
            for path in paths.values():
                path.parent.mkdir(exist_ok=True)
            for kind in ("captured", "opendelight"):
                shutil.copyfile(view[kind]["path"], paths[kind])
            render = paths["ue_basecolor"]
            render.write_bytes(bundle.read("renders/" + name + ".png"))
            with Image.open(render) as image:
                if image.size != (view["width"], view["height"]) or sha(render) != report["frames"][name]["sha256"]:
                    raise ValueError("Invalid UE render: " + name)
            cells.append({"name": name, "images": {k: str(p) for k, p in paths.items()}, **alignments[name]})
    summary = make_sheets(out / "grids", cells)
    write(out / "manifest.json", summary)
    write(out / "ue_report.json", report)
    with zipfile.ZipFile(out / "comparison.zip", "w", compression=zipfile.ZIP_STORED) as bundle:
        for path in [out / "manifest.json", *(p for kind in (*KINDS, "grids") for p in (out / kind).glob("*.png"))]:
            bundle.write(path, path.relative_to(out).as_posix())
    return {"bundle": artifact(out / "comparison.zip"), "views": len(views)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "finish"))
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    job = args.job.resolve(strict=True)
    if job.parent != ROOT / "runs/autohuman" or len(args.attempt) != 12 or any(c not in "0123456789abcdef" for c in args.attempt):
        raise ValueError("Invalid comparison stage path")
    out = job / "stages/compare_render" / args.attempt
    out.mkdir(parents=True, exist_ok=True)
    log = job / "logs" / f"compare_render_{args.attempt}.log"
    log.parent.mkdir(exist_ok=True)
    status = job / "status.json"
    state = read(status)
    entry = {"status": "running", "output": str(out), "log": str(log), "started": utc()}
    if args.action == "finish":
        previous = state.get("compare_render", {})
        if previous.get("output") == str(out):
            entry["started"] = previous["started"]
    state["compare_render"] = entry
    write(status, state)
    with log.open("a", encoding="utf-8") as stream:
        print(f"[{utc()}] {args.action}", file=stream, flush=True)
        try:
            result = (prepare if args.action == "prepare" else finish)(job, out)
            if args.action == "finish":
                entry.update(status="succeeded", ended=utc(), files=[artifact(out / "manifest.json")])
        except Exception as exc:
            entry.update(status="failed", ended=utc(), error=str(exc))
            print(str(exc), file=stream)
            raise
        finally:
            write(status, state)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

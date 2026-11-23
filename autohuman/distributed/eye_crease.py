"""Run one learned crease prediction bound to a first Identity solve."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from autohuman.crease_contract import DETECTOR_ID
from autohuman.crease_fit import save_fit, validate_fit
from autohuman.shared import (
    ROOT,
    artifact,
    read,
    server_settings,
    sha,
    stage_path,
    scan_directory,
    write,
)


def predict(job, reference_hash):
    if job.parent != ROOT / "runs/autohuman" or not re.fullmatch(r"[0-9a-f]{64}", reference_hash):
        raise ValueError("Invalid eye crease job or reference")
    request = read(job / "request.json")
    if request.get("eye_crease") != DETECTOR_ID:
        raise ValueError("This job did not request this eye crease detector")
    gpu = int(request["device"])
    python = server_settings(request)["paths"]["realdenseface_python"]
    root = stage_path(job, "identity", "eye_crease") / reference_hash
    first = root / "first"
    if sha(first / "reference.json") != reference_hash:
        raise ValueError("First-solve reference changed")
    sources = read(first / "reference.json")["sources"]
    scan = read(scan_directory(job) / "manifest.json")
    for key, expected in [
        ("request", sha(job / "request.json")),
        ("mesh", scan["mesh"]["sha256"]),
        ("scan_albedo", scan["texture"]["sha256"]),
    ]:
        if sources.get(key) != expected:
            raise ValueError("First solve is not bound to this job: " + key)
    report = root / "prediction.json"
    lock = ROOT / ".tools" / f"autohuman_gpu_{gpu}.lock"
    lock.parent.mkdir(exist_ok=True)
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if report.exists():
            result = read(report)
            for entry in result.values():
                if sha(entry["path"]) != entry["sha256"]:
                    raise ValueError("Cached prediction artifact changed: " + entry["path"])
            validate_fit(first, Path(result["raw"]["path"]), read(result["curves"]["path"]))
            return result
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(gpu),
            PYTHONDONTWRITEBYTECODE="1",
            PATH=str(Path(python).parent) + os.pathsep + os.environ.get("PATH", ""),
        )
        log = root / "inference.log"
        temp = Path(tempfile.mkdtemp(prefix="detector-attempt-", dir=root))
        with log.open("a") as output:
            cmd = [
                python,
                "-u",
                "-B",
                "-m",
                "autohuman.eye_crease",
                "--input-dir",
                first,
                "--output",
                temp / "raw_prediction.json",
                "--overlay",
                temp / "raw_overlay.png",
                "--device",
                "cuda:0",
                "--expect-detector-id",
                DETECTOR_ID,
            ]
            run = subprocess.run(
                cmd, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT, timeout=900
            )
            if run.returncode:
                raise RuntimeError(f"Eye crease inference failed ({run.returncode}); see {log}")
            try:
                save_fit(first, temp / "raw_prediction.json", temp / "curves.json")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Cannot fit a native crease: {exc}. Raw detector output: {temp}") from exc
            result = {}
            for key, filename in [
                ("raw", "raw_prediction.json"),
                ("raw_overlay", "raw_overlay.png"),
                ("overlay", "overlay.png"),
                ("curves", "curves.json"),
            ]:
                path = root / filename
                (temp / filename).replace(path)
                result[key] = artifact(path)
        temp.rmdir()
        write(report, result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--reference-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(predict(args.job.resolve(strict=True), args.reference_sha256)))

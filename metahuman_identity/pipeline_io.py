"""Host-only package publication and independent saved-asset checks."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
ENGINE = None  # Assigned from the local configuration by client/workflow.py.
WORKER_CONTENT = ROOT.parent / ".local/ue_worker/Content"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_project(project, assets, output, name="reload", validate_contract=True):
    report = output / (name + ".json")
    request = output / (name + "_request.json")
    request.write_text(json.dumps({"assets": assets, "report": str(report), "validate_contract": validate_contract}), encoding="utf-8")
    report.unlink(missing_ok=True)
    log = output / (name + ".log")
    args = [str(ENGINE / "Engine/Binaries/Win64/UnrealEditor-Cmd.exe"), "-project=" + str(project),
            "-run=pythonscript", "-script=" + str(ROOT / "project_asset_report.py"),
            "-PipelineRequest=" + str(request), "-NullRHI", "-Unattended", "-NoSplash", "-NoSound",
            "-NoAutoSave", "-NoLiveCoding", "-NoAssetRegistryCache",
            "-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities"]
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
    if result.returncode or not report.exists():
        raise RuntimeError("Saved-asset inspection failed; see " + str(log))
    return json.loads(report.read_text(encoding="utf-8"))


def publish(project, manifest, output):
    target = Path(project).parent / "Content"
    record = output / "published_hashes.json"
    owned = json.loads(record.read_text()) if record.exists() else {}
    planned = []
    for relative, digest in manifest["files"].items():
        src, dst = WORKER_CONTENT / relative, target / relative
        if sha(src) != digest:
            raise RuntimeError("Worker package changed: " + relative)
        if dst.exists() and sha(dst) not in (digest, owned.get(relative)):
            raise RuntimeError("Refusing to overwrite external edits: " + str(dst))
        planned.append((src, dst, digest, relative))
    for src, dst, digest, relative in planned:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or sha(dst) != digest:
            temporary = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copy2(src, temporary)
            os.replace(temporary, dst)
        assert sha(dst) == digest
        owned[relative] = digest
        temporary_record = record.with_suffix(".json.tmp")
        temporary_record.write_text(json.dumps(owned, indent=2), encoding="utf-8")
        os.replace(temporary_record, record)
    return owned

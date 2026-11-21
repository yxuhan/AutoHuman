"""Managed offscreen UE preview for the solved character."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "client"), str(ROOT / "metahuman_identity")]
from common import read, write, sha, lock, within
from ue_stage import prepare_worker
from ue_remote import connect_editor, run_source, call_json
from render_character import render
from windows_process import identity


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True, type=Path)
    p.add_argument("--materials", action="store_true")
    p.add_argument("--compare", type=Path)
    a = p.parse_args()
    output = a.job.resolve()
    ue = read(output / "local_config.json")["ue"]
    geometry = read(output / "geometry.json")
    material = output / "materials.json"
    with lock(ROOT / ".local/ue.lock", timeout=ue.get("stage_timeout", 1800)):
        project = prepare_worker(ue)
        ready = output / "preview_ready.json"
        ready.unlink(missing_ok=True)
        env = os.environ.copy()
        env["MHP_WORKER_READY"] = str(ready)
        log = a.compare / "ue.log" if a.compare else output / "ue_preview.log"
        if a.compare:
            worker = ROOT / ".local/ue_worker/Content"
            content = Path(ue["project"]).parent / "Content"
            expected = read(output / "final_assets.json")["files"]
            for name, digest in expected.items():
                target = within(worker / name, worker)
                if target.is_file() and sha(target) == digest:
                    continue
                source = within(content / name, content)
                if not source.is_file() or sha(source) != digest:
                    raise RuntimeError("Final comparison asset changed: " + name)
                target.parent.mkdir(parents=True, exist_ok=True)
                import shutil

                shutil.copy2(source, target)
            write(a.compare / "asset_snapshot.json", {"files": expected})
        argv = [
            str(Path(ue["engine"]) / "Engine/Binaries/Win64/UnrealEditor-Cmd.exe"),
            str(project),
            "-d3d12",
            "-sm6",
            "-RenderOffscreen",
            "-Unattended",
            "-NoSplash",
            "-NoSound",
            "-NoLoadingScreen",
            "-NoAutoSave",
            "-NoLiveCoding",
            "-ResX=1024",
            "-ResY=1024",
            "-ForceRes",
            "-ExecutePythonScript=" + str(ROOT / "client/ue_bootstrap.py"),
            "-abslog=" + str(log),
        ]
        proc = subprocess.Popen(
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        write(
            output / "managed_worker.json",
            {"pid": proc.pid, "project": str(project), "identity": identity(proc.pid)},
        )
        try:
            deadline = time.monotonic() + ue.get("startup_timeout", 600)
            while not ready.exists():
                if proc.poll() is not None:
                    raise RuntimeError("UE preview exited; see " + str(log))
                if time.monotonic() > deadline:
                    raise TimeoutError("UE preview startup timed out")
                time.sleep(1)
            with connect_editor(project.stem, ue["engine"], timeout=30) as remote:
                if a.compare:
                    run_source(
                        remote,
                        "import sys,json,unreal\n"
                        + f"sys.path[:0]={[str(ROOT / 'metahuman_identity'), str(ROOT / 'client')]!r}\n"
                        + "import portrait_runtime",
                        echo=False,
                    )
                    from compare_render import render_in_worker

                    render_in_worker(remote, output, a.compare)
                    return
                normal_source = ""
                if a.materials:
                    normal_source = (
                        "import ue_materials\nfrom pathlib import Path\n"
                        + f"ue_materials.apply_normal(character,subsystem,Path({str(output)!r}))\n"
                    )
                run_source(
                    remote,
                    "import sys,json,unreal\n"
                    + f"sys.path[:0]={[str(ROOT / 'metahuman_identity'), str(ROOT / 'client'), str(ROOT / 'autohuman/identity')]!r}\n"
                    + "import character_common as common,portrait_runtime,project_asset_report\n"
                    + f"character=unreal.load_asset({geometry['character']!r})\n"
                    + "subsystem=common.edit(character)\n"
                    + f"common.verify_face_geometry(character,subsystem,{geometry['face_geometry']!r})\n"
                    + normal_source
                    + f"portrait_runtime.prepare(character,{str(output)!r},expected_hair=False)",
                )
                report = render(remote, output, expected_hair=False)
                if a.materials:
                    normal_path = geometry["character"].rsplit("/", 1)[0] + "/T_FaceNormal.T_FaceNormal"
                    textures = read(output / "texture_validation.json")["after"]["textures"]
                    normal = next((texture for texture in textures if texture["path"] == normal_path), None)
                    if normal is None or (normal["resident_width"], normal["resident_height"]) != (
                        4096,
                        4096,
                    ):
                        raise RuntimeError(
                            "Rendered MetaHuman does not use the full-resolution tangent normal"
                        )
                    report["normal_texture"] = normal
                for angle, label in [(45, "metahuman_left45"), (-45, "metahuman_right45")]:
                    run_source(remote, f"import body_runtime\nbody_runtime.review_angle({angle})", echo=False)
                    time.sleep(0.5)
                    run_source(remote, f"portrait_runtime.capture_image({label!r})", echo=False)
                write(
                    output / "final_assets.json",
                    call_json(remote, f"project_asset_report.describe([{geometry['character']!r}])"),
                )
                report.update(
                    geometry_sha256=sha(output / "geometry.json"),
                    materials=["diffuse", "normal"] if a.materials else [],
                    materials_sha256=sha(material) if a.materials else None,
                    views={
                        name: sha(output / (name + ".png"))
                        for name in ["metahuman_final", "metahuman_left45", "metahuman_right45"]
                    },
                )
                write(output / "preview.json", report)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=15)
            (output / "managed_worker.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()

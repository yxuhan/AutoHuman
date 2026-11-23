"""Bounded child process owning only its own hidden UE worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from common import ROOT, lock, read, write, sha, within
from windows_process import identity as process_identity

IDENTITY = ROOT / "metahuman_identity"
sys.path.insert(0, str(IDENTITY))
from ue_remote import connect_editor, run_source, call_json


def prepare_worker(cfg):
    folder = ROOT / ".local" / "ue_worker"
    folder.mkdir(parents=True, exist_ok=True)
    engine = Path(cfg["engine"])
    project = folder / "MHPWorker.uproject"
    plugins = ["MetaHuman", "MetaHumanCharacter", "MetaHumanGenerator", "IdentityPythonBridge",
               "PythonScriptPlugin", "EditorScriptingUtilities"]
    desired = {"FileVersion": 3, "EngineAssociation": "5.8", "Plugins": [{"Name": n, "Enabled": True} for n in plugins]}
    if not project.exists() or read(project) != desired:
        write(project, desired)
    (folder / "Config").mkdir(exist_ok=True)
    renderer = (IDENTITY / "assets/renderer_settings.ini").read_text()
    (folder / "Config/DefaultEngine.ini").write_text(renderer + "\n" + "\n".join([
        "[/Script/PythonScriptPlugin.PythonScriptPluginSettings]", "bRemoteExecution=True",
        "RemoteExecutionMulticastBindAddress=127.0.0.1", "RemoteExecutionMulticastTtl=0",
        "bRunPipInstallOnStartup=False", "[/Script/EngineSettings.GameMapsSettings]",
        "EditorStartupMap=/Engine/Maps/Entry.Entry", "GameDefaultMap=/Engine/Maps/Entry.Entry", ""]))
    source = IDENTITY / "worker/Plugins/IdentityPythonBridge"
    destination = folder / "Plugins/IdentityPythonBridge"
    source_files = [source / "IdentityPythonBridge.uplugin", *sorted((source / "Source").rglob("*.*"))]
    engine_version = engine / "Engine/Build/Build.version"
    engine_modules = engine / "Engine/Binaries/Win64/UnrealEditor.modules"
    build_id = read(engine_modules).get("BuildId", "") if engine_modules.exists() else ""
    fingerprint = hashlib.sha256((str(engine.resolve()) + sha(engine_version) + str(build_id) + json.dumps([
        (str(p.relative_to(source)), sha(p)) for p in source_files])).encode()).hexdigest()
    for p in source_files:
        target = destination / p.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or sha(target) != sha(p):
            shutil.copy2(p, target)
    record = folder / "bridge_build.json"
    binary = destination / "Binaries/Win64/UnrealEditor-IdentityPythonBridge.dll"
    if not record.exists() or read(record).get("fingerprint") != fingerprint or not binary.exists():
        print("Building the small UE Identity/export bridge (once per source/engine change)...", flush=True)
        log = folder / "bridge_build.log"
        with log.open("w") as stream:
            result = subprocess.run([str(engine / "Engine/Build/BatchFiles/Build.bat"), "UnrealEditor", "Win64",
                "Development", "-Project=" + str(project), "-MaxParallelActions=2", "-NoHotReloadFromIDE",
                "-NoEngineChanges", "-WaitMutex"], cwd=engine / "Engine/Build/BatchFiles",
                stdout=stream, stderr=subprocess.STDOUT, timeout=1200)
        if result.returncode or not binary.is_file():
            raise RuntimeError("Bridge build failed; see " + str(log))
        write(record, {"fingerprint": fingerprint})
    return project


def wait(remote, expression, seconds, message):
    deadline = time.monotonic() + seconds
    while not call_json(remote, expression):
        if time.monotonic() >= deadline:
            raise TimeoutError(message)
        time.sleep(.3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("geometry_first", "geometry_second", "geometry", "diffuse", "appearance_catalog", "appearance_palette", "body_inputs"))
    p.add_argument("--job", required=True)
    args = p.parse_args()
    output = Path(args.job).resolve()
    cfg = read(output / "ue_config.json")
    ue = read(output / "local_config.json")["ue"]
    with lock(ROOT / ".local/ue.lock",timeout=ue.get('stage_timeout',1800)):
        project = prepare_worker(ue)
        worker_content = project.parent / "Content"
        if args.stage in ("geometry_first", "geometry_second"):
            from eye_crease_stages import prepare
            cfg = prepare(args.stage, output, cfg, worker_content)
        if args.stage == "geometry":
            # Only this generated run's scratch packages; never the target project.
            owned = within(worker_content / cfg["asset_directory"].removeprefix("/Game/"), worker_content)
            if owned.exists():
                shutil.rmtree(owned)
            for filename in ("geometry.json", "geometry_assets.json"):
                (output / filename).unlink(missing_ok=True)
        ready = output / "worker_ready.json"
        ready.unlink(missing_ok=True)
        env = os.environ.copy()
        env["MHP_WORKER_READY"] = str(ready)
        log = output / ("ue_" + args.stage + ".log")
        argv = [str(Path(ue["engine"]) / "Engine/Binaries/Win64/UnrealEditor-Cmd.exe"), str(project),
                "-d3d12", "-sm6", "-RenderOffscreen", "-Unattended", "-NoSplash", "-NoSound",
                "-NoLoadingScreen", "-NoAutoSave", "-NoLiveCoding", "-ResX=1024", "-ResY=1024", "-ForceRes",
                "-ExecutePythonScript=" + str(ROOT / "client/ue_bootstrap.py"), "-abslog=" + str(log)]
        if args.stage=='appearance_palette':
            argv=[arg for arg in argv if arg not in ('-d3d12','-sm6','-RenderOffscreen')]+['-NullRHI']
        proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        write(output / "managed_worker.json", {"pid": proc.pid, "project": str(project), "identity": process_identity(proc.pid)})
        try:
            deadline = time.monotonic() + ue.get("startup_timeout", 600)
            while not ready.exists():
                if proc.poll() is not None:
                    raise RuntimeError(f"UE worker exited {proc.returncode}; see {log}")
                if time.monotonic() > deadline:
                    raise TimeoutError("UE startup timed out; see " + str(log))
                time.sleep(1)
            with connect_editor(project.stem, ue["engine"], timeout=30) as remote:
                source = "import sys,json,unreal\n" + f"sys.path[:0]=[{str(IDENTITY)!r},{str(ROOT / 'client')!r}]\n" + \
                    "import ue_runtime,portrait_runtime,project_asset_report\n"
                if args.stage == "geometry":
                    source += "import creation_runtime\n" + f"creation_runtime.configure({cfg!r})\n"
                run_source(remote, source)
                if args.stage == 'body_inputs':
                    try:
                        run_source(remote,"import body_runtime\n"+f'body_runtime.prepare({str(output)!r})')
                        time.sleep(1)
                        run_source(remote,"body_runtime.bake('body_native')")
                        run_source(remote,'body_runtime.finish()')
                    finally:
                        run_source(remote,'body_runtime.restore()',echo=False)
                elif args.stage == 'appearance_palette':
                    run_source(remote,"import appearance_catalog\n"+f'appearance_catalog.export_palette({str(output)!r})')
                elif args.stage == "appearance_catalog":
                    run_source(remote, "import appearance_catalog\n" + f"appearance_catalog.prepare({str(output)!r})")
                    warmup=output/'.catalog_warmup.png';warmup.unlink(missing_ok=True)
                    run_source(remote,'portrait_runtime.request_render_textures()\nportrait_runtime.prepare_static_hair()\n'+
                        f'portrait_runtime.request_primary_warmup({str(warmup)!r})')
                    wait(remote,"json.loads(portrait_runtime.render_texture_status())['ready']",120,'Catalogue textures not ready')
                    deadline=time.monotonic()+120
                    while not warmup.exists():
                        if time.monotonic()>deadline:raise TimeoutError('Catalogue warmup timed out')
                        time.sleep(.3)
                    for index in range(1,10):
                        run_source(remote,f"appearance_catalog.pattern({index})")
                        time.sleep(1)
                        run_source(remote,f"portrait_runtime.capture_image('Iris{index:03d}')")
                elif args.stage in ("geometry_first", "geometry_second"):
                    from eye_crease_stages import execute
                    execute(args.stage, remote, output, cfg, worker_content, wait)
                elif args.stage == "geometry":
                    run_source(remote, "creation_runtime.import_assets()\ncreation_runtime.setup_scan_capture()")
                    wait(remote, "json.loads(unreal.IdentityPythonLibrary.get_texture_streaming_status([creation_runtime.asset('T_ScanAlbedo')]))['ready']",
                         120, "Scan texture loading timed out")
                    run_source(remote, f"creation_runtime.render_scan('identity_mesh_unlit',**{cfg['scan_camera']!r})\n"
                               "creation_runtime.prepare_identity()\ncreation_runtime.start_tracking()")
                    wait(remote, "not creation_runtime.STATE['identity'].is_frame_tracking_pipeline_processing() and creation_runtime.STATE['frame'].frame_contours_contain_active_data()",
                         240, "Native tracking timed out without active contours")
                    run_source(remote, "creation_runtime.export_landmarks()\ncreation_runtime.solve_identity()\n"
                               "creation_runtime.build_base_character()\n" +
                               f"ue_runtime.export_geometry({cfg!r},{str(output)!r})")
                    write(output / "geometry_assets.json", call_json(remote,
                        f"project_asset_report.describe([{read(output / 'geometry.json')['character']!r}])"))
                else:
                    run_source(remote, f"ue_runtime.apply_diffuse({cfg!r},{str(output)!r})")
                    run_source(remote,'portrait_runtime.frame_head_body_seam()',echo=False)
                    from render_character import render
                    render(remote, output, expected_hair=False)
                    for angle,label in ((45,'body_seam_left'),(-45,'body_seam_right')):
                        run_source(remote,f'import body_runtime\nbody_runtime.review_angle({angle})',echo=False)
                        time.sleep(.5)
                        run_source(remote,f'portrait_runtime.capture_image({label!r})',echo=False)
                    run_source(remote,'import body_runtime\n'+f'body_runtime.capture_applied({str(output)!r})',echo=False)
                    try:
                        run_source(remote,'body_runtime.review_angle(0)\nbody_runtime.review_underwear(True)',echo=False)
                        time.sleep(.5)
                        run_source(remote,"portrait_runtime.capture_image('body_skin_without_top_underwear')",echo=False)
                    finally:
                        run_source(remote,'body_runtime.review_underwear(False)',echo=False)
                    character = read(output / "geometry.json")["character"]
                    write(output / "final_assets.json", call_json(remote, f"project_asset_report.describe([{character!r}])"))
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

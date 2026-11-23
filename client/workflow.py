"""Host-side worker stages, geometry recovery and verified publication."""
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

from common import ROOT, read, sha, within
from eye_crease_contract import first_geometry_ready, second_geometry_matches


def log(message):
    print(time.strftime("[%H:%M:%S] ") + message, flush=True)


def ue_stage(stage, folder, cfg, attempt=0):
    engine_python = Path(cfg["ue"]["engine"]) / "Engine/Binaries/ThirdParty/Python3/Win64/python.exe"
    command = [str(engine_python), "-B", ROOT / "client/ue_stage.py", stage, "--job", folder]
    with (folder / (stage + "_host.log")).open("w", encoding="utf-8") as stream:
        try:
            result = subprocess.run([str(x) for x in command], stdout=stream, stderr=subprocess.STDOUT,
                                    timeout=cfg["ue"].get("stage_timeout", 1800))
        except subprocess.TimeoutExpired:
            # ue_stage normally owns/stops its worker. A parent timeout must stop
            # that exact worker too, without touching an interactive user editor.
            managed = folder / "managed_worker.json"
            if managed.exists():
                worker = read(managed)
                expected_project = ROOT / ".local/ue_worker/MHPWorker.uproject"
                from windows_process import identity as process_identity
                actual = process_identity(worker["pid"])
                if (Path(worker["project"]).resolve() == expected_project.resolve()
                        and actual and actual == worker.get("identity")):
                    subprocess.run(["taskkill", "/PID", str(worker["pid"]), "/T", "/F"], capture_output=True)
            raise TimeoutError(f"UE {stage} timed out. See {folder / (stage + '_host.log')}") from None
    if result.returncode:
        if attempt == 0:
            log(f"UE {stage} failed; retrying once in a fresh managed worker. Original diagnostics are retained.")
            for name in (stage + "_host.log", "ue_" + stage + ".log"):
                source = folder / name
                if source.exists():
                    shutil.copy2(source, source.with_name(source.stem + "_attempt1.log"))
            return ue_stage(stage, folder, cfg, attempt=1)
        raise RuntimeError(f"UE {stage} failed. See {folder / (stage + '_host.log')}")


def archive_geometry(folder):
    manifest = read(folder / "geometry_assets.json")
    content = ROOT / ".local/ue_worker/Content"
    bundle = folder / "geometry_assets.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative, digest in manifest["files"].items():
            source = within(content / relative, content)
            if sha(source) != digest:
                raise RuntimeError("Geometry asset changed: " + relative)
            archive.write(source, relative)
    return bundle


def apply_final_materials(folder,cfg,ssh,remote_job):
    from body_io import prepare,validate
    log('Generating body albedo from the final head/neck material seam...')
    prepare(folder,cfg,ssh,remote_job,ue_stage)
    ue_stage('diffuse',folder,cfg)
    validate(folder,cfg,ssh)


def local_geometry_ready(folder):
    manifest = folder / "geometry_assets.json"
    if not manifest.is_file() or not (folder / "geometry.json").is_file():
        return False
    content = ROOT / ".local/ue_worker/Content"
    return all((content / name).is_file() and sha(content / name) == digest
               for name, digest in read(manifest)["files"].items())


def restore_geometry(folder, remote_state, ssh):
    saved = remote_state.get("client_geometry")
    if not saved:
        return False
    for name in ("geometry.json", "geometry_assets.json", "metahuman_face.obj", "identity_alignment.json", "identity_solve.json"):
        ssh.download(saved[name], folder / name)
    bundle = ssh.download(saved["geometry_assets.zip"], folder / "geometry_assets.zip")
    content = ROOT / ".local/ue_worker/Content"
    content.mkdir(parents=True, exist_ok=True)
    expected = read(folder / "geometry_assets.json")["files"]
    with zipfile.ZipFile(bundle) as archive:
        if set(archive.namelist()) != set(expected):
            raise ValueError("Geometry recovery archive contains unexpected files")
        for name in archive.namelist():
            destination = within(content / name, content)
            destination.parent.mkdir(parents=True, exist_ok=True)
            data = archive.read(name)
            import hashlib
            if hashlib.sha256(data).hexdigest() != expected[name]:
                raise ValueError("Geometry recovery package checksum failed")
            destination.write_bytes(data)
    return True


def publish(folder, cfg):
    sys.path.insert(0, str(ROOT / "metahuman_identity"))
    import pipeline_io as io
    io.ENGINE = Path(cfg["ue"]["engine"])
    io.WORKER_CONTENT = ROOT / ".local/ue_worker/Content"
    project = Path(cfg["ue"]["project"])
    manifest = read(folder / "final_assets.json")
    character = read(folder / "geometry.json")["character"]
    files = io.publish(str(project), manifest, folder)
    # Independent process reads disk, not the preview's Python memory.
    reloaded = io.inspect_project(str(project), [character], folder)
    if 'eye_crease' in (geometry := read(folder / 'geometry.json')):
        actual = reloaded['characters'][character].get('eye_crease_validation', {})
        if not actual.get('passed') or any(actual.get(key) != geometry['eye_crease'][key]
                    for key in ('reference_sha256','annotation_sha256','second_mesh_sha256')):
            raise RuntimeError('Published character differs from verified second solve')
    if not reloaded.get("passed"):
        raise RuntimeError("Target-project independent reload failed")
    # An open editor discovers the new packages without a restart. This step
    # does not alter its map, camera, unsaved assets, or existing characters.
    from ue_remote import connect_editor, run_source
    refreshed = False
    try:
        with connect_editor(project.stem, str(io.ENGINE), timeout=5) as remote:
            run_source(remote, "import unreal\n" +
                f"assert unreal.Paths.convert_relative_path_to_full(unreal.Paths.get_project_file_path()).replace('\\\\','/').lower()=={project.as_posix().lower()!r}\n" +
                "unreal.AssetRegistryHelpers.get_asset_registry().scan_paths_synchronous(['/Game/Personalized'],True)\n" +
                f"assert unreal.load_asset({character!r}) is not None\n")
            refreshed = True
    except RuntimeError as exc:
        log("Saved assets verified; open-editor refresh unavailable: " + str(exc))
    return {"character": character, "project": str(project), "published_files": files,
            'geometry_diagnostics':{'directory':str(folder/'logs/geometry'),
                'alignment':read(folder/'logs/geometry/solved_alignment.json')} if (folder/'logs/geometry/solved_alignment.json').is_file() else None,
            'body_texture':read(folder/'body_texture.json') if (folder/'body_texture.json').is_file() else None,
            "saved_reload_passed": True, "open_editor_refreshed": refreshed,
            "material_maps": ["diffuse"], "visual_review_checked": False}

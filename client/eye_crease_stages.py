"""Optional two-pass Identity worker. Caller holds the UE worker lock throughout."""

import shutil
import zipfile

from common import read, sha, within, write
import eye_crease_contract as contract
from ue_remote import call_json, run_source


def prepare(stage, folder, cfg, content):
    first = contract.first_dir(folder)
    owned = within(content / cfg["asset_directory"].removeprefix("/Game/"), content)
    if stage == "geometry_first":
        contract.source_hashes(folder)
        first.mkdir(parents=True, exist_ok=True)
        for name in (*contract.FIRST_FILES, "reference.json"):
            (first / name).unlink(missing_ok=True)
        if owned.exists():
            shutil.rmtree(owned)
        return {**cfg, "output_directory": str(first)}
    if not contract.first_geometry_ready(folder):
        raise ValueError("Cannot start second solve without verified first archive")
    contract.verify_annotation(folder)
    # Restore before starting Unreal: no already-loaded packages, no retracking, retry isolation.
    manifest = read(first / "geometry_assets.json")["files"]
    with zipfile.ZipFile(first / "geometry_assets.zip") as archive:
        if sorted(archive.namelist()) != sorted(manifest):
            raise ValueError("First native archive has unexpected packages")
        for name in manifest:
            within(content / name, owned)
        if owned.exists():
            shutil.rmtree(owned)
        for name, digest in manifest.items():
            path = within(content / name, owned)
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if sha(path) != digest:
                raise ValueError("First package checksum failed: " + name)
    for name in (
        "geometry.json",
        "geometry_assets.json",
        "identity_solve.json",
        "eye_crease_applied.json",
    ):
        (folder / name).unlink(missing_ok=True)
    return cfg


def execute(stage, remote, folder, cfg, content, wait):
    from workflow import archive_geometry

    first = contract.first_dir(folder)
    is_first = stage == "geometry_first"
    out = first if is_first else folder
    run_source(
        remote,
        "import creation_runtime as cr\n" + f"cr.configure({cfg!r}, resume={not is_first!r})",
    )
    if is_first:
        run_source(remote, "cr.import_assets()\ncr.setup_scan_capture()")
        wait(
            remote,
            "json.loads(unreal.IdentityPythonLibrary.get_texture_streaming_status([cr.asset('T_ScanAlbedo')]))['ready']",
            120,
            "Scan texture loading timed out",
        )
        run_source(
            remote,
            f"cr.render_scan('identity_mesh_unlit',**{cfg['scan_camera']!r})\ncr.prepare_identity()\ncr.start_tracking()",
        )
        wait(
            remote,
            "not cr.STATE['identity'].is_frame_tracking_pipeline_processing() and cr.STATE['frame'].frame_contours_contain_active_data()",
            240,
            "Native tracking did not produce active contours",
        )
    else:
        run_source(
            remote,
            "cr.load_existing_identity()\nimport eye_crease_runtime\n"
            + f"eye_crease_runtime.apply(cr,{str(folder / 'eye_crease/curves.json')!r},{str(first)!r})",
        )
        for name in ("identity_mesh_unlit.json", "identity_mesh_unlit.png"):
            shutil.copy2(first / name, folder / name)
    # Exactly one native conform per worker invocation. Export the landmarks *after* solve.
    run_source(
        remote,
        "cr.solve_identity()\ncr.export_landmarks()\ncr.build_base_character()\n"
        + f"ue_runtime.export_geometry({cfg!r},{str(out)!r})",
    )
    character = read(out / "geometry.json")["character"]
    identity = cfg["asset_directory"] + "/" + cfg["identity_name"]
    if not is_first:
        contract.record_second(folder)
        run_source(remote, "eye_crease_runtime.stamp_character(cr)")
    assets = call_json(remote, f"project_asset_report.describe({[character, identity]!r})")
    if is_first:
        ids = call_json(
            remote, "json.loads(unreal.IdentityPythonLibrary.get_eye_landmark_vertex_ids_json())"
        )
        contract.solved_lids(out, ids)
        # Character dependency closure alone omits the Identity and its scan/rig packages.
        owned = within(content / cfg["asset_directory"].removeprefix("/Game/"), content)
        for path in owned.rglob("*"):
            if path.is_file():
                assets["files"][path.relative_to(content).as_posix()] = sha(path)
        write(out / "geometry_assets.json", assets)
        archive_geometry(out)
        contract.write_reference(folder)
    else:
        write(out / "geometry_assets.json", assets)

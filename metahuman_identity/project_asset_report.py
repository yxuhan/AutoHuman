"""UE-only dependency manifest and read-only saved-asset validation."""
import hashlib
import json
from pathlib import Path
import sys
import unreal

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import character_common as common


def describe(asset_paths, validate_contract=True):
    registry = unreal.AssetRegistryHelpers.get_asset_registry()
    options = unreal.AssetRegistryDependencyOptions(include_hard_package_references=True, include_soft_package_references=True)
    packages, characters, identities = set(), {}, {}
    pending = list(asset_paths)
    while pending:
        path = pending.pop().split(".")[0]
        if path in packages or not path.startswith("/Game/"):
            continue
        obj = unreal.load_asset(path)
        if obj is None:
            raise RuntimeError("Cannot load dependency: " + path)
        packages.add(path)
        pending.extend(str(x) for x in registry.get_dependencies(path, options))
        if isinstance(obj, unreal.MetaHumanCharacter):
            subsystem = common.edit(obj)
            actual = {"preserved": common.preserved_snapshot(obj, subsystem),
                      "iris": common.iris_values(obj), "selections": common.selections(obj)}
            text = unreal.EditorAssetLibrary.get_metadata_tag(obj, common.CONTRACT_TAG)
            contract = json.loads(text) if text else None
            if contract and validate_contract:
                for key in actual:
                    expected = contract[key]
                    if key == "preserved":
                        # Older saved contracts contain the retired geometry fingerprint.
                        expected = {k: v for k, v in expected.items() if k != "geometry"}
                    if actual[key] != expected:
                        raise RuntimeError("Saved character differs from contract: " + key)
                if contract["stage"] == "diffuse":
                    if contract.get('body_skin'):
                        actual['body_skin_validation']=common.verify_body_skin(obj,contract['body_skin'])
                    if contract.get('appearance'):
                        expected=contract['appearance']
                        actual_appearance={'skin_uv':[float(obj.skin_settings.skin.u),float(obj.skin_settings.skin.v)],
                                           'iris':common.iris_catalog_values(obj),'iris_status':expected['iris_status'],
                                           'eyes_settings':obj.eyes_settings.export_text()}
                        if actual_appearance!=expected:raise RuntimeError('Saved VLM appearance differs from contract')
                        actual['appearance_validation']={'passed':True,**actual_appearance}
                    actual["geometry_validation"] = common.verify_face_geometry(obj, subsystem, contract["face_geometry"])
                    if common.basecolor(obj) is None:
                        raise RuntimeError("Saved character is missing its diffuse override")
                if contract["stage"] == "sculpt":
                    actual["geometry_validation"] = common.verify_face_geometry(obj, subsystem, contract["face_geometry"])
                    if obj.eyes_settings.export_text() != contract["eyes_settings_preserved"]:
                        raise RuntimeError("Saved sculpt changed eye settings")
                    if "groom_colors_preserved" in contract:
                        subsystem.assemble_for_preview(obj)
                        if common.groom_colors(obj, subsystem) != contract["groom_colors_preserved"]:
                            raise RuntimeError("Saved sculpt changed Groom material parameters")
                if contract["stage"] == "create" and actual["selections"].get("Hair"):
                    raise RuntimeError("Saved base character contains Hair")
            crease = unreal.EditorAssetLibrary.get_metadata_tag(obj, 'AutoHumanEyeCreaseV1')
            if crease and validate_contract:
                crease = json.loads(crease)
                actual['eye_crease_validation'] = {**common.verify_face_geometry(obj, subsystem, crease.pop('face_geometry')), **crease}
            characters[path] = {**actual, "contract": contract, "validated": True,
                                "contract_checked": bool(contract and validate_contract)}
        elif isinstance(obj, unreal.MetaHumanIdentity):
            face = obj.find_part_of_class(unreal.MetaHumanIdentityFace)
            pose = face.find_pose_by_type(unreal.IdentityPoseType.NEUTRAL)
            valid = bool(face.get_editor_property("is_conformed") and face.is_conformal_rig_valid()
                         and pose.promoted_frames[0].frame_contours_contain_active_data())
            if not valid:
                raise RuntimeError("Saved Identity is not solved or lacks active contours")
            identities[path] = {"conformed": True, "rig_valid": True, "active_landmarks": True}
    content = Path(unreal.Paths.project_content_dir()).resolve()
    files = {}
    for package in sorted(packages):
        relative = package.removeprefix("/Game/")
        for extension in (".uasset", ".uexp", ".ubulk"):
            filename = relative + extension
            path = content / filename
            if not path.exists():
                if extension == ".uasset":
                    raise FileNotFoundError(path)
                continue
            files[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"passed": True, "project": unreal.Paths.get_project_file_path(),
            "characters": characters, "identities": identities, "files": files}


if __name__ == "__main__":
    _, _, params = unreal.SystemLibrary.parse_command_line(unreal.SystemLibrary.get_command_line())
    params = {str(k).lower(): str(v) for k, v in params.items()}
    request = json.loads(Path(params["pipelinerequest"]).read_text(encoding="utf-8"))
    result = describe(request["assets"], request.get("validate_contract", True))
    Path(request["report"]).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("SAVED_ASSET_VALIDATION_PASSED")

"""UE-side geometry/diffuse operations, reusing the tested Identity implementation."""
import hashlib
import json
from pathlib import Path
import unreal
import character_common as common
import creation_runtime as creation
from mesh_coordinates import annotate_identity_coordinates


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def export_geometry(config, output):
    output = Path(output)
    character = creation.asset(config["character_name"])
    subsystem = common.edit(character)
    geometry = common.face_geometry(character, subsystem)
    mesh = output / "metahuman_face.obj"
    result = json.loads(unreal.IdentityPythonLibrary.export_character_face_obj(character, str(mesh), 0))
    if "error" in result:
        raise RuntimeError(result["error"])
    anchors = json.loads(unreal.IdentityPythonLibrary.get_identity_alignment_json(creation.STATE["face"], character))
    if "error" in anchors:
        raise RuntimeError(anchors["error"])
    imported = json.loads(unreal.IdentityPythonLibrary.get_static_mesh_positions_json(creation.STATE["mesh"]))
    if "error" in imported:
        raise RuntimeError(imported["error"])
    annotate_identity_coordinates(anchors, config["inputs"]["mesh"], imported["positions"])
    write(output / "identity_alignment.json", anchors)
    write(output / "geometry.json", {
        "character": character.get_path_name().split(".")[0], "face_geometry": geometry,
        "mesh": {**result, "path": str(mesh), "sha256": hashlib.sha256(mesh.read_bytes()).hexdigest()},
        "source_mesh_sha256": hashlib.sha256(Path(config["inputs"]["mesh"]).read_bytes()).hexdigest(),
    })


def apply_diffuse(config, output):
    output = Path(output)
    geometry = json.loads((output / "geometry.json").read_text())
    character = unreal.load_asset(geometry["character"])
    subsystem = common.edit(character)
    common.verify_face_geometry(character, subsystem, geometry["face_geometry"])
    appearance_path=output/'appearance.json'
    appearance=None
    body_skin=None
    if appearance_path.is_file():
        selection=json.loads(appearance_path.read_text())
        appearance=common.apply_appearance_selection(character,subsystem,selection)
        common.verify_face_geometry(character,subsystem,geometry['face_geometry'])
    body_report=json.loads((output/'body_texture.json').read_text())
    if not body_report['seam_validation_passed'] or body_report['head_diffuse_sha256']!=hashlib.sha256((output/'diffuse.png').read_bytes()).hexdigest():
        raise RuntimeError('Body texture does not match the current final head diffuse')
    body_texture=import_diffuse(config,output,filename='body_diffuse.png',name='T_BodyDiffuse')
    body_skin={'method':body_report['method'],'texture':body_texture.get_path_name(),'slots':body_report['slots'],
               'head_diffuse_sha256':body_report['head_diffuse_sha256'],'body_diffuse_sha256':body_report['output_sha256'],
               'seam_validation':body_report['seam_after']}
    unreal.EditorAssetLibrary.set_metadata_tag(body_texture,'MHP_BodyTextureContract',json.dumps(body_skin))
    if not unreal.EditorAssetLibrary.save_loaded_asset(body_texture,only_if_is_dirty=False):raise RuntimeError('Body albedo save failed')
    previous = common.preserved_snapshot(character, subsystem)
    iris = common.iris_values(character)
    original_overrides = character.skin_settings.texture_material_overrides.texture_overrides
    other_maps = {str(k): v.get_path_name() if v else None for k, v in original_overrides.face.items()
                  if k != unreal.FaceTextureType.BASECOLOR}
    texture = import_diffuse(config, output)
    character.modify()
    skin = character.skin_settings
    overrides = skin.texture_material_overrides
    overrides.enable_texture_overrides = True
    textures = overrides.texture_overrides
    face = dict(textures.face)
    face[unreal.FaceTextureType.BASECOLOR] = texture
    textures.face = face
    if body_skin:
        body=dict(textures.body)
        # Chest uses the head's UV layout; a body UV atlas must never be put in that slot.
        for stale in (unreal.BodyTextureType.CHEST_BASECOLOR,unreal.BodyTextureType.BODY_UNDERWEAR_BASECOLOR):
            old=body.get(stale)
            if old and (old.get_path_name()==body_texture.get_path_name() or unreal.EditorAssetLibrary.get_metadata_tag(old,'MHP_SkinRGB')):
                body.pop(stale)
        for slot in body_skin['slots']:
            body[getattr(unreal.BodyTextureType,slot)]=body_texture
        textures.body=body
    overrides.texture_overrides = textures
    skin.texture_material_overrides = overrides
    subsystem.commit_skin_settings(character, skin)
    common.verify_face_geometry(character, subsystem, geometry["face_geometry"])
    actual = common.preserved_snapshot(character, subsystem)
    if {k: v for k, v in previous.items() if k != "skin"} != {k: v for k, v in actual.items() if k != "skin"}:
        raise RuntimeError("Diffuse application changed non-skin character properties")
    current_maps = {str(k): v.get_path_name() if v else None
                    for k, v in character.skin_settings.texture_material_overrides.texture_overrides.face.items()
                    if k != unreal.FaceTextureType.BASECOLOR}
    if current_maps != other_maps or common.iris_values(character) != iris:
        raise RuntimeError("Diffuse application changed other maps or eyes")
    if body_skin:common.verify_body_skin(character,body_skin)
    contract = common.save_contract(character, subsystem, "diffuse", {
        "face_geometry": geometry["face_geometry"], "material_maps": ["diffuse"],
        "diffuse_sha256": hashlib.sha256((output / "diffuse.png").read_bytes()).hexdigest(),
        "transfer_target_sha256": geometry["mesh"]["sha256"],
        'appearance':appearance,
        'body_skin':body_skin,
    })
    import portrait_runtime
    portrait_runtime.prepare(character, output, expected_hair=False)
    write(output / "diffuse_applied.json", {"character": geometry["character"], "contract": contract})


def import_diffuse(config, output, filename='diffuse.png', name='T_FaceDiffuse'):
    """Replace only the owned texture; existing characters keep the same reference."""
    task = unreal.AssetImportTask()
    task.filename = str(output / filename)
    task.destination_path = config["asset_directory"]
    task.destination_name = name
    task.automated = True
    task.save = True
    task.replace_existing = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    texture = unreal.load_asset(config["asset_directory"] + "/" + name)
    if not isinstance(texture, unreal.Texture2D):
        raise RuntimeError("Diffuse import did not produce a Texture2D")
    if name=='T_BodyDiffuse':
        # Avoid compression introducing fresh colour errors at the matched seam.
        texture.set_editor_property('compression_settings',unreal.TextureCompressionSettings.TC_EDITOR_ICON)
    texture.set_editor_property("srgb", True)
    texture.set_editor_property("never_stream", True)
    if not unreal.EditorAssetLibrary.save_loaded_asset(texture, only_if_is_dirty=False):
        raise RuntimeError("Diffuse texture save failed")
    return texture

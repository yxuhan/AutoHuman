"""Apply the six-channel solver's tangent normal in the AutoHuman UE worker."""

import hashlib
import json
import unreal

import character_common as common


def apply_normal(character, subsystem, output):
    config = json.loads((output / "ue_config.json").read_text(encoding="utf-8"))
    geometry = json.loads((output / "geometry.json").read_text(encoding="utf-8"))
    source = output / "normal_OpenGL.png"
    material = json.loads((output / "materials.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != material["normal"]["sha256"]:
        raise ValueError("Normal texture differs from the completed native atlas")

    task = unreal.AssetImportTask()
    task.filename = str(source)
    task.destination_path = config["asset_directory"]
    task.destination_name = "T_FaceNormal"
    task.automated = True
    task.replace_existing = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    texture = unreal.load_asset(config["asset_directory"] + "/T_FaceNormal")
    if not isinstance(texture, unreal.Texture2D):
        raise RuntimeError("Normal import did not produce a Texture2D")
    texture.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_NORMALMAP)
    texture.set_editor_property("srgb", False)
    texture.set_editor_property("flip_green_channel", True)
    texture.set_editor_property("never_stream", True)
    if not unreal.EditorAssetLibrary.save_loaded_asset(texture, only_if_is_dirty=False):
        raise RuntimeError("Normal texture save failed")

    diffuse = common.basecolor(character)
    if diffuse is None:
        raise RuntimeError("Apply the diffuse and body maps before the tangent normal")
    iris = common.iris_values(character)
    character.modify()
    skin = character.skin_settings
    overrides = skin.texture_material_overrides
    textures = overrides.texture_overrides
    maps = dict(textures.face)
    maps[unreal.FaceTextureType.NORMAL] = texture
    textures.face = maps
    overrides.texture_overrides = textures
    skin.texture_material_overrides = overrides
    subsystem.commit_skin_settings(character, skin)
    actual = character.skin_settings.texture_material_overrides.texture_overrides.face[
        unreal.FaceTextureType.NORMAL
    ]
    if actual.get_path_name() != texture.get_path_name():
        raise RuntimeError("Character did not retain the tangent-normal override")
    common.verify_face_geometry(character, subsystem, geometry["face_geometry"])
    receipt = json.loads((output / "diffuse_applied.json").read_text())["contract"]
    if common.basecolor(character) != diffuse or common.iris_values(character) != iris:
        raise RuntimeError("Normal import changed the diffuse or iris")
    common.verify_body_skin(character, receipt["body_skin"])
    keys = ("face_geometry", "diffuse_sha256", "transfer_target_sha256", "appearance", "body_skin")
    common.save_contract(
        character,
        subsystem,
        "diffuse",
        {
            **{key: receipt[key] for key in keys},
            "material_maps": ["diffuse", "normal"],
            "normal": {
                "asset": texture.get_path_name(),
                "sha256": digest,
                "source_convention": "OpenGL +Y",
                "flip_green_channel": True,
            },
        },
    )

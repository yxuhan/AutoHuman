"""UE-only, versioned engine palette and real iris-pattern preview export."""
import json
from pathlib import Path
import unreal
import character_common as common
import portrait_runtime


def export_palette(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    palette=json.loads(unreal.IdentityPythonLibrary.get_appearance_palette_json())
    if 'error' in palette:raise RuntimeError(palette['error'])
    palette.update(version=3,engine_version=unreal.SystemLibrary.get_engine_version(),patterns=[f'Iris{i:03d}' for i in range(1,10)])
    (out/'catalog.json').write_text(json.dumps(palette,indent=2))


def prepare(output):
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    path = '/Game/MHP_AppearanceCatalog/Reference'
    character = unreal.load_asset(path)
    if character is None:
        character = unreal.AssetToolsHelpers.get_asset_tools().create_asset('Reference', '/Game/MHP_AppearanceCatalog',
            unreal.MetaHumanCharacter, unreal.MetaHumanCharacterFactoryNew())
    character.preview_material_type=unreal.MetaHumanCharacterSkinPreviewMaterial.EDITABLE
    subsystem = common.edit(character)
    collection = subsystem.get_preview_collection(character)
    collection.default_instance.set_single_slot_selection('Hair', unreal.MetaHumanPaletteItemKey())
    subsystem.on_edit_preview_collection(character)
    unreal.EditorAssetLibrary.save_loaded_asset(character, only_if_is_dirty=False)
    export_palette(out)
    portrait_runtime.prepare(character,out,expected_hair=False)


def pattern(index):
    s = portrait_runtime.STATE; character=s['character']; subsystem=s['subsystem']
    eyes=character.eyes_settings
    for side in ('eye_left','eye_right'):
        eye=getattr(eyes,side); iris=eye.iris
        iris.pattern=getattr(unreal.MetaHumanCharacterEyesIrisPattern,f'IRIS{index:03d}')
        iris.primary_color_u=.12; iris.primary_color_v=.45
        iris.secondary_color_u=.12; iris.secondary_color_v=.45
        eye.iris=iris; setattr(eyes,side,eye)
    subsystem.commit_eyes_settings(character,eyes)
    face=next(c for c in s['actor'].get_components_by_class(unreal.SkinnedMeshComponent) if c.get_name()=='Face')
    origin,extent,_=unreal.SystemLibrary.get_component_bounds(face)
    target=unreal.Vector(3.2,0,origin.z+extent.z-12.5)
    camera=unreal.Vector(target.x,25,target.z)
    s['capture_actor'].set_actor_location(camera,False,True)
    s['capture_actor'].set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(camera,target),False)
    s['capture'].fov_angle=18

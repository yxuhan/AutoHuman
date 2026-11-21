"""UE-side phases; host yields frames after every material setting change."""
import json
from pathlib import Path
import unreal
import character_common as common

STATE={}

def checked(value):
    value=json.loads(value)
    if 'error' in value:raise RuntimeError(value['error'])
    return value

def prepare(folder):
    folder=Path(folder);out=folder/'body_inputs';out.mkdir(exist_ok=True)
    geometry=json.loads((folder/'geometry.json').read_text())
    character=unreal.load_asset(geometry['character']);subsystem=common.edit(character)
    if (folder/'appearance.json').is_file():
        common.apply_appearance_selection(character,subsystem,json.loads((folder/'appearance.json').read_text()))
    STATE.update(folder=folder,out=out,character=character,subsystem=subsystem,geometry=geometry,
                 original=character.skin_settings.export_text(),report={})
    settings=character.skin_settings;overrides=settings.texture_material_overrides
    overrides.enable_texture_overrides=False;settings.texture_material_overrides=overrides
    subsystem.commit_skin_settings(character,settings)
    actor=subsystem.spawn_meta_human_actor(character,keep_transient=True)
    subsystem.assemble_for_preview(character)
    STATE['actor']=actor
    STATE['body']=next(c for c in actor.get_components_by_class(unreal.SkinnedMeshComponent) if c.get_name()=='Body')
    STATE['report'].update(body_mesh=checked(unreal.IdentityPythonLibrary.export_character_body_obj(character,str(out/'body.obj'),0)),
                          face_mesh=checked(unreal.IdentityPythonLibrary.export_character_face_obj(character,str(out/'head.obj'),0)))

def bake(name):
    s=STATE
    material=s['body'].get_material(0)
    if not isinstance(material,unreal.MaterialInstanceDynamic):raise RuntimeError('Expected transient body preview material')
    # Change only the transient MID, avoiding a subsystem rebuild/new shader
    # permutation between captures. Saved wardrobe settings remain untouched.
    material.set_scalar_parameter_value('Show Top Underwear',0)
    if abs(material.get_scalar_parameter_value('Show Top Underwear'))>1e-6:raise RuntimeError('Cannot disable top underwear in the transient capture')
    result=checked(unreal.IdentityPythonLibrary.bake_base_color(material,str(s['out']/(name+'.png')),s['character'],True,2048))
    if result.get('colored_foreground_pixels',0)<.02*result['foreground_pixels']:
        raise RuntimeError('Native body material is monochrome: refuse default checker/fallback capture')
    s['report'][name]=result
    s['report']['native_top_underwear_disabled']=True

def finish():
    s=STATE
    mask=unreal.load_asset('/MetaHumanCharacter/Textures/Shared/1K/T_Underwear_M')
    task=unreal.AssetExportTask();task.object=mask;task.filename=str(s['out']/'underwear_mask.png')
    task.automated=True;task.prompt=False;task.replace_identical=True;task.exporter=unreal.TextureExporterPNG()
    if not unreal.Exporter.run_asset_export_task(task):raise RuntimeError('Cannot export native underwear mask')
    s['report']['underwear_mask']=mask.get_path_name()
    s['report']['show_top_underwear']=bool(s['character'].skin_settings.skin.show_top_underwear)
    common.verify_face_geometry(s['character'],s['subsystem'],s['geometry']['face_geometry'])
    s['report']['head_target']='Final personalized head diffuse sampled directly in native head UVs'
    (s['out']/'export.json').write_text(json.dumps(s['report'],indent=2))

def restore():
    if not STATE:return
    s=STATE;settings=unreal.MetaHumanCharacterSkinSettings();settings.import_text(s['original'])
    s['subsystem'].commit_skin_settings(s['character'],settings)


def capture_applied(folder):
    import portrait_runtime
    s=portrait_runtime.STATE
    component=next(c for c in s['actor'].get_components_by_class(unreal.SkinnedMeshComponent) if c.get_name()=='Body')
    checked(unreal.IdentityPythonLibrary.bake_base_color(component.get_material(0),
        str(Path(folder)/'body_applied_basecolor.png'),s['character'],True,2048))


def review_underwear(hide):
    """Read-only diagnostic: expose underlying skin, then restore every MID."""
    import portrait_runtime
    if hide:
        values=[]
        for c in portrait_runtime.STATE['actor'].get_components_by_class(unreal.SkinnedMeshComponent):
            for m in c.get_materials():
                if isinstance(m,unreal.MaterialInstanceDynamic) and 'Show Top Underwear' in map(str,unreal.MaterialEditingLibrary.get_scalar_parameter_names(m)):
                    values.append((m,m.get_scalar_parameter_value('Show Top Underwear')))
                    m.set_scalar_parameter_value('Show Top Underwear',0)
        STATE['review_underwear']=values
    else:
        for m,value in STATE.pop('review_underwear',[]):m.set_scalar_parameter_value('Show Top Underwear',value)


def review_angle(angle):
    import math
    import portrait_runtime
    s=portrait_runtime.STATE
    face=next(c for c in s['actor'].get_components_by_class(unreal.SkinnedMeshComponent) if c.get_name()=='Face')
    origin,extent,_=unreal.SystemLibrary.get_component_bounds(face)
    target=unreal.Vector(0,0,origin.z+extent.z-23)
    theta=math.radians(angle);camera=unreal.Vector(110*math.sin(theta),110*math.cos(theta),target.z)
    s['capture_actor'].set_actor_location(camera,False,True)
    s['capture_actor'].set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(camera,target),False)
    s['capture'].fov_angle=32

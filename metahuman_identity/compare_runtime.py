"""Calibrated, unlit GBuffer BaseColor captures of the saved MetaHuman."""
import json
from pathlib import Path
import unreal
import character_common as common
import portrait_runtime

STATE = {}


def prepare(character_path, output, expected_geometry):
    character = unreal.load_asset(character_path)
    subsystem = common.edit(character)
    common.verify_face_geometry(character, subsystem, expected_geometry)
    portrait_runtime.prepare(character, output, expected_hair=False)
    s = portrait_runtime.STATE
    # A user may have styled the saved character after publication. Hair is
    # excluded from this diffuse/geometry comparison only on the transient actor.
    for component in s['actor'].get_components_by_class(unreal.GroomComponent):
        if component.get_name() == 'Hair':
            component.set_visibility(False, True)
    for component in s['actor'].get_components_by_class(unreal.SkinnedMeshComponent):
        component.set_forced_lod(1)
    face = next(c for c in s['actor'].get_components_by_class(unreal.SkinnedMeshComponent) if c.get_name() == 'Face')
    STATE.update(output=Path(output), character=character, subsystem=subsystem,
                 geometry=expected_geometry, mesh_to_world=face.get_world_transform())


def setup_camera(view):
    s = portrait_runtime.STATE
    capture = s['capture']
    camera = view['camera_ue']
    transform = STATE['mesh_to_world']
    position = unreal.MathLibrary.transform_location(transform, unreal.Vector(*camera['position_cm']))
    axes = [unreal.MathLibrary.transform_direction(transform, unreal.Vector(*camera[k]))
            for k in ('forward', 'right', 'up')]
    s['capture_actor'].set_actor_location(position, False, True)
    s['capture_actor'].set_actor_rotation(unreal.MathLibrary.make_rotation_from_axes(*axes), False)
    capture.set_editor_property('show_flag_settings', [
        unreal.EngineShowFlagsSetting(show_flag_name=name, enabled=False)
        for name in ('Atmosphere','Fog','Bloom','MotionBlur','TemporalAA','Tonemapper')])
    capture.clear_hidden_components()
    for actor in unreal.GameplayStatics.get_all_actors_of_class(s['world'], unreal.Actor):
        if actor != s['actor']:
            capture.hide_actor_components(actor, True)
    for component in s['actor'].get_components_by_class(unreal.GroomComponent):
        if component.get_name() == 'Hair':capture.hide_component(component)
    k = view['intrinsics']
    if not unreal.IdentityPythonLibrary.configure_compare_capture(capture, view['width'], view['height'],
            k['fx'], k['fy'], k['cx'], k['cy']):
        raise RuntimeError('Invalid compare camera intrinsics')
    # No asset or material mutation: the renderer reads its BaseColor GBuffer.
    return {'position_cm':list(position.to_tuple()),
            'rotation_degrees':list(s['capture_actor'].get_actor_rotation().to_tuple()),
            'actual_forward':list(s['capture_actor'].get_actor_forward_vector().to_tuple()),
            'face_bounds':str(unreal.SystemLibrary.get_component_bounds(next(c for c in s['actor'].get_components_by_class(unreal.SkinnedMeshComponent) if c.get_name()=='Face'))),
            'component_transform':str(transform)}


def capture(view):
    path = STATE['output'] / 'renders' / (view['name'] + '.png')
    report = json.loads(unreal.IdentityPythonLibrary.export_base_color_png(portrait_runtime.STATE['capture'], str(path)))
    if 'error' in report:
        raise RuntimeError(report['error'])
    common.verify_face_geometry(STATE['character'], STATE['subsystem'], STATE['geometry'])
    return report

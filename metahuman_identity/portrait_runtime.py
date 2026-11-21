"""Shared UE-only rendering; no scan import or appearance selection."""
import json
from pathlib import Path
import unreal
import character_common as common

STATE = {}
OUTPUT = None

def prepare(character, output, expected_hair, render_config=None):
    global STATE, OUTPUT
    subsystem = common.edit(character)
    fingerprint = common.geometry_fingerprint(character, subsystem)
    # Save first, then register the final preview once. No asset writes follow.
    subsystem.remove_object_to_edit(character)
    if not subsystem.try_add_object_to_edit(character):
        raise RuntimeError("Cannot register final preview")
    actor = subsystem.spawn_meta_human_actor(character, keep_transient=True)
    subsystem.assemble_for_preview(character)
    if common.geometry_fingerprint(character, subsystem) != fingerprint:
        raise RuntimeError("Preview rebuild changed the character geometry")
    OUTPUT = Path(output)
    STATE = {"actor": actor, "character": character, "subsystem": subsystem,
             "basecolor": common.basecolor(character), "expected_hair": expected_hair,
             "config": {"render": render_config or {"fov_degrees": 24}}}
    import studio
    studio.setup()


def cpu_wardrobe_ready():
    hair = [c for c in STATE["actor"].get_components_by_class(unreal.GroomComponent)
            if c.get_name() == "Hair" and c.get_editor_property("groom_asset") is not None]
    if not STATE["expected_hair"]:
        if common.selections(STATE["character"]).get("Hair") or hair:
            raise RuntimeError("Base character unexpectedly contains head Hair")
        return True
    return bool(hair) and all(c.get_editor_property("binding_asset") is not None
        and unreal.SystemLibrary.get_component_bounds(c)[2] > 0 for c in hair)


def frame_head_body_seam():
    """Include the actual lower chest seam in material repair validation portraits."""
    s=STATE
    face=next(c for c in s['actor'].get_components_by_class(unreal.SkinnedMeshComponent) if c.get_name()=='Face')
    origin,extent,_=unreal.SystemLibrary.get_component_bounds(face)
    target=unreal.Vector(0,0,origin.z+extent.z-23)
    camera=unreal.Vector(0,110,target.z)
    s['capture_actor'].set_actor_location(camera,False,True)
    s['capture_actor'].set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(camera,target),False)
    s['capture'].fov_angle=32

def refresh_capture_components():
    s = STATE
    capture = s["capture"]
    capture.set_editor_property("primitive_render_mode", unreal.SceneCapturePrimitiveRenderMode.PRM_RENDER_SCENE_PRIMITIVES)
    capture.clear_hidden_components()
    for actor in unreal.GameplayStatics.get_all_actors_of_class(s["world"], unreal.Actor):
        if actor not in (s["actor"], s.get("backdrop")):
            capture.hide_actor_components(actor, True)

def request_primary_warmup(filename):
    """Groom needs main-view updates; this frame renders in a hidden worker."""
    s = STATE
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    if not unreal.SystemLibrary.is_valid(s.get("camera_actor")):
        s["camera_actor"] = actors.spawn_actor_from_class(
            unreal.CameraActor, s["capture_actor"].get_actor_location(), transient=True)
    camera = s["camera_actor"]
    camera.set_actor_location(s["capture_actor"].get_actor_location(), False, True)
    camera.set_actor_rotation(s["capture_actor"].get_actor_rotation(), False)
    component = camera.get_component_by_class(unreal.CameraComponent)
    # Keep the proven close main view for Groom initialization. The final
    # SceneCapture may use a wider composition for voluminous hairstyles.
    component.set_editor_property("field_of_view", 24.0)
    component.set_editor_property("aspect_ratio", 1.0)
    component.set_editor_property("constrain_aspect_ratio", False)
    component.set_editor_property("post_process_blend_weight", 1.0)
    component.set_editor_property("post_process_settings", s["capture"].get_editor_property("post_process_settings"))
    keep = [s["actor"], s["backdrop"], s["post_process_volume"], camera] + s["lighting_actors"]
    for actor in unreal.GameplayStatics.get_all_actors_of_class(s["world"], unreal.Actor):
        actor.set_actor_hidden_in_game(actor not in keep)
    editor = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    key = editor.get_active_viewport_config_key()
    if str(key) == "None":
        raise RuntimeError("The offscreen worker has no main rendering viewport")
    editor.set_level_viewport_camera_info(camera.get_actor_location(), camera.get_actor_rotation(), key)
    editor.set_level_viewport_fov(component.get_editor_property("field_of_view"), key)
    editor.editor_set_game_view(True, key)
    editor.editor_set_viewport_realtime(True, key)
    editor.editor_invalidate_viewports()
    s["screenshot_task"] = unreal.AutomationLibrary.take_high_res_screenshot(
        1024, 1024, filename, camera=camera, delay=0.0)
    s["groom_warmup"] = {"method": "offscreen main-view render before SceneCapture", "fov_degrees": 24.0}

def capture_image(label, hide_head_hair=False):
    """Export the render target; optionally mask only the head-hair pixel probe."""
    s = STATE
    refresh_capture_components()
    if hide_head_hair:
        for component in s["actor"].get_components_by_class(unreal.GroomComponent):
            if component.get_name() == "Hair":
                s["capture"].hide_component(component)
    s["capture"].capture_scene()
    unreal.RenderingLibrary.export_render_target(s["world"], s["render_target"], str(OUTPUT), label + ".png")

def request_render_textures():
    """Request full mips in this worker only; do not modify texture assets."""
    textures = {}
    neutral_animation_maps = {}
    for component in STATE["actor"].get_components_by_class(unreal.MeshComponent):
        for material in component.get_materials():
            if material is None:
                continue
            animation_weights = {str(n): material.get_scalar_parameter_value(n)
                                 for n in unreal.MaterialEditingLibrary.get_scalar_parameter_names(material)
                                 if str(n).startswith(("head_wm", "head_cm"))}
            for texture in unreal.MaterialEditingLibrary.get_material_used_textures(material):
                if isinstance(texture, unreal.Texture2D):
                    path = texture.get_path_name()
                    # The preview binds unsynthesized animated-delta placeholders
                    # even in a neutral pose. They have no GPU resource by design.
                    # Omit only these six maps, and only with verified zero weights.
                    if path.startswith(("/Engine/Transient.T_Face_Editable_Normal_Animated_",
                                        "/Engine/Transient.T_Face_Editable_Basecolor_Animated_")):
                        if animation_weights and all(abs(v) < 1e-8 for v in animation_weights.values()):
                            neutral_animation_maps[path] = animation_weights
                            continue
                    textures[texture.get_path_name()] = texture
    if STATE["basecolor"] is not None and STATE["basecolor"] not in textures.values():
        raise RuntimeError("Rendered materials do not reference the supplied Base Color")
    STATE["render_textures"] = list(textures.values())
    STATE["neutral_animation_maps"] = neutral_animation_maps
    before = json.loads(render_texture_status())
    for texture in STATE["render_textures"]:
        texture.set_force_mip_levels_to_be_resident(180)
    unreal.SystemLibrary.execute_console_command(STATE["world"],
                                                "r.Streaming.FullyLoadUsedTextures 1")
    return before

def prepare_static_hair():
    """Render the selected Groom at rest; editor worlds do not run its solver."""
    hair = next((c for c in STATE["actor"].get_components_by_class(unreal.GroomComponent)
                 if c.get_name() == "Hair" and c.get_editor_property("groom_asset") is not None), None)
    if hair is None:
        if STATE["expected_hair"]:
            raise RuntimeError("Expected selected head Hair")
        STATE["static_hair_render"] = {"bald": True}
        return
    settings = hair.simulation_settings
    settings.override_settings = True
    solver = settings.solver_settings
    solver.enable_simulation = False
    settings.solver_settings = solver
    hair.simulation_settings = settings
    hair.set_enable_simulation(False)
    hair.reset_simulation()
    STATE["static_hair_render"] = {
        "component_override_enabled": bool(hair.simulation_settings.override_settings),
        "simulation_enabled_on_preview_component": bool(hair.simulation_settings.solver_settings.enable_simulation),
        "groom_asset": hair.get_editor_property("groom_asset").get_path_name(),
        "scope": "transient static portrait component only; Groom/character assets unchanged",
    }

def render_texture_status():
    status = json.loads(unreal.IdentityPythonLibrary.get_texture_streaming_status(STATE["render_textures"]))
    status["neutral_animation_maps_omitted"] = STATE["neutral_animation_maps"]
    status["static_hair_render"] = STATE.get("static_hair_render")
    return json.dumps(status)


def summary():
    face = next(c for c in STATE["actor"].get_components_by_class(unreal.SkinnedMeshComponent)
                if c.get_name() == "Face")
    actual = face.get_material(0).get_texture_parameter_value("Basecolor")
    if STATE["basecolor"] is not None and actual != STATE["basecolor"]:
        raise RuntimeError("Rendered face does not use the character's Base Color")
    return {"character": STATE["character"].get_path_name(),
            "camera": {"position_cm": list(STATE["capture_actor"].get_actor_location().to_tuple()),
                       "rotation_degrees": list(STATE["capture_actor"].get_actor_rotation().to_tuple()),
                       "fov_degrees": STATE["capture"].get_editor_property("fov_angle")},
            "actual_face_basecolor": actual.get_path_name(), "lighting": STATE["lighting"],
            "white_background": True, "static_hair_render": STATE["static_hair_render"]}

"""UE's built-in Portrait lighting, a white backdrop, and a face camera."""
import unreal
import portrait_runtime

PORTRAIT = "/MetaHumanCharacter/LightingEnvironments/Portrait"


def setup():
    s = portrait_runtime.STATE
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    s["world"] = world
    face = next(c for c in s["actor"].get_components_by_class(unreal.SkinnedMeshComponent) if c.get_name() == "Face")
    origin, extent, _ = unreal.SystemLibrary.get_component_bounds(face)
    height = origin.z + extent.z - 13.0
    position, target = unreal.Vector(0, s["config"].get("render", {}).get("distance_cm", 95), height), unreal.Vector(0, 0, height)
    if not unreal.SystemLibrary.is_valid(s.get("capture_actor")):
        s["capture_actor"] = actors.spawn_actor_from_class(unreal.SceneCapture2D, position, transient=True)
        s["capture"] = s["capture_actor"].get_component_by_class(unreal.SceneCaptureComponent2D)
        s["render_target"] = unreal.RenderingLibrary.create_render_target2d(
            world, 1024, 1024, unreal.TextureRenderTargetFormat.RTF_RGBA8, unreal.LinearColor(1, 1, 1, 1))
    capture = s["capture"]
    s["capture_actor"].set_actor_location(position, False, True)
    s["capture_actor"].set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(position, target), False)
    capture.set_editor_property("texture_target", s["render_target"])
    capture.set_editor_property("capture_every_frame", False)
    capture.set_editor_property("capture_on_movement", False)
    capture.set_editor_property("always_persist_rendering_state", True)
    capture.set_editor_property("capture_source", unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
    capture.set_editor_property("fov_angle", s["config"].get("render", {}).get("fov_degrees", 24.0))
    capture.set_editor_property("show_flag_settings", [
        unreal.EngineShowFlagsSetting(show_flag_name=name, enabled=enabled)
        for name, enabled in [("Atmosphere", False), ("Fog", False), ("Bloom", False), ("Hair", True)]])
    pp = capture.get_editor_property("post_process_settings")
    overrides = {
        "auto_exposure_method": unreal.AutoExposureMethod.AEM_HISTOGRAM,
        "auto_exposure_min_brightness": 0.0, "auto_exposure_max_brightness": 0.0,
        "auto_exposure_bias": 1.0, "auto_exposure_apply_physical_camera_exposure": False,
        "motion_blur_amount": 0.0, "vignette_intensity": 0.0,
    }
    for name, value in overrides.items():
        pp.set_editor_property("override_" + name, True)
        pp.set_editor_property(name, value)
    capture.set_editor_property("post_process_settings", pp)
    if not unreal.SystemLibrary.is_valid(s.get("post_process_volume")):
        s["post_process_volume"] = actors.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(), transient=True)
        s["post_process_volume"].set_editor_property("unbound", True)
        s["post_process_volume"].set_editor_property("priority", 1000.0)
    s["post_process_volume"].set_editor_property("settings", pp)
    if not unreal.SystemLibrary.is_valid(s.get("portrait_stream")):
        before = set(unreal.GameplayStatics.get_all_actors_of_class(world, unreal.Actor))
        s["portrait_stream"] = unreal.EditorLevelUtils.add_level_to_world(world, PORTRAIT, unreal.LevelStreamingAlwaysLoaded)
        if s["portrait_stream"] is None:
            raise RuntimeError("Cannot load the engine Portrait lighting level")
        s["portrait_actors"] = [actor for actor in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.Actor)
                                if actor not in before]
    s["lighting_actors"] = [actor for actor in s["portrait_actors"]
                           if actor.get_components_by_class(unreal.LightComponentBase)]
    if not s["lighting_actors"]:
        raise RuntimeError("The Portrait lighting level contains no lights")
    # Preserve the preset's light positions, rotations, intensity, colors and shadows.
    for actor in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.Actor):
        for light in actor.get_components_by_class(unreal.LightComponentBase):
            light.set_visibility(actor in s["lighting_actors"], True)
    lighting = []
    for actor in s["lighting_actors"]:
        actor.set_actor_hidden_in_game(False)
        location, rotation = actor.get_actor_location(), actor.get_actor_rotation()
        for light in actor.get_components_by_class(unreal.LightComponentBase):
            lighting.append({"name": actor.get_name(), "type": light.get_class().get_name(),
                             "intensity": light.get_editor_property("intensity"),
                             "position_cm": [location.x, location.y, location.z],
                             "rotation_degrees": [rotation.pitch, rotation.yaw, rotation.roll]})
    s["lighting"] = {"mode": "UE_builtin_Portrait", "environment_asset": PORTRAIT,
                     "lights": lighting, "locked_ev100": 0.0, "exposure_compensation_ev": 1.0,
                     "additional_custom_lights": False}
    setup_backdrop(actors)
    s["backdrop"].set_actor_hidden_in_game(False)
    s["post_process_volume"].set_actor_hidden_in_game(False)
    portrait_runtime.refresh_capture_components()


def setup_backdrop(actors):
    s = portrait_runtime.STATE
    if unreal.SystemLibrary.is_valid(s.get("backdrop")):
        return
    path = "/Game/AutoHuman/Rendering/M_WhiteBackdrop"
    material = unreal.load_asset(path) if unreal.EditorAssetLibrary.does_asset_exist(path) else None
    if material is None:
        material = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            "M_WhiteBackdrop", "/Game/AutoHuman/Rendering", unreal.Material, unreal.MaterialFactoryNew())
        material.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
        material.set_editor_property("two_sided", True)
        color = unreal.MaterialEditingLibrary.create_material_expression(material, unreal.MaterialExpressionConstant3Vector)
        color.set_editor_property("constant", unreal.LinearColor(50, 50, 50, 1))
        unreal.MaterialEditingLibrary.connect_material_property(color, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        unreal.MaterialEditingLibrary.recompile_material(material)
        unreal.EditorAssetLibrary.save_loaded_asset(material)
    actor = actors.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0, -70, 161),
        unreal.Rotator(pitch=0, yaw=0, roll=-90), transient=True)
    mesh = actor.get_component_by_class(unreal.StaticMeshComponent)
    mesh.set_static_mesh(unreal.load_asset("/Engine/BasicShapes/Plane"))
    mesh.set_material(0, material)
    for name in ("cast_shadow", "affect_dynamic_indirect_lighting", "affect_distance_field_lighting",
                 "visible_in_reflection_captures", "visible_in_real_time_sky_captures"):
        mesh.set_editor_property(name, False)
    actor.set_actor_scale3d(unreal.Vector(3, 3, 3))
    s["backdrop"] = actor

"""UE-only scan import, native Identity solve, and base-character creation."""
import json
import hashlib
import math
import random
import secrets
from pathlib import Path
import unreal
import character_common as common

ROOT = Path(__file__).resolve().parent
STATE = {}
CONFIG = None
OUTPUT = None
ASSETS = None
IDENTITY_NAME = None
CHARACTER_NAME = None

def configure(config, resume=False):
    global CONFIG, OUTPUT, ASSETS, IDENTITY_NAME, CHARACTER_NAME
    if STATE:
        raise RuntimeError("Creation requires a fresh worker")
    CONFIG = config
    ASSETS = config["asset_directory"]
    IDENTITY_NAME, CHARACTER_NAME = config["identity_name"], config["character_name"]
    OUTPUT = ROOT / config["output_directory"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not resume and unreal.EditorAssetLibrary.does_asset_exist(ASSETS + "/" + CHARACTER_NAME):
        raise RuntimeError("Base character already exists; choose a new character_name")

def asset(name):
    return unreal.load_asset(ASSETS + "/" + name)

def create(name, cls, factory):
    result = asset(name)
    if result is None:
        result = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, ASSETS, cls, factory)
    if result is None:
        raise RuntimeError("Cannot create " + name)
    return result

def load_existing_identity():
    identity = asset(IDENTITY_NAME)
    if not isinstance(identity, unreal.MetaHumanIdentity):
        raise RuntimeError("First native solve Identity asset is missing")
    face = identity.find_part_of_class(unreal.MetaHumanIdentityFace)
    if face is None or not face.get_editor_property('is_conformed') or not face.is_conformal_rig_valid():
        raise RuntimeError('Reloaded first Identity lacks a solved conformal rig')
    pose = face.find_pose_by_type(unreal.IdentityPoseType.NEUTRAL)
    if pose is None or len(pose.promoted_frames) != 1:
        raise RuntimeError("First native solve must contain exactly one neutral frame")
    frame = pose.promoted_frames[0]
    if not frame.frame_contours_contain_active_data() or not frame.is_front_view:
        raise RuntimeError("First native solve frame is not active frontal data")
    size = unreal.IdentityPythonLibrary.get_tracker_image_size()
    STATE.update(identity=identity, face=face, pose=pose, frame=frame, mesh=asset("SM_SubjectScan"),
                 tracking_size=(size.x, size.y))


def import_assets():
    tasks = []
    for role, name in (("mesh", "SM_SubjectScan"), ("scan_albedo", "T_ScanAlbedo"),
                       ("basecolor", "T_MetaHumanBaseColor")):
        if role not in CONFIG["inputs"]:
            continue
        if asset(name) is not None:
            continue
        task = unreal.AssetImportTask()
        filename = CONFIG["inputs"][role]
        task.filename = filename
        task.destination_path = ASSETS
        task.destination_name = name
        task.automated = True
        task.save = True
        task.replace_existing = False
        if filename.endswith(".obj"):
            options = unreal.FbxImportUI()
            options.import_mesh = True
            options.import_materials = False
            options.import_textures = False
            options.import_as_skeletal = False
            options.mesh_type_to_import = unreal.FBXImportType.FBXIT_STATIC_MESH
            options.static_mesh_import_data.combine_meshes = True
            options.static_mesh_import_data.auto_generate_collision = False
            options.static_mesh_import_data.convert_scene = False
            options.static_mesh_import_data.convert_scene_unit = False
            task.options = options
            task.factory = unreal.FbxFactory()
        tasks.append(task)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks(tasks)
    mesh = asset("SM_SubjectScan")
    if not isinstance(mesh, unreal.StaticMesh):
        raise RuntimeError("Combined OBJ did not import as a StaticMesh")
    material = create("M_ScanUnlit", unreal.Material, unreal.MaterialFactoryNew())
    material.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
    material.set_editor_property("two_sided", True)
    if not unreal.MaterialEditingLibrary.get_num_material_expressions(material):
        sample = unreal.MaterialEditingLibrary.create_material_expression(material, unreal.MaterialExpressionTextureSample)
        sample.texture = asset("T_ScanAlbedo")
        unreal.MaterialEditingLibrary.connect_material_property(sample, "RGB", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        unreal.MaterialEditingLibrary.connect_material_property(sample, "RGB", unreal.MaterialProperty.MP_BASE_COLOR)
    unreal.MaterialEditingLibrary.recompile_material(material)
    for index in range(len(mesh.static_materials)):
        mesh.set_material(index, material)
    for obj in (material, mesh, asset("T_ScanAlbedo")):
        unreal.EditorAssetLibrary.save_loaded_asset(obj)
    if "basecolor" in CONFIG["inputs"]:
        unreal.EditorAssetLibrary.save_loaded_asset(asset("T_MetaHumanBaseColor"))
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    if not unreal.SystemLibrary.is_valid(STATE.get("scan_actor")):
        STATE["scan_actor"] = actors.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(), transient=True)
    component = STATE["scan_actor"].static_mesh_component
    component.set_static_mesh(mesh)
    STATE["scan_actor"].set_actor_hidden_in_game(False)
    STATE.update(world=world, mesh=mesh, material=material)
    origin, extent, radius = unreal.SystemLibrary.get_component_bounds(component)
    print("COMBINED_MESH", mesh.get_path_name(), "material_slots", len(mesh.static_materials),
          "bounds", origin, extent, radius)
    asset("T_ScanAlbedo").set_editor_property("never_stream", True)
    unreal.SystemLibrary.execute_console_command(world, "r.Streaming.FullyLoadUsedTextures 1")

def setup_scan_capture():
    s = STATE
    size = unreal.IdentityPythonLibrary.get_tracker_image_size()
    s["tracking_size"] = (size.x, size.y)
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    if not unreal.SystemLibrary.is_valid(s.get("capture_actor")):
        s["capture_actor"] = actors.spawn_actor_from_class(unreal.SceneCapture2D, unreal.Vector(), transient=True)
        s["capture"] = s["capture_actor"].capture_component2d
        s["render_target"] = unreal.RenderingLibrary.create_render_target2d(
            s["world"], size.x, size.y, unreal.TextureRenderTargetFormat.RTF_RGBA8,
            unreal.LinearColor(0.18, 0.18, 0.18, 1))
    capture = s["capture"]
    capture.texture_target = s["render_target"]
    s["render_target"].set_editor_property("target_gamma", 2.2)
    capture.capture_source = unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR
    capture.capture_every_frame = False
    capture.capture_on_movement = False
    capture.always_persist_rendering_state = True
    capture.primitive_render_mode = unreal.SceneCapturePrimitiveRenderMode.PRM_USE_SHOW_ONLY_LIST
    capture.clear_show_only_components()
    capture.show_only_actor_components(s["scan_actor"], True)
    capture.set_editor_property("show_flag_settings", [
        unreal.EngineShowFlagsSetting(show_flag_name=name, enabled=False)
        for name in ("Lighting", "Atmosphere", "Fog", "Bloom", "EyeAdaptation")])
    pp = capture.post_process_settings
    for name, value in {"auto_exposure_min_brightness": 0.0, "auto_exposure_max_brightness": 0.0,
                        "auto_exposure_bias": 0.0, "motion_blur_amount": 0.0,
                        "vignette_intensity": 0.0}.items():
        pp.set_editor_property("override_" + name, True)
        pp.set_editor_property(name, value)
    capture.post_process_settings = pp

def render_scan(label, axis="x", sign=1, center=None, span=None, fov=20):
    s = STATE
    origin, extent, radius = unreal.SystemLibrary.get_component_bounds(s["scan_actor"].static_mesh_component)
    center = unreal.Vector(*center) if center is not None else origin
    span = span or max(extent.x, extent.y, extent.z) * 2.2
    distance = span * 0.5 / math.tan(math.radians(fov * 0.5)) + radius * 0.2
    position = unreal.Vector(center.x, center.y, center.z)
    setattr(position, axis, getattr(position, axis) + sign * distance)
    rotation = unreal.MathLibrary.find_look_at_rotation(position, center)
    s["capture_actor"].set_actor_location(position, False, True)
    s["capture_actor"].set_actor_rotation(rotation, False)
    s["capture"].fov_angle = fov
    s["camera"] = {"position": [position.x, position.y, position.z],
                   "rotation": [rotation.pitch, rotation.yaw, rotation.roll],
                   "target": [center.x, center.y, center.z], "fov": fov, "span": span}
    s["capture"].capture_scene()
    unreal.RenderingLibrary.export_render_target(s["world"], s["render_target"], str(OUTPUT), label + ".png")
    (OUTPUT / (label + ".json")).write_text(json.dumps(s["camera"], indent=2), encoding="utf-8")
    print("RENDERED_SCAN", label)

def prepare_identity():
    s = STATE
    identity = create(IDENTITY_NAME, unreal.MetaHumanIdentity, unreal.MetaHumanIdentityFactoryNew())
    face = identity.get_or_create_part_of_class(unreal.MetaHumanIdentityFace)
    capture_data = create("CD_SubjectScan", unreal.MeshCaptureData, unreal.MeshCaptureDataFactory())
    capture_data.set_editor_property("target_mesh", s["mesh"])
    pose = face.find_pose_by_type(unreal.IdentityPoseType.NEUTRAL)
    if pose is None:
        pose = unreal.new_object(unreal.MetaHumanIdentityPose, outer=face)
        pose.pose_type = unreal.IdentityPoseType.NEUTRAL
        face.add_pose_of_type(unreal.IdentityPoseType.NEUTRAL, pose)
    pose.set_capture_data(capture_data)
    pose.load_default_tracker()
    # Each automated pass gets a fresh front frame, so old detections cannot
    # accidentally satisfy the completion check for the new async tracking job.
    for old_frame in list(pose.promoted_frames):
        pose.remove_promoted_frame(old_frame)
    frame = pose.add_new_promoted_frame()[0]
    frame.set_navigation_locked(False)
    frame.set_editor_property("frame_name", "Front_Unlit")
    frame.is_front_view = True
    frame.set_editor_property("use_to_solve", True)
    frame.set_editor_property("view_location", unreal.Vector(*s["camera"]["position"]))
    frame.set_editor_property("view_rotation", unreal.Rotator(*s["camera"]["rotation"]))
    frame.set_editor_property("look_at_location", unreal.Vector(*s["camera"]["target"]))
    frame.set_editor_property("camera_view_fov", s["camera"]["fov"])
    frame.set_editor_property("view_mode", unreal.ViewModeIndex.VMI_UNLIT)
    frame.set_editor_property("fixed_ev100", 0.0)
    frame.set_navigation_locked(True)
    initialized = unreal.IdentityPythonLibrary.initialize_frame_markers(pose, frame)
    print("ACTIVE_MARKERS_BEFORE_TRACKING", initialized)
    s.update(identity=identity, face=face, pose=pose, frame=frame, capture_data=capture_data)
    for obj in (capture_data, identity):
        unreal.EditorAssetLibrary.save_loaded_asset(obj)

def start_tracking():
    s = STATE
    s["identity"].modify()
    s["frame"].modify()
    if not unreal.IdentityPythonLibrary.ensure_tracker_ready(s["pose"]):
        raise RuntimeError("The native contour tracker models could not load")
    width, height = s["tracking_size"]
    pixels = unreal.RenderingLibrary.read_render_target(s["world"], s["render_target"], normalize=False)
    if len(pixels) != width * height:
        raise RuntimeError("Invalid tracking image readback")
    s["identity"].set_blocking_processing(False)
    s["identity"].start_frame_tracking_pipeline(pixels, width, height, "", s["pose"], s["frame"], False)
    print("TRACKING_STARTED")

def export_landmarks():
    s = STATE
    if s["identity"].is_frame_tracking_pipeline_processing():
        raise RuntimeError("Tracking is still running")
    if not s["frame"].frame_contours_contain_active_data():
        raise RuntimeError("Native tracking has not produced active contours")
    print("CONTOURS_ACTIVE", s["frame"].frame_contours_contain_active_data())
    unreal.EditorAssetLibrary.save_loaded_asset(s["identity"], only_if_is_dirty=False)
    result = json.loads(unreal.IdentityPythonLibrary.get_frame_contours_json(s["frame"]))
    result.update(image="identity_mesh_unlit.png", width=s["tracking_size"][0], height=s["tracking_size"][1])
    (OUTPUT / "landmarks.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("LANDMARKS_EXPORTED", len(result["curves"]))

def solve_identity():
    s = STATE
    s["identity"].modify()
    s["face"].modify()
    result = s["face"].conform(unreal.ConformType.SOLVE)
    # Match UE's IsIdentityErrorCodeWarningOnly: eyebrow projection can warn
    # after a valid face solve. It must not be treated as a failed solve/retry.
    warning_only = result == unreal.IdentityErrorCode.BROWS_PROJECTION_WARNING
    conformed = bool(s["face"].get_editor_property("is_conformed"))
    rig_valid = bool(s["face"].is_conformal_rig_valid())
    accepted = (result == unreal.IdentityErrorCode.NONE or warning_only) and conformed and rig_valid
    report = {"result": str(result), "warning_only": warning_only, "conformed": conformed,
              "rig_valid": rig_valid, "accepted": accepted}
    s["identity_solve"] = report
    (OUTPUT / "identity_solve.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not accepted:
        raise RuntimeError(f"Identity Solve failed: {result}; conformed={conformed}; rig_valid={rig_valid}")
    if warning_only:
        print("IDENTITY_SOLVE_WARNING", result, "face solve and conformal rig validated; preserving brow warning")
    unreal.EditorAssetLibrary.save_loaded_asset(s["identity"], only_if_is_dirty=False)
    print("IDENTITY_SOLVE_SUCCESS", result)
    # Conform also creates skeletal-mesh/DNA packages; saving Identity alone
    # does not write these dependencies to disk.
    for package in unreal.EditorLoadingAndSavingUtils.get_dirty_content_packages():
        if package.get_name().startswith(ASSETS + "/"):
            unreal.EditorLoadingAndSavingUtils.save_packages([package], only_dirty=True)


def build_base_character():
    """Factory character + fitted head/albedo; deliberately no reference styling."""
    s = STATE
    character = create(CHARACTER_NAME, unreal.MetaHumanCharacter, unreal.MetaHumanCharacterFactoryNew())
    character.preview_material_type = unreal.MetaHumanCharacterSkinPreviewMaterial.EDITABLE
    subsystem = common.edit(character)
    params = unreal.ImportFromIdentityParams()
    params.use_eye_meshes = False
    params.use_teeth_mesh = False
    params.use_metric_scale = False
    result = subsystem.import_from_identity(character, s["identity"], params)
    if result != unreal.ImportErrorCode.SUCCESS:
        raise RuntimeError("Identity import failed: " + str(result))
    geometry = common.geometry_fingerprint(character, subsystem)
    if "basecolor" in CONFIG["inputs"]:
        skin = character.skin_settings
        overrides = skin.texture_material_overrides
        overrides.enable_texture_overrides = True
        texture_set = overrides.texture_overrides
        face = dict(texture_set.face)
        face[unreal.FaceTextureType.BASECOLOR] = asset("T_MetaHumanBaseColor")
        texture_set.face = face
        overrides.texture_overrides = texture_set
        skin.texture_material_overrides = overrides
        subsystem.commit_skin_settings(character, skin)
    seed = CONFIG.get("iris_seed")
    seed = secrets.randbits(64) if seed is None else seed
    rng = random.Random(seed)
    u, v = rng.random(), rng.random()
    iris = {"primary_color_u": u, "primary_color_v": v, "secondary_color_u": u,
            "secondary_color_v": v, "global_saturation": 1.0}
    if not CONFIG.get('appearance_enabled',False):
        common.set_iris(character, subsystem, iris)
    else:
        seed=None  # Preserve native defaults until observed VLM choices are committed.
    collection = subsystem.get_preview_collection(character)
    collection.default_instance.set_single_slot_selection("Hair", unreal.MetaHumanPaletteItemKey())
    subsystem.on_edit_preview_collection(character)
    subsystem.assemble_for_preview(character)
    if common.selections(character).get("Hair"):
        raise RuntimeError("Head Hair slot was not cleared")
    if common.geometry_fingerprint(character, subsystem) != geometry:
        raise RuntimeError("Base appearance setup changed fitted geometry")
    options = {"use_eye_meshes": bool(params.use_eye_meshes), "use_teeth_mesh": bool(params.use_teeth_mesh),
               "use_metric_scale": bool(params.use_metric_scale)}
    unreal.EditorAssetLibrary.set_metadata_tag(character, "IdentityImportOptions", json.dumps(options))
    contract = common.save_contract(character, subsystem, "create", {
        "identity": s["identity"].get_path_name(), "identity_import_options": options,
        "random_iris_seed": seed, "head_hair": False,
    })
    curves = json.loads((OUTPUT / "landmarks.json").read_text())["curves"]
    report = {"contract": contract, "inputs": {
        role: {"path": name, "sha256": hashlib.sha256(Path(name).read_bytes()).hexdigest()}
        for role, name in CONFIG["inputs"].items()},
        "identity": {"conformed": bool(s["face"].get_editor_property("is_conformed")),
                     "rig_valid": s["face"].is_conformal_rig_valid(),
                     "solve": s.get("identity_solve"),
                     "active_curves": sum(c["active"] for c in curves.values()),
                     "active_points": sum(len(c["points"]) for c in curves.values() if c["active"])},
        "combined_scan": bool(s["mesh"].get_editor_property("asset_import_data").get_editor_property("combine_meshes"))}
    (OUTPUT / "creation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    import portrait_runtime
    portrait_runtime.prepare(character, OUTPUT, expected_hair=False)

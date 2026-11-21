"""Small UE-only operations shared by creation, styling, and reload checks."""
import hashlib
import json
import struct
import unreal

IRIS_FIELDS = {"primary_color_u", "primary_color_v", "secondary_color_u", "secondary_color_v", "global_saturation"}
CONTRACT_TAG = "AutoHumanContractV2"


def edit(character):
    if not isinstance(character, unreal.MetaHumanCharacter):
        raise TypeError("Expected a MetaHumanCharacter asset")
    subsystem = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    if not subsystem.is_object_added_for_editing(character) and not subsystem.try_add_object_to_edit(character):
        raise RuntimeError("Cannot register character for editing")
    return subsystem


def geometry_fingerprint(character, subsystem):
    coefficients = list(subsystem.get_face_model_coefficients(character))
    points = list(subsystem.get_face_landmarks(character))
    if not coefficients or not points:
        raise RuntimeError("Cannot validate empty character geometry")
    values = coefficients + [v for p in points for v in (p.x, p.y, p.z)]
    return hashlib.sha256(struct.pack("<" + "d" * len(values), *values)).hexdigest()


def face_geometry(character, subsystem):
    coefficients = list(subsystem.get_face_model_coefficients(character))
    points = [[p.x, p.y, p.z] for p in subsystem.get_face_landmarks(character)]
    return {"coefficients": coefficients, "landmarks_cm": points,
            "fingerprint": geometry_fingerprint(character, subsystem)}


def verify_face_geometry(character, subsystem, expected):
    actual = face_geometry(character, subsystem)
    if len(actual["coefficients"]) != len(expected["coefficients"]) or len(actual["landmarks_cm"]) != len(expected["landmarks_cm"]):
        raise RuntimeError("Saved sculpt geometry dimensions changed")
    coefficient_error = max(abs(a-b) for a,b in zip(actual["coefficients"], expected["coefficients"]))
    landmark_error = max(abs(a-b) for p,q in zip(actual["landmarks_cm"], expected["landmarks_cm"]) for a,b in zip(p,q))
    if coefficient_error > 1e-6 or landmark_error > .001:
        raise RuntimeError("Saved sculpt geometry differs from committed result")
    return {"passed": True, "coefficient_max_error": coefficient_error, "landmark_max_error_cm": landmark_error}


def selections(character):
    collection = character.internal_collection
    result = {}
    for data in collection.default_instance.get_slot_selection_data():
        selection = data.selection
        result.setdefault(str(selection.slot_name), []).append(
            str(collection.get_item_display_name(selection.selected_item)))
    return result


def groom_colors(character, subsystem):
    collection = subsystem.get_preview_collection(character)
    result = {}
    for data in collection.default_instance.get_slot_selection_data():
        slot = str(data.selection.slot_name)
        if slot not in {"Hair", "Eyebrows", "Eyelashes", "Beard", "Mustache", "Peachfuzz"}:
            continue
        path = unreal.MetaHumanPaletteItemPath(item_key=data.selection.selected_item)
        result[slot] = {}
        for param in collection.default_instance.get_instance_parameters(path):
            if str(param.name) not in {"Melanin", "Redness", "Roughness", "Whiteness", "Lightness"}:
                continue
            value = param.get_float()
            if isinstance(value, tuple):
                value = next(v for v in value if isinstance(v, float))
            result[slot][str(param.name)] = value
    return result


def preserved_snapshot(character, subsystem):
    return {
        "body_constraints": [c.export_text() for c in subsystem.get_body_constraints(character)],
        "head_model": character.head_model_settings.export_text(),
        "skin": character.skin_settings.export_text(),
        "makeup": character.makeup_settings.export_text(),
        "non_hair_selections": {k: v for k, v in selections(character).items() if k != "Hair"},
    }


def iris_values(character):
    return {side: {n: float(getattr(getattr(character.eyes_settings, side).iris, n)) for n in sorted(IRIS_FIELDS)}
            for side in ("eye_left", "eye_right")}


def set_iris(character, subsystem, values):
    if set(values) != IRIS_FIELDS or any(not 0 <= v <= 1 for v in values.values()):
        raise ValueError("Expected the five supported iris color parameters in [0, 1]")
    eyes = character.eyes_settings
    for side in ("eye_left", "eye_right"):
        eye = getattr(eyes, side)
        iris = eye.iris
        for name, value in values.items():
            setattr(iris, name, value)
        eye.iris = iris
        setattr(eyes, side, eye)
    subsystem.commit_eyes_settings(character, eyes)
    for actual in iris_values(character).values():
        assert all(abs(actual[n] - values[n]) < 1e-6 for n in values)


def iris_catalog_values(character):
    return {side:{'pattern':str(getattr(character.eyes_settings,side).iris.pattern),
                  **{n:float(getattr(getattr(character.eyes_settings,side).iris,n))
                     for n in ('primary_color_u','primary_color_v','secondary_color_u','secondary_color_v')}}
            for side in ('eye_left','eye_right')}


def apply_appearance_selection(character, subsystem, selection):
    import math
    original_eyes=character.eyes_settings.export_text()
    skin=character.skin_settings;properties=skin.skin
    u,v=float(selection['skin']['u']),float(selection['skin']['v'])
    if any(not math.isfinite(x) or not 0<=x<=1 for x in (u,v)):raise ValueError('Invalid skin UV')
    properties.u=u;properties.v=v;skin.skin=properties
    subsystem.commit_skin_settings(character,skin)
    chosen=selection['iris']
    if chosen['status']=='predicted':
        patterns={f'Iris{i:03d}':getattr(unreal.MetaHumanCharacterEyesIrisPattern,f'IRIS{i:03d}') for i in range(1,10)}
        if chosen['pattern'] not in patterns:raise ValueError('Invalid iris pattern')
        eyes=character.eyes_settings
        for side in ('eye_left','eye_right'):
            eye=getattr(eyes,side);iris=eye.iris;iris.pattern=patterns[chosen['pattern']]
            for prefix,key in [('primary','primary'),('secondary','secondary')]:
                for axis in ('u','v'):
                    value=float(chosen[key][axis])
                    if not math.isfinite(value) or not 0<=value<=1:raise ValueError('Invalid iris UV')
                    setattr(iris,prefix+'_color_'+axis,value)
            eye.iris=iris;setattr(eyes,side,eye)
        subsystem.commit_eyes_settings(character,eyes)
        if character.eyes_settings.export_text()!=eyes.export_text():
            raise RuntimeError('UE changed eye settings beyond the submitted pattern/main/secondary selection')
    elif chosen['status']!='unobservable_keep_engine_default':raise ValueError('Unknown iris selection status')
    elif character.eyes_settings.export_text()!=original_eyes:raise RuntimeError('Unobservable iris defaults changed')
    return {'skin_uv':[float(character.skin_settings.skin.u),float(character.skin_settings.skin.v)],
            'iris':iris_catalog_values(character),'iris_status':chosen['status'],
            'eyes_settings':character.eyes_settings.export_text()}


def basecolor(character):
    overrides = character.skin_settings.texture_material_overrides
    return overrides.texture_overrides.face.get(unreal.FaceTextureType.BASECOLOR) if overrides.enable_texture_overrides else None


def verify_body_skin(character, expected):
    overrides=character.skin_settings.texture_material_overrides
    if not overrides.enable_texture_overrides:raise RuntimeError('Body skin texture overrides are disabled')
    for slot in expected['slots']:
        value=overrides.texture_overrides.body.get(getattr(unreal.BodyTextureType,slot))
        if value is None or value.get_path_name()!=expected['texture']:
            raise RuntimeError('Body skin albedo differs from the selected skin tone: '+slot)
        if not value.get_editor_property('srgb'):
            raise RuntimeError('Body skin albedo must use sRGB')
        if value.get_editor_property('compression_settings')!=unreal.TextureCompressionSettings.TC_EDITOR_ICON:
            raise RuntimeError('Body skin albedo must retain the selected colour without lossy compression')
        if expected.get('method'):
            if json.loads(unreal.EditorAssetLibrary.get_metadata_tag(value,'MHP_BodyTextureContract'))!=expected:
                raise RuntimeError('Body albedo seam receipt differs from the saved head diffuse')
        elif json.loads(unreal.EditorAssetLibrary.get_metadata_tag(value,'MHP_SkinRGB'))!=expected['rgb_srgb_uint8']:
            raise RuntimeError('Body skin colour receipt differs from selection')
    return {'passed':True,**expected}


def save_contract(character, subsystem, stage, extra):
    contract = {"stage": stage, "character": character.get_path_name(),
                "preserved": preserved_snapshot(character, subsystem),
                "iris": iris_values(character), "selections": selections(character), **extra}
    unreal.EditorAssetLibrary.set_metadata_tag(character, CONTRACT_TAG, json.dumps(contract))
    if not unreal.EditorAssetLibrary.save_loaded_asset(character, only_if_is_dirty=False):
        raise RuntimeError("Failed to save character")
    return contract

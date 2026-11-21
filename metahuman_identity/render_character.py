"""Host-side portrait export and validation for either pipeline stage."""
import json
from pathlib import Path
import time
from ue_remote import run_source, call_json
from render_validation import verify_hair_contribution


def render(remote, output, expected_hair):
    output = Path(output)
    before = call_json(remote, "portrait_runtime.request_render_textures()")
    deadline = time.monotonic() + 90
    while not call_json(remote, "portrait_runtime.cpu_wardrobe_ready()"):
        if time.monotonic() >= deadline:
            raise RuntimeError("Groom assembly timed out")
        time.sleep(0.3)
    run_source(remote, "portrait_runtime.prepare_static_hair()", echo=False)
    warmup = output / ".character_warmup.png"
    warmup.unlink(missing_ok=True)
    run_source(remote, f"portrait_runtime.request_primary_warmup({str(warmup)!r})", echo=False)
    deadline = time.monotonic() + 120
    while not warmup.exists() or not warmup.stat().st_size:
        if time.monotonic() >= deadline:
            raise RuntimeError("Hidden main-view render timed out")
        time.sleep(0.3)
    deadline = time.monotonic() + 90
    while True:
        after = call_json(remote, "json.loads(portrait_runtime.render_texture_status())")
        if after["ready"]:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("Textures did not become fully resident")
        time.sleep(0.3)
    summary = call_json(remote, "portrait_runtime.summary()")
    base = next(t for t in after["textures"] if t["path"] == summary["actual_face_basecolor"])
    if base["imported_width"] and (base["resident_width"], base["resident_height"]) != (base["imported_width"], base["imported_height"]):
        raise RuntimeError("Base Color is not resident at imported resolution")
    run_source(remote, "portrait_runtime.capture_image('metahuman_final')\n"
               "portrait_runtime.capture_image('metahuman_without_hair', hide_head_hair=True)\n"
               "portrait_runtime.refresh_capture_components()", echo=False)
    probe = verify_hair_contribution(output / "metahuman_final.png", output / "metahuman_without_hair.png", expected_hair)
    textures = {"passed": True, "before": before, "after": after}
    (output / "texture_validation.json").write_text(json.dumps(textures, indent=2), encoding="utf-8")
    (output / "hair_validation.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
    report = {**summary, "image": str(output / "metahuman_final.png"),
              "texture_validation_passed": True, "hair_validation": probe,
              "visual_review_checked": False}
    (output / "render.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    warmup.unlink(missing_ok=True)
    return report

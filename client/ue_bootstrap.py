"""Only executed inside the managed UE worker."""
import json
import os
from pathlib import Path
import unreal

unreal.EditorPythonScripting.set_keep_python_script_alive(True)
unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
settings = unreal.load_class(None, "/Script/UnrealEd.EditorPerformanceSettings")
unreal.get_default_object(settings).set_editor_property("bThrottleCPUWhenNotForeground", False)
Path(os.environ["MHP_WORKER_READY"]).write_text(json.dumps({"pid": os.getpid(), "ready": True}))
print("MHP_WORKER_READY")

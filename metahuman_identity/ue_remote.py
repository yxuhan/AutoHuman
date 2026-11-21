"""Loopback-only bridge to Epic's bundled UE Python remote-execution API."""

from contextlib import contextmanager
from pathlib import Path
import sys
import socket
import time


@contextmanager
def connect_editor(project, engine_root, timeout=15):
    module_directory = Path(engine_root) / "Engine/Plugins/Experimental/PythonScriptPlugin/Content/Python"
    sys.path.insert(0, str(module_directory))
    import remote_execution

    config = remote_execution.RemoteExecutionConfig()
    config.multicast_bind_address = "127.0.0.1"
    config.multicast_ttl = 0
    # Other local editor clients may use Epic's fixed default TCP port.
    # Advertise a free loopback port for this connection instead.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as endpoint:
        endpoint.bind(("127.0.0.1", 0))
        config.command_endpoint = endpoint.getsockname()
    remote = remote_execution.RemoteExecution(config)
    try:
        remote.start()
        deadline = time.monotonic() + timeout
        matches = []
        while time.monotonic() < deadline:
            matches = [n for n in remote.remote_nodes if n.get("project_name") == project]
            if matches:
                break
            time.sleep(0.2)
        if len(matches) != 1:
            raise RuntimeError(f"Expected one local {project} editor; found {len(matches)}")
        remote.open_command_connection(matches[0]["node_id"])
        yield remote
    finally:
        remote.stop()


def run_source(remote, source, echo=True):
    import remote_execution
    # ExecuteStatement avoids ExecuteFile interpreting a '.py' string inside code as a filename.
    result = remote.run_command("exec(" + repr(source) + ")", exec_mode=remote_execution.MODE_EXEC_STATEMENT)
    if echo:
        for entry in result.get("output", []):
            print(entry.get("output", "").strip())
    if not result["success"]:
        raise RuntimeError(result.get("result", "UE Python command failed"))
    return result


def call_json(remote, expression):
    import json
    import uuid
    output = Path(__file__).resolve().parent / "output"
    output.mkdir(exist_ok=True)
    payload = output / (".remote_" + uuid.uuid4().hex + ".json")
    try:
        run_source(remote, "import json\nfrom pathlib import Path\n" +
                   f"Path({str(payload)!r}).write_text(json.dumps({expression}), encoding='utf-8')", echo=False)
        return json.loads(payload.read_text(encoding="utf-8"))
    finally:
        payload.unlink(missing_ok=True)

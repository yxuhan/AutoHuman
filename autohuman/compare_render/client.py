"""Run the server and UE halves of the compare stage."""
import json
from pathlib import Path
import uuid
import zipfile

from client.common import read, sha, within, write


def compare_job(folder, cfg, ssh, job, render):
    attempt = uuid.uuid4().hex[:12]
    out = folder / "stages/compare_render" / attempt
    out.mkdir(parents=True)
    script = ssh.root / "autohuman/compare_render/run.py"
    remote = job / "stages/compare_render" / attempt

    def rpc(action):
        return json.loads(ssh.run([ssh.python, script, action, "--job", job, "--attempt", attempt], timeout=600))

    ssh.download(rpc("prepare")["input"], out / "input.json")
    if read(out / "input.json")["mesh_sha256"] != read(folder / "geometry.json")["mesh"]["sha256"]:
        raise ValueError("Compare cameras belong to another solved mesh")
    render(folder, cfg, compare=out)
    with zipfile.ZipFile(out / "ue_renders.zip", "w", compression=zipfile.ZIP_STORED) as bundle:
        bundle.write(out / "ue_report.json", "ue_report.json")
        for name, frame in read(out / "ue_report.json")["frames"].items():
            path = out / "renders" / (name + ".png")
            if sha(path) != frame["sha256"]:
                raise ValueError("UE comparison render changed")
            bundle.write(path, "renders/" + path.name)
    ssh.upload(out / "ue_renders.zip", remote / "ue_renders.zip")
    result = rpc("finish")
    archive = ssh.download(result["bundle"], out / "comparison.zip")
    with zipfile.ZipFile(archive) as bundle:
        for entry in bundle.infolist():
            path = within(out / entry.filename, out)
            if entry.filename != "manifest.json" and (len(Path(entry.filename).parts) != 2 or
                    Path(entry.filename).parts[0] not in ("captured", "opendelight", "ue_basecolor", "grids") or
                    path.suffix.lower() != ".png"):
                raise ValueError("Unexpected comparison bundle file")
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(bundle.read(entry))
    log = folder / "logs" / f"compare_render_{attempt}.log"
    log.parent.mkdir(exist_ok=True)
    log.write_bytes((out / "host.log").read_bytes())
    receipt = {"status": "succeeded", "views": result["views"], "directory": str(out),
               "server": str(remote), "log": str(log),
               "grids": {path.stem: str(path) for path in sorted((out / "grids").glob("*.png"))}}
    write(out / "result.json", receipt)
    return receipt

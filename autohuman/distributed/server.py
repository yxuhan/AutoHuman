"""Durable server preparation for the video reconstruction workflow."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import traceback
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from autohuman.shared import source_record, scan_directory, video_candidates
from autohuman.shared import (
    ROOT,
    read,
    write,
    sha,
    artifact,
    utc,
    reconstruction_stage,
    reconstruction_workspace,
)


class Preparation:
    def __init__(self, job):
        from autohuman.shared import server_settings

        self.job = job
        self.request = read(job / "request.json")
        self.options = self.request["settings"]
        self.cfg = server_settings(self.request)
        self.state = (
            read(job / "status.json")
            if (job / "status.json").exists()
            else {"stages": {}}
        )
        self.state.update(status="running", pid=os.getpid(), started=utc(), error=None)
        self.save()
        self.py = self.cfg["paths"]["stfr_python"]
        self.stfr = ROOT / "external/STFR"
        self.env = os.environ.copy()
        from autohuman.low_vram import environment
        self.env.update(environment(self.options.get("low_vram", False)))
        if self.cfg["paths"].get("colmap"):
            self.env["AUTOHUMAN_COLMAP"] = self.cfg["paths"]["colmap"]
        self.env["CUDA_VISIBLE_DEVICES"] = str(self.request["device"])
        self.env["TORCH_HOME"] = self.cfg["paths"]["stfr_torch_home"]
        from autohuman.shared import qwen_environment

        if self.options.get("bald_edit", False) and not self.request.get("masks_only"):
            self.env.update(qwen_environment(self.cfg, self.options.get("low_vram", False)))
        self.env["PATH"] = (
            str(Path(self.py).parent) + os.pathsep + self.env.get("PATH", "")
        )

    def save(self):
        write(self.job / "status.json", self.state)

    def stage(self, name, command, outputs, cwd=None, env=None):
        command = list(map(str, command))
        prior = self.state["stages"].get(name, {})
        if prior.get("status") == "succeeded":
            previous = prior["command"]
            if previous != command:
                raise ValueError(
                    "Stage command changed; use a new experiment name: " + name
                )
            present = [a for a in prior["outputs"] if Path(a["path"]).is_file()]
            if any(sha(a["path"]) != a["sha256"] for a in present):
                raise ValueError("Stage outputs modified: " + name)
            if len(present) == len(prior["outputs"]):
                return
        output = reconstruction_stage(self.job)
        attempt = uuid.uuid4().hex[:12]
        log = self.job / "logs" / f"reconstruct_{output.name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        receipt = output / "checkpoints" / f"{name}_{attempt}.json"
        entry = {
            "status": "running",
            "command": command,
            "started": utc(),
            "log": str(log),
            "output": str(output),
        }
        self.state["stages"][name] = entry
        self.state.update(current_step=name)
        self.save()
        try:
            with log.open("a") as stream:
                print(f"[{utc()}] {name} ({attempt})", file=stream, flush=True)
                subprocess.run(
                    command,
                    cwd=cwd or self.stfr,
                    env=env or self.env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=14400,
                )
            entry.update(
                status="succeeded", exit_code=0, outputs=[artifact(p) for p in outputs]
            )
        except Exception as exc:
            entry.update(
                status="failed",
                exit_code=getattr(exc, "returncode", None),
                error=str(exc),
            )
            raise
        finally:
            entry["ended"] = utc()
            write(receipt, entry)
            self.save()

    def run(self):
        stage = reconstruction_stage(self.job)
        stage.mkdir(parents=True, exist_ok=True)
        video = self.request.get("video")
        video_path = (
            next(
                (
                    path
                    for path in video_candidates(self.job, video["path"])
                    if path.is_file() and sha(path) == video["sha256"]
                ),
                None,
            )
            if video
            else None
        )
        if not video_path:
            raise ValueError(
                "Missing or modified input video; rerun with --video and the original file"
            )
        source = reconstruction_workspace(self.job, "source")
        source.mkdir(exist_ok=True)
        self.stage(
            "extract_and_foreground",
            [
                self.py,
                ROOT / "autohuman/reconstruct/upstream.py",
                "--mode",
                "preprocess",
                "--data-root",
                source,
                "--video",
                video_path,
            ],
            [source / ".autohuman/preprocess/complete.json"],
        )
        work = reconstruction_workspace(self.job)
        work.mkdir(exist_ok=True)
        raw_frames = work / "raw_frames"
        if not raw_frames.exists():
            raw_frames.symlink_to(source / "raw_frames", target_is_directory=True)
        settings = self.options
        od_env = self.env.copy()
        od_env["TORCH_HOME"] = self.cfg["paths"]["opendelight_torch_home"]
        od_env["PATH"] = (
            str(Path(self.cfg["paths"]["opendelight_python"]).parent)
            + os.pathsep
            + od_env["PATH"]
        )
        mask_command = [
            self.cfg["paths"]["opendelight_python"],
            ROOT / "autohuman/reconstruct/hair_masks.py",
            "--source",
            source,
            "--output",
            work,
            "--dilation",
            settings["hair_dilation_pixels"],
        ]
        if int(settings.get("mask_version", 1)) in (2, 3):
            backend = self.cfg["paths"]["realdenseface_python"]
            rdf_env = self.env.copy()
            weights = ROOT / "models/realdenseface"
            rdf_env["PATH"] = str(Path(backend).parent) + os.pathsep + rdf_env["PATH"]
            flame_command = [
                backend,
                ROOT / "autohuman/reconstruct/flame_masks.py",
                "--source",
                source,
                "--output",
                work / "flame",
                "--rdf-root",
                ROOT / "external/RealDenseFace",
                "--weights",
                weights,
                "--regions",
                weights / "FLAME_masks.pkl",
            ]
            if int(settings["mask_version"]) == 3:
                flame_command += ["--fill-holes"]
                mask_command += ["--mask-version", "3"]
            self.stage(
                "frontal_flame_masks",
                flame_command,
                [work / "flame/manifest.json"],
                env=rdf_env,
            )
            mask_command += ["--flame-root", work / "flame", "--require-flame"]
        elif int(settings.get("mask_version", 1)) != 1:
            raise ValueError("Unsupported reconstruction mask version")
        self.stage("hair_masks", mask_command, [work / "manifest.json"], env=od_env)
        if self.request.get("masks_only"):
            write(source_record(self.job), {"stfr": str(source)})
            import numpy as np

            rows = read(work / "manifest.json")["frames"]
            indices = np.linspace(0, len(rows) - 1, min(12, len(rows)), dtype=int)
            examples = []
            for index in indices:
                name = rows[index]["name"]
                entry = {
                    "name": name,
                    "mask": artifact(work / "mask" / name),
                    "preview": artifact(work / "mask_preview" / name),
                }
                if int(settings.get("mask_version", 1)) in (2, 3):
                    entry["flame_mask"] = artifact(work / "flame/mask" / name)
                    mesh = work / "flame/mesh" / (Path(name).stem + ".obj")
                    if mesh.exists():
                        entry["flame_mesh"] = artifact(mesh)
                examples.append(entry)
            result = {
                "kind": "masks",
                "manifest": artifact(work / "manifest.json"),
                "contact_sheet": artifact(work / "mask_contact_sheet.jpg"),
                "examples": examples,
            }
            if int(settings.get("mask_version", 1)) in (2, 3):
                result["flame_contact_sheet"] = artifact(
                    work / "flame/contact_sheet.jpg"
                )
            self.state.update(
                status="ready", current_step=None, ended=utc(), result=result
            )
            self.save()
            return
        self.stage(
            "camera_calibration",
            [
                self.py,
                ROOT / "autohuman/reconstruct/upstream.py",
                "--mode",
                "calibrate",
                "--data-root",
                work,
                "--colmap-source",
                source,
            ],
            [work / ".autohuman/calibrate/complete.json"],
        )
        gs = ROOT / "autohuman/reconstruct/gs.py"
        iterations = int(settings["iterations"])
        checkpoint = work / f"recon/point_cloud/iteration_{iterations}/point_cloud.ply"
        self.stage(
            "no_hair_2dgs",
            [
                self.py,
                gs,
                "--stfr",
                self.stfr,
                "--mode",
                "train",
                "--alpha-weight",
                settings["alpha_loss_weight"],
                "-s",
                work,
                "-m",
                work / "recon",
                "--iterations",
                iterations,
                "--port",
                self.request["gs_port"],
                "--test_iterations",
                iterations,
                "--save_iterations",
                iterations,
            ],
            [checkpoint, work / "recon/cameras.json"],
        )
        mesh = work / f"recon/train/ours_{iterations}/fuse_post.ply"
        self.stage(
            "resolution_limited_mesh",
            [
                self.py,
                gs,
                "--stfr",
                self.stfr,
                "--mode",
                "export",
                "-s",
                work,
                "-m",
                work / "recon",
                "--iteration",
                iterations,
                "--skip_train",
                "--skip_test",
                "--mesh_res",
                settings["mesh_resolution"],
                "--target-mesh-bytes",
                settings.get("mesh_target_mb",5.0)*1000000,
                "--mesh-tolerance",
                settings.get("mesh_size_tolerance",.20),
                "--mesh-initial-resolution",
                settings.get("mesh_initial_resolution",384),
                "--mesh-max-resolution",
                settings.get("mesh_max_resolution",2048),
                "--num_cluster",
                "1",
            ],
            [mesh] + ([mesh.parent / "mesh_budget.json"] if settings["mesh_resolution"] == "auto" else []),
        )
        self.stage(
            "camera_and_mesh_export",
            [
                self.py,
                ROOT / "autohuman/reconstruct/format.py",
                "--workspace",
                work,
                "--mesh",
                mesh,
            ],
            [work / "2dgs_recon.obj", work / "transforms.json"],
        )
        for mode in ["refine", "canonical"]:
            command = [
                self.py,
                ROOT / "autohuman/reconstruct/upstream.py",
                "--mode",
                mode,
                "--data-root",
                work,
            ]
            if not settings.get("bald_edit", False):
                command.append("--no-bald-edit")
            self.stage(mode, command, [work / ".autohuman" / mode / "complete.json"])
        source = work
        write(
            source_record(self.job),
            {
                "stfr": str(source),
                "volume": artifact(source / "refinement/appearance.json"),
                "canonical": artifact(source / "register/fine_align/appearance.json"),
                "cameras": artifact(source / "transforms.json"),
            },
        )
        self.stage(
            "volume_orthographic_texture",
            [
                self.py,
                ROOT / "autohuman/reconstruct/scan.py",
                "--job",
                self.job,
                "--mesh",
                mesh,
                "--source",
                source,
            ],
            [
                scan_directory(self.job) / "manifest.json",
                scan_directory(self.job) / "scan.obj",
                scan_directory(self.job) / "scan.png",
            ],
        )
        write(
            stage / "outputs.json",
            {
                "source": artifact(source_record(self.job)),
                "identity_input": artifact(scan_directory(self.job) / "manifest.json"),
                "stages": self.state["stages"],
            },
        )
        self.state.update(
            status="ready",
            current_step=None,
            ended=utc(),
            result=read(scan_directory(self.job) / "manifest.json"),
        )
        self.save()


def work(job):
    with (job / ".server.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        runner = None
        try:
            runner = Preparation(job)
            gpu = (
                ROOT
                / ".tools"
                / ("autohuman_gpu_" + str(runner.request["device"]) + ".lock")
            )
            gpu.parent.mkdir(exist_ok=True)
            runner.state["current_step"] = "wait_gpu"
            runner.save()
            with gpu.open("a") as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                runner.run()
        except BaseException as exc:
            state = runner.state if runner else {"stages": {}}
            state.update(status="failed", error=str(exc), ended=utc())
            write(job / "status.json", state)
            traceback.print_exc()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["start", "status", "work"])
    p.add_argument("--job", required=True, type=Path)
    args = p.parse_args()
    job = args.job.resolve()
    if job.parent != ROOT / "runs/autohuman":
        raise ValueError("Job must be under runs/autohuman")
    if args.action != "status" and not (job / "request.json").is_file():
        raise FileNotFoundError(job / "request.json")
    if args.action == "work":
        work(job)
        return
    state = (
        read(job / "status.json")
        if (job / "status.json").exists()
        else {"status": "pending"}
    )
    if args.action == "start" and state.get("status") != "ready":
        pid = state.get("pid")
        running = False
        if pid:
            try:
                running = (
                    Path(f"/proc/{pid}/cmdline").read_bytes().find(str(job).encode())
                    >= 0
                    and Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
                )
            except FileNotFoundError:
                pass
        if not running:
            with (job / "server.log").open("a") as out:
                subprocess.Popen(
                    [sys.executable, __file__, "work", "--job", str(job)],
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            state = {**state, "status": "pending", "current_step": "starting"}
    print(__import__("json").dumps(state))


if __name__ == "__main__":
    main()

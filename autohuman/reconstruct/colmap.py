"""Resolve the STFR plan's SIFT switches against the installed COLMAP CLI."""
import os
from pathlib import Path
import re
import shutil
import subprocess


SIFT_SWITCHES = {
    "--FeatureExtraction.use_gpu": "--SiftExtraction.use_gpu",
    "--FeatureMatching.use_gpu": "--SiftMatching.use_gpu",
    "--FeatureMatching.guided_matching": "--SiftMatching.guided_matching",
}


def adapt_switches(arguments, help_text):
    advertised = set(re.findall(r"--[A-Za-z0-9_.]+", help_text))
    result = []
    for arg in arguments:
        if arg in SIFT_SWITCHES and arg not in advertised:
            legacy = SIFT_SWITCHES[arg]
            if legacy not in advertised:
                raise ValueError(f"This COLMAP build does not advertise {arg} or {legacy}")
            arg = legacy
        result.append(arg)
    return result


def colmap_command(command):
    """Use one executable both for the capability probe and for the actual job."""
    explicit = os.environ.get("AUTOHUMAN_COLMAP")
    executable = shutil.which(explicit or command[0])
    if not executable:
        raise FileNotFoundError("COLMAP is not executable; set AUTOHUMAN_COLMAP or PATH")
    prefix = []
    if explicit and (Path(executable).resolve().parents[1] / "conda-meta").is_dir():
        # Only isolate the separate COLMAP conda process, not STFR's Python or Torch.
        prefix = ["env", "-u", "LD_LIBRARY_PATH", "-u", "LD_PRELOAD", "QT_QPA_PLATFORM=offscreen"]
    command = [executable, *command[1:]]
    if any(arg in SIFT_SWITCHES for arg in command):
        help_text = subprocess.check_output([*prefix, executable, command[1], "-h"],
                                            stderr=subprocess.STDOUT, text=True, timeout=30)
        command = adapt_switches(command, help_text)
    return [*prefix, *command]

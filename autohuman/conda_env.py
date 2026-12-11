"""Resolve named Linux Conda environments, including in a non-interactive SSH session."""
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess


@lru_cache
def prefixes():
    conda = os.environ.get('CONDA_EXE') or shutil.which('conda')
    if not conda:
        conda = next((str(p) for name in ('miniconda3', 'miniforge3', 'anaconda3')
                      if (p := Path.home() / name / 'bin/conda').is_file()), None)
    if not conda:
        raise RuntimeError('Conda is not available; set CONDA_EXE in the server login environment')
    return [Path(p) for p in json.loads(subprocess.check_output([conda, 'env', 'list', '--json'], text=True))['envs']]


def python_for(name):
    matches = [p / 'bin/python' for p in prefixes() if p.name == name and (p / 'bin/python').is_file()]
    if len(matches) != 1:
        raise RuntimeError(f'Expected one Conda environment named {name!r}; found {len(matches)}. Check conda env list.')
    return str(matches[0])


def resolve_config(cfg, root, low_vram=False):
    if 'conda_envs' not in cfg:
        return cfg
    names = dict(cfg['conda_envs'])
    if low_vram:
        names['qwen'] = names['geo']
    envs = {k: python_for(v) for k, v in names.items()}
    paths = dict(cfg.get('paths', {}))
    for stage, profile in [('stfr','geo'), ('opendelight','geo'), ('reflectance','geo'),
                           ('realdenseface','rdf'), ('vlm','qwen')]:
        paths[stage+'_python'] = envs[profile]
    cache = str(root / Path(cfg.get('torch_home', 'models/torch')).expanduser())
    paths.update(stfr_torch_home=cache, opendelight_torch_home=cache)
    if not paths.get('colmap'):
        bundled = Path(envs['geo']).with_name('colmap')
        paths['colmap'] = str(bundled) if bundled.is_file() else 'colmap'
    return {**cfg, 'paths': paths, 'qwen_image': {**cfg['qwen_image'], 'python': envs['qwen']}}


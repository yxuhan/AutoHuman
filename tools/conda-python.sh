#!/bin/sh
# Non-interactive SSH sessions need not have Python or Conda on PATH.
set -eu
for conda in "${CONDA_EXE:-}" "$(command -v conda || :)" "$HOME/miniconda3/bin/conda" "$HOME/miniforge3/bin/conda" "$HOME/anaconda3/bin/conda"; do
    if [ -x "$conda" ]; then
        exec "$conda" run -n "$1" python -c '
import json, os, sys
keys = ("PATH", "TMPDIR", "XDG_CACHE_HOME", "TORCH_EXTENSIONS_DIR", "HF_HOME", "TRITON_CACHE_DIR", "CUDA_HOME", "MAX_JOBS")
print(json.dumps({"python": sys.executable, "env": {k: os.environ[k] for k in keys if k in os.environ}}))'
    fi
done
printf '%s\n' 'Conda not found in the SSH session; set CONDA_EXE.' >&2
exit 1

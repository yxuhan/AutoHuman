```powershell
& 'D:\UE_5.8\Engine\Binaries\ThirdParty\Python3\Win64\python.exe' `
  -u -B `
  'D:\PHD\Research\AutoHuman\run.py' `
  --name Subject01 `
  --video 'D:\Videos\subject.mov' `
  --bald `
  --eye-crease `
  --device 0
```


## Mesh export resolution
New runs default to two-pass automatic export of fuse_post.ply targeting 5 decimal MB.
Pass 1 uses mesh_initial_resolution=384. Pass 2 uses R2=R1*sqrt(target_bytes/first_bytes), rounded to 16 and clamped to [128,2048]. Both passes perform real TSDF extraction. No mask-area statistic is used. The closer result is kept; mesh_budget.json records both attempts, the selected actual resolution, and whether size is within 20% of target. The size is approximate, not a guarantee. Identity scan.obj retains its independent face-count and byte limits.

CLI: --mesh-resolution auto --mesh-target-mb 5
Manual override: --mesh-resolution 768 (one export, no automatic correction).
Settings: mesh_resolution, mesh_target_mb, mesh_initial_resolution, mesh_max_resolution, mesh_size_tolerance.
Use a new experiment name when changing saved request settings.

## Low-VRAM mode with Qwen APIs

Add `--low-vram` to run bald editing with `qwen-image-2.1-turbo` and skin/iris
selection with `qwen3.8-27b` on Alibaba Cloud Model Studio (Beijing).
The remaining stages keep WildCap FP32 checkpointing and STFR/native UV
one-view microbatches with gradient accumulation. `--bald` remains opt-in.
Without `--low-vram`, Qwen continues to use the existing local model configuration.

```powershell
$env:DASHSCOPE_API_KEY = '<your Beijing API key>'
& 'D:/UE_5.8/Engine/Binaries/ThirdParty/Python3/Win64/python.exe' `
  -u -B 'D:/PHD/Research/AutoHuman/run.py' `
  --name Subject01API --video 'D:/Videos/subject.mov' --bald --low-vram `
  --qwen_api_key $env:DASHSCOPE_API_KEY --device 0
```

`--qwen_api_key` defaults to `DASHSCOPE_API_KEY`. The key is transmitted to the
server through SSH stdin, inherited by task processes, and never saved in task
requests, YAML, manifests or logs. Supplying a literal key on the command line can
expose it in shell history/process listings; prefer the environment-variable default.
The server needs HTTPS access. The origin may be overridden with server-side
`DASHSCOPE_BASE_URL`; default: `https://dashscope.aliyuncs.com` (Beijing).
Use a key authorized for both models. Images leave the machine and API calls are billed.

The profile is `qwen-api-v3`, stored in the immutable request. It selects
`qwen3.8-27b` for skin/iris selection; `qwen-api-v2` used `qwen3.5-plus`. Use a NEW
job name when switching from `qwen-api-v2` or the `faithful-v1` offline profile so
previous model results are not reused. Resume v3 jobs with the same flags and
provide the key again. API failure never silently falls back to local Qwen.
Successful bald frames are cached by exact request content to avoid regenerating
completed views after a later view fails. Output dimensions are checked strictly.
Ambiguous network failures are not automatically retried to avoid duplicate billing.
Skin and iris retain the original multi-pass finite-candidate validation.

Commercial API results require quality acceptance; they are not guaranteed to match
local BF16 pixels or local Qwen3.5-9B selections. This change is not a physical
12GB VRAM / 8GB RAM end-to-end hardware certification.

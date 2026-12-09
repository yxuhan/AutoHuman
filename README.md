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

## Faithful low-VRAM mode

Add `--low-vram` to enable all faithful memory optimizations together:

```powershell
& 'D:\UE_5.8\Engine\Binaries\ThirdParty\Python3\Win64\python.exe' `
  -u -B 'D:\PHD\Research\AutoHuman\run.py' `
  --name Subject01LowVRAM --video 'D:\Videos\subject.mov' --bald --low-vram --device 0
```

The profile keeps BF16 Qwen weights, uses fine-grained CPU offload for bald editing
and layer CPU offload for skin/iris selection, checkpoints WildCap's FP32 UNet
blocks, and uses one-view texture microbatches with gradient accumulation to retain
the original effective batch and optimizer updates for STFR and native UV fitting.
It preserves image/UV resolutions, loss definitions, sampling steps and DDPS candidates.
It overrides `qwen_image.acceleration=int8` with unquantized BF16 for this job;
ordinary runs keep their existing configuration. `--bald` remains opt-in.

The mode is saved in the immutable task request. Repeat `--low-vram` (and `--bald`
if enabled) when resuming; use a new name to change modes. Existing jobs are not
silently converted. The setting is supported with `--geometry-only`, `--build-texture`
and `--masks-only`; only applicable stages run.

LJF stage measurements were below 12 GiB with this profile, but physical 12GB-card
end-to-end acceptance is still required. CPU offload trades latency and system RAM
for GPU memory; the measured BF16 bald process used about 36.8 GiB host RAM.
Checkpointing and floating-point accumulation may change final rounding; this is
not a promise of bitwise-identical optimization results for every input.

"""Two-pass TSDF mesh export: measure the first PLY, correct resolution once."""
import json
import math
from pathlib import Path
import shutil
import tempfile


def positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(name + ' must be finite and positive')
    return value

def corrected_resolution(resolution, actual_bytes, target_bytes, minimum=128, maximum=2048):
    positive(actual_bytes,'first mesh bytes');positive(target_bytes,'target mesh bytes')
    if minimum < 64 or maximum < minimum:
        raise ValueError('Invalid resolution bounds')
    predicted = resolution * math.sqrt(target_bytes/actual_bytes)
    return max(minimum,min(maximum,int(math.floor(predicted/16+.5))*16))

def export_with_budget(remaining, export_once, target_bytes, tolerance=.20,
                       minimum=128, maximum=2048, initial_resolution=384):
    """export_once receives normal upstream argv; geometry is always re-extracted."""
    target_bytes = positive(target_bytes,'target mesh bytes')
    if not 0 < tolerance < 1 or minimum < 64 or maximum < minimum or not minimum <= initial_resolution <= maximum:
        raise ValueError('Invalid mesh tolerance/resolution bounds')
    args = list(remaining)
    def value(*options):
        for option in options:
            if option in args: return args[args.index(option)+1]
        raise ValueError('Missing argument: '+options[0])
    source = Path(value('-s','--source_path'))
    model = Path(value('-m','--model_path'))
    iteration = int(value('--iteration'))
    index = args.index('--mesh_res')+1
    if args[index] != 'auto':
        raise ValueError('Automatic mesh exporter requires --mesh_res auto')
    if '--voxel_size' in args or '--unbounded' in args:
        raise ValueError('Auto resolution requires bounded TSDF with automatic voxel size')
    resolution = initial_resolution
    output = model/'train'/f'ours_{iteration}'
    output.mkdir(parents=True,exist_ok=True)
    attempts = []
    report = {'mode':'auto_two_pass','target_bytes':target_bytes,'tolerance':tolerance,
              'resolution_bounds':[minimum,maximum],'initial_resolution':initial_resolution,
              'scaling':'R2 = R1 * sqrt(target_bytes / first_PLY_bytes); rounded to 16 and bounded',
              'mask_occupancy_used':False}
    best = None
    # Temporary mesh snapshots prevent a worse later attempt from replacing the best one.
    with tempfile.TemporaryDirectory(prefix='mesh_budget_',dir=output) as temporary:
        temporary = Path(temporary)
        for number in range(2):
            argv = args.copy();argv[index]=str(resolution)
            print(f'MESH_BUDGET attempt={number+1} resolution={resolution} target={int(target_bytes)}',flush=True)
            export_once(argv)
            mesh = output/'fuse_post.ply'
            actual = mesh.stat().st_size
            if actual <= 0: raise ValueError('Extracted PLY is empty')
            error = abs(actual-target_bytes)/target_bytes
            attempts.append({'resolution':resolution,'bytes':actual,'relative_error':error})
            if best is None or error < best['relative_error']:
                best = attempts[-1]
                for name in ['fuse_post.ply','fuse.ply']:
                    if (output/name).is_file(): shutil.copy2(output/name,temporary/name)
            if number == 0:
                unconstrained = resolution*math.sqrt(target_bytes/actual)
                resolution = corrected_resolution(resolution,actual,target_bytes,minimum,maximum)
                report['second_resolution_unclamped'] = unconstrained
                report['second_resolution_clamped'] = not minimum <= unconstrained <= maximum
        for name in ['fuse_post.ply','fuse.ply']:
            if (temporary/name).is_file():shutil.copy2(temporary/name,output/name)
    report.update(attempts=attempts,selected=best,within_tolerance=best['relative_error']<=tolerance)
    (output/'mesh_budget.json').write_text(json.dumps(report,indent=2)+'\n')
    print('MESH_BUDGET_RESULT '+json.dumps(report['selected'])+
          f" within_tolerance={report['within_tolerance']}",flush=True)
    if not report['within_tolerance']:
        print('Mesh target was not reached within bounded attempts; retained closest extracted mesh. See mesh_budget.json.',flush=True)
    return report


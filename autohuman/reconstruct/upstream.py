"""Run selected public STFR plans without importing ICT/Wrap stages."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from autohuman.shared import ROOT,write
from autohuman.reconstruct.colmap import colmap_command
from autohuman.low_vram import requested, texture_command


def selected(name,mode):
    if mode=='preprocess':return name.startswith(('extract.','mat.'))
    if mode=='calibrate':return name.startswith('recon.colmap.')
    if mode=='refine':return name.startswith('refine.')
    if mode=='canonical':return name in ('reg.appearance','reg.coarse_align','reg.flame_fit','reg.canonical_space')
    raise ValueError(mode)


def set_colmap_inputs(step, source):
    paths = {"--image_path": source / "raw_frames"}
    if step["name"] == "recon.colmap.features":
        paths["--ImageReader.mask_path"] = source / "mask"
    command = step["command"]
    for option, folder in paths.items():
        index = command.index(option) + 1
        original = command[index]
        command[index] = str(folder)
        step["inputs"] = [str(folder) if path == original else path for path in step["inputs"]]


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['preprocess','calibrate','refine','canonical'],required=True)
    p.add_argument('--data-root',required=True,type=Path);p.add_argument('--video');p.add_argument('--plan',action='store_true')
    p.add_argument('--no-bald-edit',action='store_true')
    p.add_argument('--low-vram',action='store_true',default=requested())
    p.add_argument('--colmap-source',type=Path,help='Preprocessing directory with raw_frames and matting alpha in mask')
    a=p.parse_args()
    if a.colmap_source and a.mode!='calibrate':
        p.error('--colmap-source requires --mode calibrate')
    a.data_root=a.data_root.resolve()
    if a.colmap_source:
        a.colmap_source = a.colmap_source.resolve(strict=True)
        images = sorted((a.colmap_source / "raw_frames").glob("*.png"))
        if not images:
            p.error(f"No raw frames in {a.colmap_source / 'raw_frames'}")
        for image in images:
            mask = a.colmap_source / "mask" / image.name
            if not mask.is_file():
                p.error(f"Missing matting alpha: {mask}")
    if a.video:a.video=str(Path(a.video).resolve(strict=True))
    stfr=ROOT/'external/STFR';sys.path.insert(0,str(stfr))
    from pipeline_runtime import Step,Runner
    scripts={'preprocess':['extraction/run_extraction.py','matting/run_stage.py'],
        'calibrate':['reconstruction/run_reconstruction.py'],'refine':['refinement/run_refinement.py'],
        'canonical':['registration/run_registration.py']}
    steps=[]
    for script in scripts[a.mode]:
        argv=[sys.executable,str(stfr/script),'--data_root',str(a.data_root),'--device',os.environ.get('CUDA_VISIBLE_DEVICES', '0'),'--plan_json']
        if script.startswith('extraction/'):
            argv+=['--video_path',a.video,'--num_frame','80','--max_image_size','960']
        result=subprocess.run(argv,cwd=stfr,text=True,capture_output=True,check=True)
        for item in json.loads(result.stdout)['steps']:
            if not selected(item['name'],a.mode):continue
            if a.colmap_source and item['name'] in ('recon.colmap.features','recon.colmap.map'):
                set_colmap_inputs(item,a.colmap_source)
            if item['command'][0] == 'colmap':
                item['command'] = colmap_command(item['command'])
            item['cwd']=Path(item['cwd'])
            for field in ['inputs','outputs','reset','mkdir','code_inputs','mutable_inputs']:item[field]=list(map(Path,item[field]))
            if item['name']=='refine.select_views':
                selector=Path(__file__).with_name('select_calibrated_views.py').resolve()
                item['command'][2]=str(selector)
                item['code_inputs'].append(selector)
            if item['name']=='refine.volume_texture' and a.low_vram:
                item['command'] = texture_command(item['command'], 'volume')
                item['code_inputs'].extend([ROOT/'autohuman/reconstruct/texture_train.py', ROOT/'autohuman/low_vram.py'])
            if item['name']=='refine.volume_texture' and not a.no_bald_edit:
                wrapper = Path(__file__).with_name('bald_views.py').resolve()
                item['command'] = [sys.executable, '-u', str(wrapper), '--workspace',
                                   str(a.data_root), '--command', *item['command']]
                item['code_inputs'].extend([wrapper, wrapper.with_name('qwen_edit.py')])
            steps.append(Step(**item))
    if not steps:raise RuntimeError('Empty upstream plan: '+a.mode)
    if any('wrap' in s.name or 'ict' in s.name or 'texture_dataset' in s.name for s in steps):raise RuntimeError('ICT path is forbidden')
    if a.plan:
        print(json.dumps([{'name':s.name,'command':list(map(str,s.command)),'cwd':str(s.cwd)} for s in steps],indent=2));return
    # STFR archives stage outputs relative to the data root.
    workspace=a.data_root/'.autohuman'/a.mode
    state=Runner(a.data_root,stfr,True).run(steps,{'mode':a.mode})
    if state['status']!='succeeded':raise RuntimeError('Upstream subset did not succeed')
    write(workspace/'complete.json',{'status':'succeeded','steps':[s.name for s in steps]})


if __name__=='__main__':main()


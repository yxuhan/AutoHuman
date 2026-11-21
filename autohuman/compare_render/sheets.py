"""Identical OpenDelight homography and 4-column 768px presentation for all modalities."""
import hashlib
import json
from pathlib import Path
import subprocess
import os

import cv2
import numpy as np
from PIL import Image
from autohuman.shared import ROOT, read, server_settings

SIZE = 768
COLUMNS = 4
PRESENTATION_VERSION = 2
KINDS = ('captured', 'opendelight', 'ue_basecolor')
FILENAMES = dict(zip(KINDS, ('01_captured.png', '02_opendelight.png', '03_ue_basecolor.png')))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure_alignments(job, request, out):
    od_root = Path(request['views'][0]['opendelight']['path']).parent.parent
    directory = od_root / 'alignment'
    missing = any(not (directory / (v['name'] + '.json')).is_file() for v in request['views'])
    if missing:
        # Recover from the original edited RGB and matting, not raw source frames.
        job_request = read(job / 'request.json')
        cfg = server_settings(job_request)
        python = cfg['paths']['opendelight_python']
        device = str(job_request['device'])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, TORCH_HOME=cfg['paths']['opendelight_torch_home'])
        env['PATH'] = str(Path(python).parent) + os.pathsep + env.get('PATH', '')
        command = [python, '-u', str(ROOT/'autohuman/delight/opendelight_infer.py'),
                   '--data_root', str(od_root.parents[1]/'edited'), '--save_root', str(od_root.parent),
                   '--device', device, '--img_size', str(cfg['delight']['img_size']), '--alignment-only']
        with (out/'alignment_recovery.log').open('w') as stream:
            subprocess.run(command, cwd=ROOT/'external/OpenDelight', stdout=stream, stderr=subprocess.STDOUT,
                           env=env, check=True, timeout=600)
    result = {}
    for v in request['views']:
        p = directory/(v['name']+'.json');record=json.loads(p.read_text())
        if record['source_sha256']!=v['captured']['sha256'] or record['orig_size']!=[v['width'],v['height']]:
            raise ValueError('OpenDelight alignment belongs to another source frame')
        h=np.asarray(record['H'],float)
        if h.shape!=(3,3) or not np.isfinite(h).all() or abs(np.linalg.det(h))<1e-12:
            raise ValueError('Invalid OpenDelight alignment')
        # OpenDelight's destination quad uses [0,size], not [0,size-1].
        scaled=np.diag([SIZE/record['output_size'],SIZE/record['output_size'],1])@h
        result[v['name']]={'H_768':scaled.tolist(),'saved_alignment':str(p),
                            'alignment_sha256':digest(p),'provenance':record['provenance']}
    return result


def aligned_rgb(path, homography):
    with Image.open(path) as source:
        image=np.asarray(source.convert('RGBA')).astype(np.float32)
    # Same warp, float32 inputs, cubic interpolation and zero border as
    # OpenDelight synthetic.align_utils.align_face. One H serves all three images.
    warped=cv2.warpPerspective(image,np.asarray(homography,float),(SIZE,SIZE),flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_CONSTANT,borderValue=0).clip(0,255).astype(np.uint8)
    rgba=Image.fromarray(warped,'RGBA');background=Image.new('RGBA',(SIZE,SIZE),(45,45,45,255))
    background.alpha_composite(rgba)
    return background.convert('RGB')


def make_sheets(out, cells, kinds=KINDS):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=(len(cells)+COLUMNS-1)//COLUMNS
    if not rows:raise ValueError('Cannot create an empty comparison sheet')
    outputs={}
    for kind in kinds:
        grid=Image.new('RGB',(COLUMNS*SIZE,rows*SIZE),(45,45,45))
        for i,cell in enumerate(cells):
            tile=aligned_rgb(cell['images'][kind],cell['H_768'])
            grid.paste(tile,((i%COLUMNS)*SIZE,(i//COLUMNS)*SIZE))
        p=out/FILENAMES[kind];grid.save(p)
        outputs[kind]={'path':str(p),'sha256':digest(p),'width':grid.width,'height':grid.height}
    return {'presentation_version':PRESENTATION_VERSION,'tile_size':SIZE,'columns':COLUMNS,'rows':rows,
            'count':len(cells),'sheets':outputs,
            'cells':[{**c,'index':i,'row':i//COLUMNS,'column':i%COLUMNS} for i,c in enumerate(cells)]}

"""Any number of same-person face images -> constrained Qwen3.5 appearance selection."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from autohuman.shared import write as write_json
from autohuman.low_vram import requested, appearance_placement


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sheets(catalog, root, output):
    for key,cols in [('skin',8),('iris_colors',8)]:
        items=catalog[key]; cell=100
        im=Image.new('RGB',(cols*cell,math.ceil(len(items)/cols)*cell),'white');d=ImageDraw.Draw(im)
        for i,item in enumerate(items):
            x,y=i%cols*cell,i//cols*cell
            d.rectangle((x+3,y+3,x+cell-4,y+cell-25),fill=tuple(item['rgb_srgb_uint8']))
            d.text((x+8,y+cell-21),item['id'],fill='black')
        im.save(output/(key+'.png'))
    im=Image.new('RGB',(768,810),'white');d=ImageDraw.Draw(im)
    for i,name in enumerate(catalog['patterns']):
        with Image.open(root/(name+'.png')) as image:
            image=ImageOps.grayscale(image).convert('RGB')
            w,h=image.size;image=image.crop((int(.15*w),0,int(.9*w),int(.5*h)))
            image.thumbnail((250,245));im.paste(image,(i%3*256,i//3*270))
        d.text((i%3*256+8,i//3*270+248),name,fill='black')
    im.save(output/'iris_patterns.png')
    skin_map=catalog['skin_map'];size=skin_map['size']
    image=Image.new('RGB',(size,size));image.putdata([tuple(c) for c in skin_map['rgb_srgb_uint8']])
    image.resize((1024,512),Image.Resampling.BILINEAR).save(output/'skin_full_palette.png')


def fine_skin_candidates(catalog, coarse):
    """64 native samples within the chosen coarse cell, never interpolated RGB."""
    size=catalog['skin_map']['size']
    if size!=256:raise ValueError('Expected the native 256x256 skin map')
    left=int(coarse['u']*8)*32;top=int(coarse['v']*8)*32
    candidates=[]
    for row in range(8):
        for col in range(8):
            x,y=left+col*4+2,top+row*4+2
            candidates.append({'id':f'F{row*8+col:02d}',
                'u':(x+.5)/size,'v':(y+.5)/size,
                'rgb_srgb_uint8':catalog['skin_map']['rgb_srgb_uint8'][y*size+x]})
    return candidates


def fine_skin_sheet(candidates, output):
    image=Image.new('RGB',(960,960),'white');draw=ImageDraw.Draw(image)
    for i,item in enumerate(candidates):
        x,y=i%8*120,i//8*120
        draw.rectangle((x+3,y+3,x+116,y+94),fill=tuple(item['rgb_srgb_uint8']))
        draw.text((x+5,y+100),item['id'],fill='black')
    image.save(output/'skin_fine.png')


def validate(answer,catalog):
    required={'skin_id','iris_pattern','iris_primary_id','iris_secondary_id','iris_observable','reason'}
    if set(answer)!=required:raise ValueError('Wrong JSON fields')
    if answer['skin_id'] not in {v['id'] for v in catalog['skin']}:raise ValueError('Invalid skin ID')
    if type(answer['iris_observable']) is not bool:raise ValueError('iris_observable must be boolean')
    if not isinstance(answer['reason'],str):raise ValueError('reason must be a string')
    colors={v['id'] for v in catalog['iris_colors']}
    if answer['iris_observable']:
        if answer['iris_pattern'] not in catalog['patterns']:raise ValueError('Invalid iris pattern')
        if any(answer[k] not in colors for k in ('iris_primary_id','iris_secondary_id')):raise ValueError('Invalid iris color ID')
    elif any(answer[k] is not None for k in ('iris_pattern','iris_primary_id','iris_secondary_id')):
        raise ValueError('Unobservable iris must return null choices')
    return answer


PROMPT='''You are matching a person's appearance to a finite Unreal Engine MetaHuman catalogue.
Use the labelled ORIGINAL REFERENCE face photographs of the SAME person together as evidence.
The labelled CANDIDATE images show legal coarse skin swatches, legal iris color swatches, nine real UE iris-pattern renders,
and the FULL native continuous MetaHuman skin picker. The 64 S IDs locate regions of this picker; they are NOT character presets.
The iris PATTERN sheet is grayscale deliberately: use it ONLY for structure, never to infer reference iris color.
Choose the closest base skin tone, accounting for shadows, exposure and highlights. Compare forehead and cheeks;
ignore lips, beard, eyebrows, makeup, background and clothing. Do not infer ethnicity or use it as evidence.
Choose ONLY iris PATTERN, PRIMARY COLOR and SECONDARY COLOR. Do not change saturation, tint, pupil, cornea,
sclera, blend settings or rotation. Use the same choices for both eyes. Judge visible iris tissue, not pupil,
white sclera or reflections. Do not infer iris color from skin tone. If all eyes are closed or iris tissue is
too small/obscured to judge, set iris_observable=false and all three iris choices to null. Never invent detail.
Output ONLY one JSON object with EXACTLY these fields:
{"skin_id":"one Sxx ID","iris_pattern":"one Iris00x ID or null","iris_primary_id":"one Cxx ID or null",
"iris_secondary_id":"one Cxx ID or null","iris_observable":true,"reason":"short visible-evidence explanation"}.
No free RGB, UV numbers, extra fields or markdown. If both iris colors appear the same choose the same Cxx ID.
'''


def infer(model_path,photos,prompt,output,catalog,low_vram=False):
    if low_vram:
        from autohuman.qwen_api import generate_text, VISION_MODEL, api_key
        api_key()
        model_id = VISION_MODEL
        generate = generate_text
        prompt += ('\niris_observable=true requires ALL THREE iris choices to be valid catalogue IDs, '
                   'including the pattern. If any required iris choice cannot be judged, including '
                   'unresolved pattern structure, use false and null for ALL three. Never invent detail.')
    else:
        import torch
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        processor=AutoProcessor.from_pretrained(model_path,local_files_only=True)
        model=Qwen3_5ForConditionalGeneration.from_pretrained(model_path,dtype=torch.bfloat16,
            **appearance_placement(low_vram),attn_implementation='sdpa',local_files_only=True).eval()
        def generate(messages,limit):
            inputs=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                enable_thinking=False,return_dict=True,return_tensors='pt').to(model.device)
            with torch.inference_mode():tokens=model.generate(**inputs,max_new_tokens=limit,do_sample=False)
            return processor.batch_decode(tokens[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)[0]
        model_id = model.config._name_or_path
    photo_content=[]
    if not photos:raise ValueError('At least one same-person face image is required')
    for path in photos:
        photo_content.extend([{'type':'text','text':'ORIGINAL REFERENCE: face photograph of the same person'},
                              {'type':'image','image':str(path)}])
    observation=generate([{'role':'user','content':photo_content+[{'type':'text','text':
        'Observe ONLY the supplied original face photographs of the same person. Describe the apparent skin tone and visible iris color in one short paragraph. '
        'Distinguish dark pupil from iris. If iris detail or pattern cannot be resolved say so. No ethnicity inference, no candidate images are present.'}]}],240)
    (output/'source_observation.txt').write_text(observation)
    content=list(photo_content)
    for label,path in zip(('COARSE REGIONS OF NATIVE SKIN PICKER: S IDs','CANDIDATE IRIS COLORS: C IDs',
                           'CANDIDATE IRIS PATTERNS: Iris IDs, GRAYSCALE STRUCTURE ONLY',
                           'FULL CONTINUOUS NATIVE METAHUMAN SKIN PICKER, u left-to-right, v top-to-bottom'),
                          [output/n for n in ('skin.png','iris_colors.png','iris_patterns.png','skin_full_palette.png')]):
        content.extend([{'type':'text','text':label},{'type':'image','image':str(path)}])
    content.append({'type':'text','text':prompt+'\nSource-only observation (before any candidates were shown): '+observation})
    messages=[{'role':'user','content':content}]
    validation_errors=[]
    for attempt in range(2):
        response=generate(messages,700)
        (output/f'response_{attempt}.txt').write_text(response)
        try:
            start,end=response.find('{'),response.rfind('}')+1
            value=json.loads(response[start:end]);validate(value,catalog)
            break
        except (ValueError,TypeError) as error:
            validation_errors.append(str(error))
            (output/'validation_errors.json').write_text(json.dumps(validation_errors,indent=2))
            messages.append({'role':'assistant','content':response})
            messages.append({'role':'user','content':
                'Your previous response failed validation: '+str(error)+'. Correct this specific error. '
                'Return only the requested JSON object with exactly the original fields. '
                'iris_observable=true requires a pattern from '+json.dumps(catalog['patterns'])+
                ' and both iris colors from '+json.dumps([c['id'] for c in catalog['iris_colors']])+'. '
                'If any iris choice cannot be judged from visible evidence, set iris_observable=false '
                'and iris_pattern, iris_primary_id and iris_secondary_id ALL to null. Never invent detail.'})
    else:raise ValueError('VLM response failed JSON/selection validation: '+validation_errors[-1]+
                         '; see saved responses and validation_errors.json')
    coarse=next(s for s in catalog['skin'] if s['id']==value['skin_id'])
    candidates=fine_skin_candidates(catalog,coarse);fine_skin_sheet(candidates,output)
    fine_prompt=('Refine ONLY the base skin tone using all supplied original reference face photographs of the same person. '
        'The full continuous native MetaHuman skin picker is followed by 64 finer legal samples inside the previously '
        'selected region '+coarse['id']+'. Choose the closest fine sample, accounting for lighting, highlights and shadows. '
        'Do not infer ethnicity. Return ONLY {"skin_id":"one exact label from the F sheet"}. '
        'These are native color picker samples, not character presets. Source observation: '+observation)
    (output/'skin_fine_prompt.txt').write_text(fine_prompt)
    fine_content=list(photo_content)
    for label,path in [('FULL NATIVE SKIN PICKER',output/'skin_full_palette.png'),
                       ('FINE LEGAL SKIN SAMPLES WITH EXACT IDs',output/'skin_fine.png')]:
        fine_content.extend([{'type':'text','text':label},{'type':'image','image':str(path)}])
    fine_content.append({'type':'text','text':fine_prompt})
    fine_messages=[{'role':'user','content':fine_content}]
    for attempt in range(2):
        raw=generate(fine_messages,160)
        (output/f'skin_fine_response_{attempt}.txt').write_text(raw)
        try:
            parsed=json.loads(raw[raw.find('{'):raw.rfind('}')+1])
            if set(parsed)!={'skin_id'}:raise ValueError('Unexpected fine selection fields')
            fine=next((s for s in candidates if s['id']==parsed['skin_id']),None)
            if fine is None:raise ValueError('Fine skin ID is not in the native candidate set')
            coarse_answer=dict(value);value['skin_id']=fine['id']
            validate(value,{**catalog,'skin':candidates})
            return value,model_id,fine,{'coarse_selection':coarse_answer,'coarse_skin':coarse,
                'fine_candidates':candidates,'fine_prompt_sha256':sha(output/'skin_fine_prompt.txt')}
        except (ValueError,TypeError):
            fine_messages.extend([{'role':'assistant','content':raw},{'role':'user','content':
                'Invalid output. Return ONLY {"skin_id":"Fxx"}, choosing an exact label from: '+
                ', '.join(s['id'] for s in candidates)}])
    raise ValueError('VLM failed to choose a legal fine skin sample')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',nargs='+',required=True,help='Calibrated photographs of the same person')
    p.add_argument('--output',required=True);p.add_argument('--config',required=True)
    p.add_argument('--low-vram',action='store_true',default=requested())
    args=p.parse_args();cfg=yaml.safe_load(Path(args.config).read_text());settings=cfg['appearance']
    low_vram=args.low_vram or settings.get('low_vram',False)
    os.environ['CUDA_VISIBLE_DEVICES']=str(settings.get('device','0'))
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    catalog_root=ROOT/settings['catalog'];catalog_path=catalog_root/'catalog.json';catalog=json.loads(catalog_path.read_text())
    refs=[
        {'name':Path(path).name,'path':str(Path(path).resolve()),'sha256':sha(path),'role':f'reference_{i:03d}'}
        for i,path in enumerate(args.images)]
    write_json(out/'reference_views.json',refs)
    for ref in refs:
        with Image.open(ref['path']) as image:
            # Alpha is the existing foreground mask; retain the original observed RGB.
            image.convert('RGB').save(out/(ref['role']+'.png'))
    sheets(catalog,catalog_root,out)
    prompt=PROMPT
    (out/'prompt.txt').write_text(prompt)
    import fcntl
    lock_root=ROOT/'.tools';lock_root.mkdir(exist_ok=True)
    with (lock_root/('vlm_gpu_'+str(settings.get('device','0'))+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        answer,model,skin,refinement=infer(settings['model'],[out/(v['role']+'.png') for v in refs],prompt,out,catalog,low_vram=low_vram)
    validate(answer,{**catalog,'skin':refinement['fine_candidates']})
    colors={x['id']:x for x in catalog['iris_colors']}
    iris={'status':'predicted' if answer['iris_observable'] else 'unobservable_keep_engine_default',
          'pattern':answer['iris_pattern'],
          'primary':colors.get(answer['iris_primary_id']), 'secondary':colors.get(answer['iris_secondary_id'])}
    image=out/'skin_tone.png';size=int(cfg['skin_tone']['resolution'])
    Image.new('RGB',(size,size),tuple(skin['rgb_srgb_uint8'])).save(image)
    write_json(out/'manifest.json',{'status':'succeeded','mode':'qwen35_face_set_native_skin_v3',
        'skin_tone_image':str(image),'skin':skin,'iris':iris,'selection':answer,'references':refs,
        'catalog_sha256':sha(catalog_path),'prompt_sha256':sha(out/'prompt.txt'),'model':model,
        'model_config_sha256':None if low_vram else sha(Path(settings['model'])/'config.json'),
        'source_observation':(out/'source_observation.txt').read_text(),
        'skin_refinement':refinement,
        'skin_search':{'source':'UE GetSkinTone native continuous picker','export_resolution':[256,256],
                       'method':'8x8 coarse regions then 8x8 native samples within chosen region',
                       'effective_choices':4096,'free_rgb_or_uv':False},
        'generation':{'backend':'dashscope_api' if low_vram else 'local', 'dtype':None if low_vram else 'bfloat16','do_sample':False,'enable_thinking':False,'attention':None if low_vram else 'sdpa','low_vram':low_vram},
        'input_images':{p.name:sha(p) for p in [out/(v['role']+'.png') for v in refs]+[
            out/'skin.png',out/'iris_colors.png',out/'iris_patterns.png',out/'skin_full_palette.png',out/'skin_fine.png']}})
    print(json.dumps({'skin':skin,'iris':iris}),flush=True)


if __name__=='__main__':main()

"""Original alpha × fitted frontal FLAME mask × (1 − FaRL hair), in image space."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from autohuman.shared import ROOT,read,write,artifact
from autohuman.reconstruct.flame_region import combine_masks


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--dilation',type=int,default=1)
    p.add_argument('--flame-root',type=Path);p.add_argument('--require-flame',action='store_true')
    p.add_argument('--mask-version',type=int,choices=[2,3],default=2)
    args=p.parse_args()
    if args.require_flame and args.flame_root is None:p.error('--require-flame requires --flame-root')
    if args.mask_version==3 and args.flame_root is None:p.error('Version3 requires a filled FLAME mask')
    flame_records=None
    if args.flame_root:
        flame_manifest=read(args.flame_root/'manifest.json')
        if bool(flame_manifest.get('postprocess',{}).get('fill_holes',False))!=(args.mask_version==3):raise ValueError('FLAME hole-fill policy differs from mask version')
        flame_records={r['name']:r for r in flame_manifest['frames']}
        names={p.name for p in (args.source/'raw_frames').glob('*.png')}
        if set(flame_records)!=names:raise ValueError('FLAME fitting must cover every 2DGS source frame')
    import cv2,numpy as np,torch,facer
    from PIL import Image
    from ibug.face_detection import RetinaFacePredictor
    from ibug.face_alignment import FANPredictor
    detector=RetinaFacePredictor(threshold=.8,device='cuda:0',model=RetinaFacePredictor.get_model('resnet50'))
    aligner=FANPredictor(device='cuda:0',model=FANPredictor.get_model('2dfan2_alt'))
    parser=facer.face_parser('farl/lapa/448',device='cuda')
    output=args.output
    for folder in ['mask','hair','images','mask_preview']:(output/folder).mkdir(parents=True,exist_ok=True)
    records=[]
    for image_path in sorted((args.source/'raw_frames').glob('*.png')):
        rgb=np.asarray(Image.open(image_path).convert('RGB'));alpha=np.asarray(Image.open(args.source/'mask'/image_path.name).convert('L'))/255.
        if alpha.shape!=rgb.shape[:2]:raise ValueError('Source alpha resolution mismatch')
        boxes=detector(rgb[:,:,::-1].copy(),rgb=False)
        if len(boxes):
            landmarks,_=aligner(rgb[:,:,::-1].copy(),boxes,rgb=False)
            # Pick the largest detected face, never an unrelated bystander.
            scores=[np.ptp(l[:,0])*np.ptp(l[:,1]) for l in landmarks];lm=landmarks[int(np.argmax(scores))]
            kps=np.stack([lm[36:42].mean(0),lm[42:48].mean(0),lm[30],lm[48],lm[54]])
            tensor=facer.hwc2bchw(torch.from_numpy(rgb.copy())).cuda()
            with torch.inference_mode():seg=parser(tensor,{'points':torch.tensor(kps[None],device='cuda',dtype=torch.float32),'image_ids':torch.tensor([0],device='cuda')})['seg']['logits'].softmax(1)[0].argmax(0).cpu().numpy()
            hair=(seg==10).astype(np.uint8)
            if args.dilation:hair=cv2.dilate(hair,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*args.dilation+1,)*2))
            face_found=True
        else:
            # An unparsed frame cannot be certified hair-free; exclude it.
            hair=np.ones(alpha.shape,np.uint8);face_found=False
        flame=np.ones(alpha.shape,np.float64);flame_success=True
        if flame_records is not None:
            from autohuman.shared import sha
            row=flame_records[image_path.name]
            if row['source']['sha256']!=sha(image_path):raise ValueError('FLAME fit belongs to a different source image')
            info=row['artifacts']['mask']
            if sha(info['path'])!=info['sha256']:raise ValueError('FLAME mask modified after fitting')
            flame=np.asarray(Image.open(info['path']).convert('L'))/255.;flame_success=bool(row['success'])
            if not flame_success and flame.any():raise ValueError('Failed fit must produce an empty FLAME mask')
        masked=combine_masks(alpha,flame,hair)
        Image.fromarray(masked).save(output/'mask'/image_path.name)
        Image.fromarray(hair*255).save(output/'hair'/image_path.name)
        Image.fromarray(np.dstack([rgb,masked]),'RGBA').save(output/'images'/image_path.name)
        preview=(rgb*.22).astype(np.uint8);inside=masked>127;preview[inside]=rgb[inside]
        contours,_=cv2.findContours(inside.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(preview,contours,-1,(0,255,0),2)
        Image.fromarray(preview).save(output/'mask_preview'/image_path.name)
        records.append({'name':image_path.name,'face_found':face_found,'flame_fit_success':flame_success,
            'hair_pixels':int(hair.sum()),'remaining_pixels':int(inside.sum()),'source':artifact(image_path),
            'alpha':artifact(args.source/'mask'/image_path.name),
            **({'flame':flame_records[image_path.name]['artifacts']['mask']} if flame_records is not None else {})})
        print(image_path.name,records[-1]['hair_pixels'],'hair pixels; face',face_found,flush=True)
    if sum(r['remaining_pixels']>0 for r in records)<16:raise ValueError('Too few usable hair-free views')
    from PIL import ImageDraw
    picks=np.linspace(0,len(records)-1,min(12,len(records)),dtype=int);sheet=Image.new('RGB',(960,344*((len(picks)+3)//4)),(25,25,25));draw=ImageDraw.Draw(sheet)
    for i,k in enumerate(picks):
        pic=Image.open(output/'mask_preview'/records[k]['name']);pic.thumbnail((240,320));x=(i%4)*240;y=(i//4)*344
        sheet.paste(pic,(x,y));draw.text((x+4,y+323),records[k]['name'],fill='white')
    sheet.save(output/'mask_contact_sheet.jpg',quality=93)
    write(output/'manifest.json',{'version':args.mask_version if flame_records is not None else 1,
        'method':'original_alpha_times_frontal_FLAME_times_one_minus_FaRL_LaPa_hair' if flame_records is not None else 'original_alpha_times_one_minus_FaRL_LaPa_hair',
        'flame_manifest':artifact(args.flame_root/'manifest.json') if args.flame_root else None,
        'hair_class':10,'hair_dilation_pixels':args.dilation,'frames':records,
        'excluded_frames':[r['name'] for r in records if not r['face_found'] or not r['flame_fit_success'] or not r['remaining_pixels']]})


if __name__=='__main__':main()

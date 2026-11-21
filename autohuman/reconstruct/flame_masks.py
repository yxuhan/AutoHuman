"""Fit every source image with RealDenseFace and rasterize an ear-free FLAME mask."""
import argparse
import os
from pathlib import Path
import pickle
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from autohuman.shared import read,write,sha,artifact
from autohuman.reconstruct.flame_region import frontal_topology,fill_image_holes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--rdf-root',required=True,type=Path);p.add_argument('--weights',required=True,type=Path);p.add_argument('--regions',required=True,type=Path)
    p.add_argument('--camera-mode',choices=['native','calibrated'],default='native',help='Native RDF FOV search is the default for stable single-frame registration')
    p.add_argument('--fill-holes',action='store_true',help='Fill enclosed image-space holes after rendering, before alpha/hair multiplication')
    a=p.parse_args();a.rdf_root=a.rdf_root.resolve();a.weights=a.weights.resolve();a.source=a.source.resolve();a.output=a.output.resolve();a.regions=a.regions.resolve();a.output.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(a.rdf_root));os.chdir(a.rdf_root)
    import common.fix_chumpy
    import numpy as np,torch,cv2,nvdiffrast.torch as dr
    from PIL import Image,ImageDraw
    from camera import PerspectiveCamera
    from tracker import FLAMEConfig,FaceBoxConfig,RealDenseFaceInferenceConfig,RealDenseFaceInferencer,GNFlameOptimizer,GNFlameOptimizerConfig,load_fitting_config
    torch.set_grad_enabled(False)
    flame=FLAMEConfig(flame_model_path=str(a.weights/'flame/flame2023.pkl'),flame_assets_path=str(a.weights/'flame/flame_assets.npz'),num_expressions=100)
    config=load_fitting_config(str(a.rdf_root/'configs/fitting/single_image.yaml'),GNFlameOptimizerConfig,flame=flame,device='cuda:0')
    inferencer=RealDenseFaceInferencer(RealDenseFaceInferenceConfig(model_config_path=str(a.rdf_root/'configs/model/vitb.yaml'),
        model_weights_path=str(a.weights/'realdenseface/vitb.pth'),flame=flame,device='cuda:0',compile_model=False),
        FaceBoxConfig(model_weights_path=str(a.weights/'facebox/face_box.pth'),device='cuda:0'))
    optimizer=GNFlameOptimizer(config)
    regions=pickle.load(a.regions.open('rb'),encoding='latin1')
    ids,faces,topology=frontal_topology(optimizer.faces.cpu().numpy(),regions,len(optimizer.v_template))
    topology['post_render_hole_filling']=a.fill_holes
    triangles=torch.tensor(faces,device='cuda',dtype=torch.int32);context=dr.RasterizeCudaContext()
    for name in ['mask','mask_raw','overlay','fits','mesh']:(a.output/name).mkdir(exist_ok=True)
    write(a.output/'topology.json',{**topology,'source_vertex_ids':ids.tolist(),'faces':faces.tolist(),'regions':artifact(a.regions)})
    # Honor actual COLMAP intrinsics when available; a new video before COLMAP uses native RDF FOV search.
    cameras=read(a.source/'transforms.json') if a.camera_mode=='calibrated' and (a.source/'transforms.json').is_file() else None
    frames=sorted((a.source/'raw_frames').glob('*.png'))
    if not frames:raise ValueError('No source frames')
    signature={'frames':{f.name:sha(f) for f in frames},'regions':sha(a.regions),'topology_code':sha(Path(__file__).with_name('flame_region.py')),
        'fitting_code':sha(__file__),'model':sha(a.weights/'realdenseface/vitb.pth'),'flame_model':sha(flame.flame_model_path),
        'calibration':sha(a.source/'transforms.json') if cameras else None,'camera_mode':a.camera_mode,'fill_image_holes':a.fill_holes}
    manifest=a.output/'manifest.json'
    previous=read(manifest) if manifest.exists() else None
    if previous and previous['inputs']!=signature:raise ValueError('FLAME inputs changed; use a new experiment output')
    records={r['name']:r for r in previous['frames']} if previous else {}
    started=time.monotonic()
    last_identity=None
    for index,path in enumerate(frames):
        prior=records.get(path.name)
        if prior and prior.get('success') and all(Path(v['path']).exists() and sha(v['path'])==v['sha256'] for v in prior['artifacts'].values()):
            with np.load(prior['artifacts']['fit']['path']) as saved:last_identity=saved['identity'].copy()
            continue
        rgb=np.asarray(Image.open(path).convert('RGB'));h,w=rgb.shape[:2];row={'name':path.name,'source':artifact(path),'success':False}
        try:
            inference=inferencer.infer_image(rgb)
            if not np.isfinite(inference.vertex_coord).all():raise ValueError('Nonfinite RealDenseFace predictions')
            camera=None
            if cameras:
                if (int(cameras['w']),int(cameras['h']))!=(w,h):raise ValueError('Calibration/image size differs')
                camera=PerspectiveCamera(fov_y=2*np.arctan(h/(2*cameras['fl_y'])),rot=config.camera_rotation,pos=config.camera_position,width=w,height=h)
                camera.fov_x=2*np.arctan(w/(2*cameras['fl_x']));camera._cx=cameras['cx'];camera._cy=cameras['cy'];camera._update_projection_matrix()
            fit_errors=[];base_camera=camera
            # If neutral-identity registration diverges, retry the same frame from
            # the last successful identity, while re-solving its expression/pose/FOV.
            initializations=[None]+([last_identity] if last_identity is not None else [])
            for attempt,identity_init in enumerate(initializations):
                try:
                    fit=optimizer.fit_frame(inference,base_camera,init_identity=identity_init)
                    camera=base_camera if base_camera is not None else PerspectiveCamera(fov_y=np.radians(float(fit.camera_fov_y)),rot=config.camera_rotation,pos=config.camera_position,width=w,height=h)
                    full,_=optimizer.decode(fit);full=full.cpu().numpy()
                    if full.shape!=(5023,3) or not np.isfinite(full).all():raise ValueError('Invalid fitted FLAME vertices')
                    vertices=full[ids];tensor=torch.tensor(vertices,device='cuda',dtype=torch.float32)
                    clip=torch.nn.functional.pad(tensor,[0,1],value=1)@camera.get_full_proj.to('cuda').T
                    rast,_=dr.rasterize(context,clip[None],triangles,resolution=(h,w))
                    raw=(rast[0,:,:,3]>0).cpu().numpy();mask=fill_image_holes(raw) if a.fill_holes else raw
                    if mask.sum()<1000:raise ValueError('Empty frontal face projection')
                    break
                except (ValueError,RuntimeError) as error:
                    fit_errors.append(str(error))
                    if attempt+1==len(initializations):raise
            last_identity=fit.identity.cpu().numpy().copy()
            xy,_=camera.project_points(torch.tensor(full,device='cuda',dtype=torch.float32),in_viewport=True)
            xy=xy[:,:2].cpu().numpy()
            residual=np.linalg.norm(xy[ids]-inference.vertex_coord[ids],axis=1)
            # Preserve exact parameters, camera, decoded vertices and selected mesh for audit.
            np.savez_compressed(a.output/'fits'/(path.stem+'.npz'),identity=fit.identity.cpu().numpy(),x=fit.x.cpu().numpy(),
                full_vertices=full,frontal_vertices=vertices,faces=faces,source_vertex_ids=ids,
                projection=camera.get_full_proj.cpu().numpy(),projected_vertices=xy,
                predicted_vertices=inference.vertex_coord,image_size=np.array([w,h]))
            with (a.output/'mesh'/(path.stem+'.obj')).open('w') as stream:
                for v in vertices:stream.write('v '+' '.join(f'{x:.8g}' for x in v)+'\n')
                for face in faces:stream.write('f '+' '.join(str(int(i)+1) for i in face)+'\n')
            row.update(success=True,face_pixels=int(mask.sum()),holes_filled_pixels=int((mask&~raw).sum()),
                fitting_attempts=attempt+1,retry_errors=fit_errors,
                fit_median_residual_px=float(np.median(residual)),fit_p90_residual_px=float(np.quantile(residual,.9)),
                camera_source='COLMAP intrinsics, RealDenseFace fitted pose' if cameras else 'RealDenseFace FOV search and fitted pose',
                eye_geometry='original_FLAME_eyeballs',synthetic_caps=False,post_render_hole_filling=a.fill_holes)
        except Exception as exc:
            import traceback
            row['error']=str(exc);row['traceback']=traceback.format_exc();mask=np.zeros((h,w),bool);raw=mask.copy()
            print('FRAME FAILED',path.name,str(exc),flush=True)
        Image.fromarray(mask.astype(np.uint8)*255).save(a.output/'mask'/path.name)
        Image.fromarray(raw.astype(np.uint8)*255).save(a.output/'mask_raw'/path.name)
        tint=rgb.copy();tint[mask]=(rgb[mask]*.6+np.array([20,230,40])*.4).astype(np.uint8)
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(tint,contours,-1,(0,255,0),2)
        Image.fromarray(tint).save(a.output/'overlay'/path.name)
        row['artifacts']={name:artifact(a.output/name/path.name) for name in ['mask','mask_raw','overlay']}
        if row['success']:row['artifacts']['fit']=artifact(a.output/'fits'/(path.stem+'.npz'));row['artifacts']['mesh']=artifact(a.output/'mesh'/(path.stem+'.obj'))
        records[path.name]=row
        write(manifest,{'version':2 if a.fill_holes else 1,'inputs':signature,
            'method':'per_frame_RealDenseFace_frontal_FLAME_then_image_space_hole_fill' if a.fill_holes else 'per_frame_RealDenseFace_fit_then_semantic_frontal_FLAME_with_native_eyeballs',
            'postprocess':{'fill_holes':a.fill_holes,'background_connectivity':8,'before_alpha_and_hair':True},
            'topology':topology,'frames':[records[k] for k in sorted(records)],'elapsed_seconds':time.monotonic()-started})
        print(f'{index+1}/{len(frames)} {path.name} success={row["success"]} pixels={int(mask.sum())}',flush=True)
    successful=[r for r in records.values() if r['success']]
    # Representative fitted overlays at evenly spaced source views for rapid review.
    picks=np.linspace(0,len(frames)-1,min(12,len(frames)),dtype=int);thumb_w=240;thumb_h=320
    sheet=Image.new('RGB',(thumb_w*4, (thumb_h+24)*((len(picks)+3)//4)),(25,25,25));draw=ImageDraw.Draw(sheet)
    for i,k in enumerate(picks):
        path=frames[k];pic=Image.open(a.output/'overlay'/path.name).convert('RGB');pic.thumbnail((thumb_w,thumb_h))
        x=(i%4)*thumb_w;y=(i//4)*(thumb_h+24);sheet.paste(pic,(x,y));draw.text((x+4,y+thumb_h+3),path.name,fill='white')
    sheet.save(a.output/'contact_sheet.jpg',quality=93)
    if len(successful)<min(16,len(frames)):raise RuntimeError('Too few valid RealDenseFace fits; inspect per-frame failures')
    print('FLAME_MASKS_READY',len(successful),'/',len(frames),flush=True)


if __name__=='__main__':main()

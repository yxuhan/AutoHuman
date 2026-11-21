"""Match native body albedo to the final head material along the real fitted mesh seam."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy import sparse
from scipy.sparse.linalg import spsolve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from autohuman.support.mesh_utils import load_obj, rasterize


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rgb(path):
    data=np.asarray(Image.open(path).convert('RGBA'));image=data[:,:,:3].copy();valid=data[:,:,3]>0
    if not valid.any():raise ValueError('UV material capture is empty: '+str(path))
    if not valid.all():
        from scipy.ndimage import distance_transform_edt
        near=distance_transform_edt(~valid,return_distances=False,return_indices=True)
        image[~valid]=image[near[0][~valid],near[1][~valid]]
    return image
def linear(a):
    a=np.asarray(a,np.float64)/255
    return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def srgb(a):
    a=np.clip(a,0,1)
    return np.clip(np.rint(255*np.where(a<=.0031308,a*12.92,1.055*a**(1/2.4)-.055)),0,255).astype(np.uint8)


def sample(image,uv):
    h,w=image.shape[:2];x=np.clip(uv[:,0]*w-.5,0,w-1);y=np.clip((1-uv[:,1])*h-.5,0,h-1)
    x0,y0=np.floor(x).astype(int),np.floor(y).astype(int);x1,y1=np.minimum(x0+1,w-1),np.minimum(y0+1,h-1)
    dx,dy=x-x0,y-y0
    if image.ndim==3:dx,dy=dx[:,None],dy[:,None]
    return (image[y0,x0]*(1-dx)+image[y0,x1]*dx)*(1-dy)+(image[y1,x0]*(1-dx)+image[y1,x1]*dx)*dy


def vertex_uv(vertices,uv,faces,face_uv):
    # Native export has one UV for each render vertex, including seam splits.
    result=np.full((len(vertices),2),np.nan)
    result[faces.ravel()]=uv[face_uv.ravel()]
    if not np.isfinite(result).all():raise ValueError('Missing fitted mesh UVs')
    return result


def seam_pairs(head,body,cloth,tolerance=.08):
    hv,hu,hf,ht=head;bv,bu,bf,bt=body
    huv=vertex_uv(*head);buv=vertex_uv(*body)
    distance,index=cKDTree(hv).query(bv)
    keep=(distance<=tolerance)&(sample(cloth.astype(float),buv)<.01)
    bi=np.flatnonzero(keep)
    if len(bi)<12:raise ValueError(f'Only {len(bi)} shared skin vertices; cannot certify a continuous head/body seam')
    return bi,index[bi],buv,huv,distance[bi]


def smooth_field(vertices,faces,seam,values):
    # Weld positional seam splits before solving; UV islands must not disconnect the correction.
    _,inverse=np.unique(np.round(vertices/1e-4).astype(np.int64),axis=0,return_inverse=True)
    n=inverse.max()+1
    edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    weights=1/np.maximum(np.linalg.norm(vertices[edges[:,0]]-vertices[edges[:,1]],axis=1),.02)
    rows,cols=inverse[edges[:,0]],inverse[edges[:,1]]
    adjacency=sparse.coo_matrix((np.r_[weights,weights],(np.r_[rows,cols],np.r_[cols,rows])),shape=(n,n)).tocsr()
    adjacency.setdiag(0);degree=np.asarray(adjacency.sum(1)).ravel()
    lap=sparse.diags(degree)-adjacency
    global_shift=np.median(values,axis=0)
    fixed=np.unique(inverse[seam]);fixed_values=np.zeros((len(fixed),3))
    for i,node in enumerate(fixed):fixed_values[i]=values[inverse[seam]==node].mean(0)-global_shift
    free=np.setdiff1d(np.arange(n),fixed)
    result=np.zeros((n,3));result[fixed]=fixed_values
    screened=lap+sparse.diags(np.maximum(degree,.01)*.002)
    rhs=-screened[free][:,fixed]@fixed_values
    result[free]=spsolve(screened[free][:,free].tocsc(),rhs)
    return result[inverse]+global_shift


def metrics(body,head,buv,huv,bi,hi):
    errors=np.abs(sample(body.astype(float),buv[bi])-sample(head.astype(float),huv[hi])).mean(1)
    return {'samples':len(errors),'mean_rgb_error_8bit':float(errors.mean()),
            'median_rgb_error_8bit':float(np.median(errors)),'p95_rgb_error_8bit':float(np.percentile(errors,95))}


def generate(inputs,out):
    out.mkdir(parents=True,exist_ok=False)
    head=load_obj(inputs/'head.obj');body=load_obj(inputs/'body.obj')
    body_tile=int(np.floor(body[1][:,0].min()))
    bu=body[1].copy();bu[:,0]-=body_tile
    if np.any(bu<0) or np.any(bu>1):raise ValueError('Body UVs must occupy a single known UDIM tile')
    body=(body[0],bu,body[2],body[3])
    target=rgb(inputs/'head_diffuse.png');base=rgb(inputs/'body_native.png')
    if (inputs/'underwear_mask.png').is_file():
        packed=np.asarray(Image.open(inputs/'underwear_mask.png').convert('RGB'))
        settings=json.loads((inputs/'export.json').read_text())
        active=packed.copy()
        if not settings['show_top_underwear']:active[:,:,0]=0
        visible_cloth=cv2.resize(active.max(2),base.shape[1::-1],interpolation=cv2.INTER_NEAREST)>2
        if settings.get('native_top_underwear_disabled'):active[:,:,0]=0
        cloth=cv2.resize(active.max(2),base.shape[1::-1],interpolation=cv2.INTER_NEAREST)>2
        cloth_source='native T_Underwear_M RGB; top R conditional, lower-body G/B'
    else:
        # Paired captures are used only by independent synthetic regression fixtures.
        bare=rgb(inputs/'body_skin_only.png')
        cloth=np.max(np.abs(base.astype(float)-bare.astype(float)),axis=2)>2
        visible_cloth=cloth.copy()
        cloth_source='paired synthetic reference captures'
    cloth=cv2.dilate(cloth.astype(np.uint8),np.ones((15,15),np.uint8),iterations=1).astype(bool)
    visible_cloth=cv2.dilate(visible_cloth.astype(np.uint8),np.ones((15,15),np.uint8),iterations=1).astype(bool)
    base_linear=linear(base)
    native_valid=np.asarray(Image.open(inputs/'body_native.png').convert('RGBA'))[:,:,3]>0
    skin_reference=np.median(base_linear[native_valid&~cloth],axis=0)
    reference_chroma=np.linalg.norm(skin_reference-skin_reference.mean())
    if reference_chroma<1e-5:raise ValueError('Native skin reference is not distinguishable from neutral underwear')
    chroma=np.linalg.norm(base_linear-base_linear.mean(2,keepdims=True),axis=2)
    skin_fraction=np.clip(chroma/reference_chroma,0,1)
    pure_cloth=cloth&(skin_fraction<.01)
    # Extend the LOCAL skin across the garment mask. A single atlas median
    # creates a new colour step at the dilated mask edge (visible at the collar).
    from scipy.ndimage import distance_transform_edt
    skin_valid=native_valid&~cloth
    nearest_skin=distance_transform_edt(~skin_valid,return_distances=False,return_indices=True)
    underlying_skin=base_linear.copy()
    underlying_skin[cloth]=base_linear[nearest_skin[0][cloth],nearest_skin[1][cloth]]
    # Match the underlying skin along the ENTIRE stitched boundary. Clothing is
    # composited afterwards by UE, and must not remove constraints under its edge.
    bi,hi,buv,huv,dist=seam_pairs(head,body,np.zeros_like(cloth))
    visible=sample(visible_cloth.astype(float),buv[bi])<.01
    target_lin=sample(linear(target),huv[hi]);base_lin=sample(underlying_skin,buv[bi])
    gain=np.log(np.maximum(target_lin,.004))-np.log(np.maximum(base_lin,.004))
    field=smooth_field(body[0],body[2],bi,gain)
    size=base.shape[0]
    if base.shape[:2]!=(size,size):raise ValueError('Expected square body UV atlas')
    # OBJ UV V is bottom-up; rasterizer rows are image rows after this explicit flip.
    uv=body[1].copy();uv[:,1]=1-uv[:,1]
    ids,bary=rasterize(uv,body[3],size);valid=ids>=0
    correction=np.zeros((size,size,3),np.float32)
    f=body[2][ids[valid]]
    correction[valid]=(field[f]*bary[valid,:,None]).sum(1)
    gain_image=np.exp(correction)
    # BODY_BASECOLOR is the underlying skin, not the already composited garment.
    # Reconstruct its hidden part from nearby native skin. The engine's untouched
    # underwear RGBA/mask/normal layers will composite the original garment once.
    result_linear=underlying_skin*gain_image
    result=srgb(result_linear)
    # Pad chart boundaries to prevent lower mips sampling an unmatched atlas background.
    from scipy.ndimage import distance_transform_edt
    nearest=distance_transform_edt(~valid,return_distances=False,return_indices=True)
    result[~valid]=result[nearest[0][~valid],nearest[1][~valid]]
    before=metrics(srgb(underlying_skin),target,buv,huv,bi,hi);after=metrics(result,target,buv,huv,bi,hi)
    passed=after['median_rgb_error_8bit']<=3 and after['p95_rgb_error_8bit']<=12
    Image.fromarray(result).save(out/'body_diffuse.png')
    Image.fromarray((cloth*255).astype(np.uint8)).save(out/'clothing_mask.png')
    np.savez_compressed(out/'seam_samples.npz',body_uv=buv[bi[visible]],head_uv=huv[hi[visible]])
    report={'method':'native_bare_torso_head_neck_boundary_v6',
        'status':'succeeded' if passed else 'failed','head_diffuse_sha256':sha(inputs/'head_diffuse.png'),
        'inputs':{p.name:sha(p) for p in inputs.iterdir() if p.is_file()},
        'seam_before':before,'seam_after':after,'seam_validation_passed':passed,
        'all_stitched_samples':len(bi),'visible_skin_material_samples':int(visible.sum()),
        'shared_vertex_max_distance_cm':float(dist.max()),'clothing_pixels_preserved':int(pure_cloth.sum()),'clothing_mask_source':cloth_source,
        'native_underwear_preserved':True,
        'native_top_underwear_disabled':bool((inputs/'export.json').is_file() and json.loads((inputs/'export.json').read_text()).get('native_top_underwear_disabled')),
        'underwear_edge_method':'reconstruct underlying skin; retain original underwear RGBA/mask/normal layers without overrides',
        'head_diffuse_modified':False,'head_target':'final head diffuse sampled directly in its own UV space',
        'rgb_encoding':'sRGB; correction solved in linear-light log RGB',
        'output_sha256':sha(out/'body_diffuse.png'),'slots':['BODY_BASECOLOR'],'body_udim_u_offset':body_tile}
    (out/'manifest.json').write_text(json.dumps(report,indent=2))
    if not passed:raise ValueError(f'Body seam validation failed: {after}')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs');p.add_argument('--output')
    p.add_argument('--validate-output');p.add_argument('--actual')
    args=p.parse_args()
    if args.validate_output:
        out=Path(args.validate_output);samples=np.load(out/'seam_samples.npz')
        buv,huv=samples['body_uv'],samples['head_uv'];index=np.arange(len(buv))
        result=metrics(rgb(args.actual),rgb(out.parent/'inputs'/'head_diffuse.png'),buv,huv,index,index)
        result['passed']=result['median_rgb_error_8bit']<=3 and result['p95_rgb_error_8bit']<=12
        result['actual_capture_sha256']=sha(args.actual)
        (out/'actual_material_validation.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result))
    elif args.inputs and args.output:print(json.dumps(generate(Path(args.inputs),Path(args.output)),indent=2))
    else:p.error('Provide --inputs/--output or --validate-output/--actual')

if __name__=='__main__':main()

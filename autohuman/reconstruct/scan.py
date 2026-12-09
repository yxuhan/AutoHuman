"""High-resolution orthographic volume rendering and bounded-size Identity input."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from autohuman.shared import scan_directory
from autohuman.shared import ROOT,read,write,sha,artifact,canonical_transform,apply,write_obj


def projection_uv(vertices,half):
    import numpy as np
    return (np.asarray(vertices)[:,:2]+half)/(2*half)


def render_volume(vertices,faces,descriptor,resolution,half):
    import numpy as np,torch
    from pytorch3d.structures import Meshes
    from pytorch3d.renderer.mesh import rasterize_meshes
    from pytorch3d.ops import interpolate_face_attributes
    sys.path.insert(0,str(ROOT/'external/STFR'))
    from registration.volume_texture import VolumeTextureAppearance
    v=torch.tensor(np.asarray(vertices).copy(),dtype=torch.float32,device='cuda')
    f=torch.tensor(np.asarray(faces).copy(),dtype=torch.int64,device='cuda')
    # Canonical camera at +Z, looking toward -Z; x right, y up, smaller depth nearer.
    ndc=torch.stack([-v[:,0]/half,v[:,1]/half,2-v[:,2]],dim=1)
    pix,depth,bary,_=rasterize_meshes(Meshes(verts=[ndc],faces=[f]),image_size=resolution,faces_per_pixel=1,
        blur_radius=0,perspective_correct=False,cull_backfaces=False,
        bin_size=max(32,2**__import__('math').ceil(__import__('math').log2(resolution/16))),
        max_faces_per_bin=max(10000,len(f)))
    xyz=interpolate_face_attributes(pix,bary,v[f])[:,:,:,0].permute(0,3,1,2)
    valid=(pix[:,:,:,0]>=0)[:,None]
    appearance=VolumeTextureAppearance(descriptor,'cuda:0')
    rgb=appearance.render(xyz,valid,chunk_size=65536)
    ids=torch.unique(pix[pix>=0]).cpu().numpy()
    rgba=np.concatenate([np.rint(rgb[0].permute(1,2,0).cpu().numpy()*255).clip(0,255).astype(np.uint8),valid[0].permute(1,2,0).cpu().numpy().astype(np.uint8)*255],axis=2)
    return rgba,ids


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True,type=Path);p.add_argument('--mesh',required=True,type=Path);p.add_argument('--source',required=True,type=Path);a=p.parse_args()
    import numpy as np,open3d as o3d
    from PIL import Image
    settings=read(a.job/'request.json')['settings'];source=read(a.source/'refinement/appearance.json');canonical=read(a.source/'register/fine_align/appearance.json')
    frame=canonical_transform(source,canonical)
    out=scan_directory(a.job);out.mkdir(parents=True,exist_ok=True)
    mesh=o3d.io.read_triangle_mesh(str(a.mesh));mesh.remove_degenerate_triangles();mesh.remove_duplicated_triangles();mesh.remove_unreferenced_vertices()
    raw_vertices=np.asarray(mesh.vertices).copy();vertices=apply(raw_vertices,frame);faces=np.asarray(mesh.triangles).copy()
    descriptor={**canonical,'checkpoint':str((a.source/'register/fine_align'/canonical['checkpoint']).resolve()),'mesh':str(a.mesh.resolve())}
    write(out/'volume_appearance.json',descriptor)
    rgba,visible=render_volume(vertices,faces,out/'volume_appearance.json',int(settings['render_resolution']),float(settings['ortho_half_extent']))
    Image.fromarray(rgba,'RGBA').save(out/'scan.png');Image.fromarray(rgba[:,:,3]).save(out/'frontal_visible.png')
    selected=faces[visible] if settings['frontal_visible_geometry_only'] else faces
    uv=projection_uv(vertices,float(settings['ortho_half_extent']))
    selected=selected[((uv[selected]>=0)&(uv[selected]<=1)).all((1,2))]
    patch=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(selected));patch.remove_unreferenced_vertices()
    if len(patch.triangles)>settings['max_faces']:patch=patch.simplify_quadric_decimation(int(settings['max_faces']))
    cal=read(ROOT/'external/STFR/misc/metahuman_transform.json')
    # The known calibration file is shared mathematics, not an ICT template.
    if 'calibration' in cal:cal=cal['calibration']
    matrix=np.asarray(cal.get('matrix_4x4'),float) if cal.get('matrix_4x4') else np.eye(4)
    if not cal.get('matrix_4x4'):
        matrix[:3,:3]=float(cal['scale'])*np.asarray(cal['rotation']);matrix[:3,3]=cal['translation']
    attempts=[]
    for _ in range(6):
        v=np.asarray(patch.vertices);f=np.asarray(patch.triangles);uv=projection_uv(v,float(settings['ortho_half_extent']))
        write_obj(out/'scan.obj',apply(v,matrix),uv,f)
        size=(out/'scan.obj').stat().st_size;attempts.append({'faces':len(f),'vertices':len(v),'bytes':size})
        if size<=settings['max_obj_bytes']:break
        goal=max(1000,int(len(f)*settings['max_obj_bytes']/size*.92));patch=patch.simplify_quadric_decimation(goal)
    else:raise RuntimeError('Cannot meet Identity OBJ size budget')
    write_obj(out/'scan_canonical.obj',np.asarray(patch.vertices),uv,np.asarray(patch.triangles))
    write_obj(out/'scan_reconstruction.obj',apply(np.asarray(patch.vertices),np.linalg.inv(frame)),uv,np.asarray(patch.triangles))
    (out/'scan.mtl').write_text('newmtl volume_frontal\nKd 1 1 1\nmap_Kd scan.png\n')
    if len(patch.triangles)<1000:raise RuntimeError('Too little visible facial geometry')
    report={'scheme':2,'ict_geometry_used':False,'wrap_used':False,'mesh':artifact(out/'scan.obj'),'texture':artifact(out/'scan.png'),
        'raw_mesh':artifact(a.mesh),'source_appearance':artifact(a.source/'refinement/appearance.json'),
        'volume_checkpoint':artifact(Path(descriptor['checkpoint'])),'canonical_appearance':artifact(a.source/'register/fine_align/appearance.json'),
        'raw_to_canonical_matrix':frame.tolist(),'canonical_to_source_obj_matrix':matrix.tolist(),
        'source_obj_to_raw_matrix':np.linalg.inv(matrix@frame).tolist(),
        'orthographic':{'resolution':settings['render_resolution'],'half_extent':settings['ortho_half_extent'],'camera':'canonical +Z to -Z; +X right; +Y up','per_pixel_volume_queries':True},
        'size_control':{'export_resolution':(read(a.mesh.parent/'mesh_budget.json')['selected']['resolution'] if settings['mesh_resolution']=='auto' else settings['mesh_resolution']),'max_obj_bytes':settings['max_obj_bytes'],'attempts':attempts},
        'raw_vertices':len(raw_vertices),'raw_faces':len(faces),'visible_faces':len(visible),'input_vertices':len(patch.vertices),'input_faces':len(patch.triangles),
        'appearance_type':'observed volume RGB, not reflectance'}
    write(out/'manifest.json',report);print('SCAN_READY',len(patch.vertices),len(patch.triangles),size,flush=True)


if __name__=='__main__':main()

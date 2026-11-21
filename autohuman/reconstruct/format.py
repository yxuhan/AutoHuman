"""Export calibrated 2DGS geometry without the upstream fixed iteration path."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from autohuman.shared import read,write


def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',required=True,type=Path);p.add_argument('--mesh',required=True,type=Path);a=p.parse_args()
    import numpy as np,open3d as o3d
    mesh=o3d.io.read_triangle_mesh(str(a.mesh));mesh.remove_unreferenced_vertices()
    if not o3d.io.write_triangle_mesh(str(a.workspace/'2dgs_recon.obj'),mesh,write_vertex_normals=False,write_vertex_colors=False):raise RuntimeError('Mesh export failed')
    cameras=read(a.workspace/'recon/cameras.json');first=cameras[0]
    frames=[]
    for camera in cameras:
        matrix=np.eye(4);matrix[:3,:3]=camera['rotation'];matrix[:3,3]=camera['position']
        frames.append({'file_path':str(a.workspace/'raw_frames'/(camera['img_name']+'.png')),'transform_matrix':matrix.tolist()})
    write(a.workspace/'transforms.json',{'fl_x':first['fx'],'fl_y':first['fy'],'w':first['width'],'h':first['height'],
        'cx':first['width']/2,'cy':first['height']/2,'frames':frames})


if __name__=='__main__':main()

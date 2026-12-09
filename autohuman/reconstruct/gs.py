"""In-memory 2DGS adapter; never edit the upstream submodule."""
import argparse
from pathlib import Path
import runpy
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stfr',required=True,type=Path);p.add_argument('--mode',choices=['train','export'],required=True);p.add_argument('--alpha-weight',type=float,default=.05)
    p.add_argument('--target-mesh-bytes',type=float,default=5000000)
    p.add_argument('--mesh-tolerance',type=float,default=.20)
    p.add_argument('--mesh-min-resolution',type=int,default=128)
    p.add_argument('--mesh-max-resolution',type=int,default=2048)
    p.add_argument('--mesh-initial-resolution',type=int,default=384)
    args,remaining=p.parse_known_args()
    gs=args.stfr/'reconstruction/2d-gaussian-splatting';sys.path.insert(0,str(gs))
    import torch
    from scene.cameras import Camera
    from scene import Scene
    original=Camera.__init__
    def init(self,*a,**kw):
        original(self,*a,**kw)
        if self.gt_alpha_mask is None:raise RuntimeError('Direct geometry requires explicit no-hair alpha')
        self.original_image=self.original_image*self.gt_alpha_mask.to(self.original_image)
        self.valid_alpha_mask=bool((self.gt_alpha_mask>.5).any().item())
    Camera.__init__=init
    cameras=Scene.getTrainCameras
    def valid_cameras(self,*a,**kw):
        usable=[c for c in cameras(self,*a,**kw) if c.valid_alpha_mask]
        if len(usable)<16:raise RuntimeError('Insufficient valid no-hair cameras')
        return usable
    Scene.getTrainCameras=valid_cameras
    script=gs/('train.py' if args.mode=='train' else 'render.py');sys.argv=[str(script),*remaining]
    if args.mode=='train':
        source=script.read_text();anchor='total_loss = loss + dist_loss + normal_loss'
        if source.count(anchor)!=1:raise RuntimeError('Upstream 2DGS training changed; alpha adapter must be reviewed')
        term=f" + {args.alpha_weight!r} * torch.nn.functional.binary_cross_entropy(render_pkg['rend_alpha'].clamp(1e-6,1-1e-6), viewpoint_cam.gt_alpha_mask.cuda().clamp(0,1))"
        exec(compile(source.replace(anchor,anchor+term),str(script),'exec'),{'__name__':'__main__','__file__':str(script)})
    else:
        def export_once(argv):
            import gc
            sys.argv=[str(script),*argv]
            runpy.run_path(str(script),run_name='__main__')
            gc.collect();torch.cuda.empty_cache()
        if '--mesh_res' in remaining and remaining[remaining.index('--mesh_res')+1]=='auto':
            from autohuman.reconstruct.mesh_budget import export_with_budget
            export_with_budget(remaining,export_once,args.target_mesh_bytes,args.mesh_tolerance,
                               args.mesh_min_resolution,args.mesh_max_resolution,args.mesh_initial_resolution)
        else:
            export_once(remaining)


if __name__=='__main__':main()

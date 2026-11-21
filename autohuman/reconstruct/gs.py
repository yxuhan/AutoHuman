"""In-memory 2DGS adapter; never edit the upstream submodule."""
import argparse
from pathlib import Path
import runpy
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--stfr',required=True,type=Path);p.add_argument('--mode',choices=['train','export'],required=True);p.add_argument('--alpha-weight',type=float,default=.05)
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
    else:runpy.run_path(str(script),run_name='__main__')


if __name__=='__main__':main()

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('body_texture_test',ROOT/'autohuman/support/body_texture.py')
body=importlib.util.module_from_spec(spec);spec.loader.exec_module(body)


def grid(path,z0):
    n=16;lines=[]
    for j in range(n+1):
        for i in range(n+1):lines.append(f'v {i/n*2-1} 0 {z0+j/n}')
    for j in range(n+1):
        for i in range(n+1):lines.append(f'vt {i/n} {j/n}')
    for j in range(n):
        for i in range(n):
            a=j*(n+1)+i+1;b=a+1;c=a+n+1;d=c+1
            lines.extend([f'f {a}/{a} {b}/{b} {d}/{d}',f'f {a}/{a} {d}/{d} {c}/{c}'])
    path.write_text('\n'.join(lines))


class BodyTextureTests(unittest.TestCase):
    def test_obj_uv_and_image_row_convention(self):
        image=np.array([[[255,0,0],[0,255,0]],[[0,0,255],[255,255,255]]])
        np.testing.assert_array_equal(body.sample(image,np.array([[.25,.75]])),[[255,0,0]])

    def test_real_seam_constraint_and_clothing_preservation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);inputs=root/'inputs';inputs.mkdir();grid(inputs/'head.obj',1);grid(inputs/'body.obj',0)
            Image.new('RGB',(64,64),(160,110,80)).save(inputs/'head_rendered.png')
            Image.new('RGB',(64,64),(160,110,80)).save(inputs/'head_diffuse.png')
            base=np.full((64,64,3),(95,65,50),np.uint8);bare=base.copy();base[40:55,20:45]=100
            Image.fromarray(base).save(inputs/'body_native.png');Image.fromarray(bare).save(inputs/'body_skin_only.png')
            report=body.generate(inputs,root/'output')
            self.assertTrue(report['seam_validation_passed']);self.assertTrue(report['native_underwear_preserved'])
            self.assertEqual(report['slots'],['BODY_BASECOLOR'])
            self.assertLess(report['seam_after']['median_rgb_error_8bit'],2)
            result=np.asarray(Image.open(root/'output/body_diffuse.png'))
            # The garment is retained by the native material; the generated atlas
            # must contain skin underneath it, so toggling clothing remains valid.
            np.testing.assert_allclose(result[42:52,22:42],np.broadcast_to([160,110,80],(10,20,3)),atol=2)

    def test_no_shared_seam_fails_instead_of_uniform_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);grid(root/'head.obj',10);grid(root/'body.obj',0)
            with self.assertRaisesRegex(ValueError,'shared skin vertices'):
                body.seam_pairs(body.load_obj(root/'head.obj'),body.load_obj(root/'body.obj'),np.zeros((16,16),bool))

    def test_feathered_underwear_has_no_old_skin_colour_halo(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);inputs=root/'inputs';inputs.mkdir();grid(inputs/'head.obj',1);grid(inputs/'body.obj',0)
            target=np.array([160,110,80],np.uint8);skin=np.array([95,65,50],np.uint8);fabric=np.array([100,100,100],np.uint8)
            Image.new('RGB',(64,64),tuple(target)).save(inputs/'head_diffuse.png')
            bare=np.broadcast_to(skin,(64,64,3)).copy();base=bare.copy()
            half=body.srgb((body.linear(skin)+body.linear(fabric))*.5)
            base[40:56,20:46]=half;base[44:52,24:42]=fabric
            Image.fromarray(base).save(inputs/'body_native.png');Image.fromarray(bare).save(inputs/'body_skin_only.png')
            body.generate(inputs,root/'output')
            result=np.asarray(Image.open(root/'output/body_diffuse.png'))
            expected=body.srgb((body.linear(target)+body.linear(fabric))*.5)
            composited=body.srgb((body.linear(result[41,21])+body.linear(fabric))*.5)
            self.assertLess(np.max(np.abs(composited.astype(float)-expected)),3)
            np.testing.assert_allclose(result[47,30],target,atol=2)

    def test_native_body_udim_1002_is_sampled_in_its_own_tile(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);inputs=root/'inputs';inputs.mkdir();grid(inputs/'head.obj',1);grid(inputs/'body.obj',0)
            path=inputs/'body.obj';lines=[]
            for line in path.read_text().splitlines():
                parts=line.split()
                if parts[0]=='vt':line=f'vt {float(parts[1])+1} {parts[2]}'
                lines.append(line)
            path.write_text('\n'.join(lines))
            for name,color in [('head_diffuse.png',(160,110,80)),('body_native.png',(95,65,50)),('body_skin_only.png',(95,65,50))]:
                Image.new('RGB',(64,64),color).save(inputs/name)
            report=body.generate(inputs,root/'output')
            self.assertEqual(report['body_udim_u_offset'],1)
            self.assertLess(report['seam_after']['p95_rgb_error_8bit'],1)

    def test_local_skin_variation_does_not_step_at_garment_mask(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);inputs=root/'inputs';inputs.mkdir();grid(inputs/'head.obj',1);grid(inputs/'body.obj',0)
            x=np.arange(128)[None,:,None]/127
            bare=np.broadcast_to(np.rint(np.array([95,65,50])+x*np.array([80,40,20])),(128,128,3)).astype(np.uint8).copy()
            base=bare.copy();base[40:90,10:22]=100
            for name,image in [('head_diffuse.png',bare),('body_native.png',base),('body_skin_only.png',bare)]:
                Image.fromarray(image).save(inputs/name)
            body.generate(inputs,root/'output')
            result=np.asarray(Image.open(root/'output/body_diffuse.png')).astype(float)
            # Mask dilation starts at x=3. A global median fill creates a visible
            # step here even though no geometric seam metric detects it.
            self.assertLess(np.max(np.abs(result[60,3]-result[60,2])),3)

    def test_native_bare_capture_keeps_skin_under_top_wardrobe_mask(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);inputs=root/'inputs';inputs.mkdir();grid(inputs/'head.obj',1);grid(inputs/'body.obj',0)
            x=np.arange(128)[None,:,None]/127
            bare=np.broadcast_to(np.rint(np.array([95,65,50])+x*np.array([80,40,20])),(128,128,3)).astype(np.uint8).copy()
            for name in ('head_diffuse.png','body_native.png'):Image.fromarray(bare).save(inputs/name)
            mask=np.zeros_like(bare);mask[40:90,20:90,0]=255
            Image.fromarray(mask).save(inputs/'underwear_mask.png')
            (inputs/'export.json').write_text(json.dumps({'show_top_underwear':True,'native_top_underwear_disabled':True}))
            report=body.generate(inputs,root/'output')
            result=np.asarray(Image.open(root/'output/body_diffuse.png'))
            np.testing.assert_allclose(result[45:85,25:85],bare[45:85,25:85],atol=1)
            self.assertTrue(report['native_top_underwear_disabled'])

if __name__=='__main__':unittest.main()

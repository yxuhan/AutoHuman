"""Calibrated camera composition must preserve pixels through handedness changes."""
from pathlib import Path
import unittest
import json
import tempfile
import zipfile
import numpy as np
from PIL import Image

from autohuman.compare_render.camera import camera_ue
from autohuman.compare_render.sheets import make_sheets
from autohuman.compare_render import run as module


class CameraTests(unittest.TestCase):
    def test_projection_survives_calibration_import_reflection_and_character_transform(self):
        calibration={'scale':100,'rotation':[[0,0,1],[1,0,0],[0,1,0]],'translation':[3,4,150]}
        source_to_character=np.array([[0,-2,0,5],[-2,0,0,10],[0,0,2,12],[0,0,0,1]],float)
        c2w=np.eye(4);c2w[:3,3]=[1,2,3]
        c=camera_ue(c2w,source_to_character,calibration)
        points=np.array([[.1,.2,1],[-.3,.1,2],[0,-.2,.7]])
        world=points+c2w[:3,3]
        obj=100*world@np.array(calibration['rotation']).T+calibration['translation']
        character=obj@source_to_character[:3,:3].T+source_to_character[:3,3]
        delta=character-c['position_cm']
        fx,fy,cx,cy=800,820,341,479
        actual=np.column_stack([fx*(delta@c['right'])/(delta@c['forward'])+cx,
                                cy-fy*(delta@c['up'])/(delta@c['forward'])])
        expected=np.column_stack([fx*points[:,0]/points[:,2]+cx,cy+fy*points[:,1]/points[:,2]])
        np.testing.assert_allclose(actual,expected,atol=1e-10)

    def test_missing_import_reflection_and_nonuniform_scale_are_rejected(self):
        calibration={'scale':100,'rotation':np.eye(3).tolist(),'translation':[0,0,0]}
        with self.assertRaisesRegex(ValueError,'handedness'):
            camera_ue(np.eye(4),np.eye(4),calibration)
        invalid=np.diag([1,-1,2,1])
        with self.assertRaisesRegex(ValueError,'uniform'):
            camera_ue(np.eye(4),invalid,calibration)

    def test_comparison_bundle_preserves_full_resolution_source_pixels(self):
        with tempfile.TemporaryDirectory() as d:
            job=Path(d)/'Subject';out=job/'compare_render';out.mkdir(parents=True)
            source=job/'source.png';render=job/'render.png'
            Image.new('RGBA',(40,60),(120,80,60,255)).save(source)
            Image.new('RGBA',(40,60),(110,75,55,255)).save(render)
            edited=job/'views/edited/00001.png';edited.parent.mkdir(parents=True);Image.new('RGB',(40,60),(150,100,80)).save(edited)
            delight=job/'views/results/opendelight/delight/00001.png';delight.parent.mkdir(parents=True);delight.write_bytes(source.read_bytes())
            view={'name':'00001','width':40,'height':60,'source_frame':'00001.png',
                  'camera_ue':{'forward':[0,-1,0]},
                  'captured':module.artifact(source),'opendelight':module.artifact(delight)}
            request={'job':'Subject','render_mode':'unlit','views':[view]}
            module.write(out/'input.json',request)
            report={'input_manifest_sha256':module.sha(out/'input.json'),
                    'frames':{'00001':{'sha256':module.sha(render)}}}
            archive=out/'ue_renders.zip'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('ue_report.json',json.dumps(report));z.write(render,'renders/00001.png')
            alignment = delight.parents[1] / 'alignment/00001.json'
            module.write(alignment, {'H': np.eye(3).tolist(), 'output_size': 768,
                         'orig_size': [40, 60], 'source_sha256': module.sha(edited),
                         'provenance': 'original_OpenDelight_inference'})
            result=module.finish(job,out)
            self.assertEqual(module.read(out/'manifest.json')['cells'][0]['alignment_sha256'], module.sha(alignment))
            self.assertEqual(result['views'],1)
            self.assertEqual(module.sha(out/'captured/00001.png'),module.sha(source))
            self.assertEqual(module.sha(out/'ue_basecolor/00001.png'),module.sha(render))
            self.assertFalse((out/'triptychs').exists())
            self.assertFalse((out/'overview.jpg').exists())
            with zipfile.ZipFile(result['bundle']['path']) as z:
                self.assertNotIn('index.html',z.namelist())
                self.assertIn('captured/00001.png',z.namelist())
            for sheet in module.read(out/'manifest.json')['sheets'].values():
                with Image.open(sheet['path']) as im:self.assertEqual(im.size,(3072,768))

    def test_three_sheet_cell_order_and_shared_transform(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cells=[]
            for i in range(5):
                p=root/(str(i)+'.png');Image.new('RGBA',(64,64),(20+i*30,40,90,255)).save(p)
                cells.append({'frame':str(i),'H_768':[[12,0,0],[0,12,0],[0,0,1]],
                              'images':{kind:str(p) for kind in ('captured','opendelight','ue_basecolor')}})
            layout=make_sheets(root/'grids',cells)
            self.assertEqual((layout['columns'],layout['rows'],layout['count']),(4,2,5))
            arrays=[]
            for v in layout['sheets'].values():
                with Image.open(v['path']) as im:
                    self.assertEqual(im.size,(3072,1536));arrays.append(np.asarray(im))
            np.testing.assert_array_equal(arrays[0],arrays[1]);np.testing.assert_array_equal(arrays[0],arrays[2])
            np.testing.assert_array_equal(arrays[0][100,100],[20,40,90])
            np.testing.assert_array_equal(arrays[0][868,100],[140,40,90])
            np.testing.assert_array_equal(arrays[0][868,868],[45,45,45])


if __name__=='__main__':unittest.main()

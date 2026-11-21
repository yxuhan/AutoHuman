import importlib.util
import unittest
import tempfile
import json
import sys
from types import SimpleNamespace
from unittest import mock
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('appearance_test',ROOT/'autohuman/support/appearance.py')
appearance=importlib.util.module_from_spec(spec);spec.loader.exec_module(appearance)


class AppearanceTests(unittest.TestCase):
    def setUp(self):
        self.catalog={'skin':[{'id':'S00'}],'iris_colors':[{'id':'C00'}],'patterns':['Iris001']}
        self.answer={'skin_id':'S00','iris_pattern':'Iris001','iris_primary_id':'C00',
                     'iris_secondary_id':'C00','iris_observable':True,'reason':'visible iris'}

    def test_only_existing_candidates_accepted(self):
        appearance.validate(self.answer,self.catalog)
        with self.assertRaises(ValueError):appearance.validate({**self.answer,'skin_id':'#ad9988'},self.catalog)
        with self.assertRaises(ValueError):appearance.validate({**self.answer,'iris_pattern':'Iris999'},self.catalog)

    def test_unobservable_does_not_invent_a_selection(self):
        self.answer.update(iris_observable=False)
        with self.assertRaises(ValueError):appearance.validate(self.answer,self.catalog)
        self.answer.update(iris_pattern=None,iris_primary_id=None,iris_secondary_id=None)
        appearance.validate(self.answer,self.catalog)

    def test_unrequested_material_parameters_rejected(self):
        with self.assertRaises(ValueError):appearance.validate({**self.answer,'global_saturation':1},self.catalog)

    def test_fine_samples_use_native_pixels_and_stay_in_selected_region(self):
        pixels=[[x,y,0] for y in range(256) for x in range(256)]
        catalog={'skin_map':{'size':256,'rgb_srgb_uint8':pixels}}
        samples=appearance.fine_skin_candidates(catalog,{'id':'S04','u':.5625,'v':.0625})
        self.assertEqual(len(samples),64)
        self.assertEqual(len({s['id'] for s in samples}),64)
        self.assertEqual(samples[0]['rgb_srgb_uint8'],[130,2,0])
        for sample in samples:
            self.assertTrue(.5<sample['u']<.625 and 0<sample['v']<.125)
            x,y=int(sample['u']*256),int(sample['v']*256)
            self.assertEqual(sample['rgb_srgb_uint8'],pixels[y*256+x])

    def test_single_and_many_photos_reach_every_model_query_without_truncation(self):
        import torch
        for count in (1,5):
            with self.subTest(count=count),tempfile.TemporaryDirectory() as d:
                photos=[Path(d)/f'person_{i}.png' for i in range(count)]
                messages=[]
                responses=iter(['Visible skin and dark brown iris.',json.dumps(self.answer),'{"skin_id":"F20"}'])
                class Inputs(dict):
                    def to(self,device):return self
                def template(value,**kwargs):
                    messages.append(value)
                    return Inputs(input_ids=torch.ones((1,2),dtype=torch.long))
                processor=SimpleNamespace(apply_chat_template=template,batch_decode=lambda *a,**k:[next(responses)])
                model=SimpleNamespace(device='cpu',config=SimpleNamespace(_name_or_path='test_model'),
                    generate=lambda **kwargs:torch.ones((1,3),dtype=torch.long))
                model.eval=lambda:model
                module=SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=lambda *a,**k:processor),
                    Qwen3_5ForConditionalGeneration=SimpleNamespace(from_pretrained=lambda *a,**k:model))
                catalog={**self.catalog,'skin':[{'id':'S00','u':.0625,'v':.0625}],
                    'skin_map':{'size':256,'rgb_srgb_uint8':[[100,80,60]]*65536}}
                with mock.patch.dict(sys.modules,{'transformers':module}):
                    appearance.infer('unused',photos,appearance.PROMPT,Path(d),catalog)
                self.assertEqual(len(messages),3)
                for query in messages:
                    images=[part['image'] for message in query for part in message['content'] if isinstance(part,dict) and part.get('type')=='image']
                    self.assertEqual([p for p in images if p in {str(v) for v in photos}],[str(v) for v in photos])


if __name__=='__main__':unittest.main()

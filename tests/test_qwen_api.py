import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from urllib.error import HTTPError

from PIL import Image
from autohuman import qwen_api as api


def png(size=(32, 32)):
    value = io.BytesIO();Image.new('RGB', size, 'red').save(value, format='PNG');return value.getvalue()


class QwenAPITests(unittest.TestCase):
    def test_bald_cache_is_bound_to_request_and_rejects_bad_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);image = root/'face.png';image.write_bytes(png())
            result = {'output': {'choices': [{'message': {'content': [{'image': 'https://images.example/output'}]}}]}}
            with mock.patch.object(api, '_post', return_value=result) as post, mock.patch.object(api, '_download_image', return_value=png()):
                first = api.edit_image(image, 'bald', 42, root/'cache')
                self.assertEqual(api.edit_image(image, 'bald', 42, root/'cache'), first)
                self.assertEqual(post.call_count, 1)
                api.edit_image(image, 'bald', 43, root/'cache')
                self.assertEqual(post.call_count, 2)
                with mock.patch.object(api, '_download_image', return_value=png((16,16))):
                    with self.assertRaisesRegex(RuntimeError, 'differs'):
                        api.edit_image(image, 'changed prompt', 42, root/'cache')

    def test_authentication_and_http_errors_do_not_leak_credentials(self):
        secret = 'test-secret-not-a-real-key'
        with mock.patch.dict(os.environ, {'DASHSCOPE_API_KEY':secret}), mock.patch.object(api, 'urlopen', return_value=io.BytesIO(b'{"ok":true}')) as send:
            self.assertEqual(api._post('/test', {'model':'example'}), {'ok':True})
            request = send.call_args.args[0]
            self.assertEqual(request.get_header('Authorization'), 'Bearer '+secret)
            self.assertNotIn(secret, request.data.decode())
        failure = HTTPError('https://example',401,secret,{},io.BytesIO(secret.encode()))
        with mock.patch.dict(os.environ, {'DASHSCOPE_API_KEY':secret}), mock.patch.object(api, 'urlopen', side_effect=failure):
            with self.assertRaises(RuntimeError) as error:api._post('/test',{})
            self.assertNotIn(secret,str(error.exception))

    def test_vision_payload_uses_inline_images_and_no_thinking(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'image.png';path.write_bytes(png())
            with mock.patch.object(api,'_post',return_value={'choices':[{'message':{'content':'answer'}}]}) as post:
                self.assertEqual(api.generate_text([{'role':'user','content':[{'type':'image','image':str(path)},{'type':'text','text':'choose'}]}],160),'answer')
                payload=post.call_args.args[1]
                self.assertEqual(payload['model'],'qwen3.5-plus')
                self.assertFalse(payload['enable_thinking'])
                self.assertTrue(payload['messages'][0]['content'][0]['image_url']['url'].startswith('data:image/png;base64,'))

    def test_bald_api_entry_does_not_import_gpu_models_or_require_local_weights(self):
        from autohuman.reconstruct import qwen_edit
        with tempfile.TemporaryDirectory() as tmp:
            image=Path(tmp)/'face.png';image.write_bytes(png())
            with mock.patch.dict(sys.modules, {'torch':None,'diffusers':None}), mock.patch.object(api,'bald_main') as call:
                qwen_edit.main(['--low-vram','--model',str(Path(tmp)/'missing'),'--inputs',str(image),'--out_dir',str(Path(tmp)/'out')])
                self.assertTrue(call.call_args.args[0].low_vram)

    def test_appearance_api_retains_three_passes_and_native_candidate_validation(self):
        from autohuman.support.appearance import infer
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);image=root/'face.png';image.write_bytes(png())
            catalog={'skin':[{'id':'S00','u':.01,'v':.01}], 'patterns':['Iris001'],
                     'iris_colors':[{'id':'C00'}], 'skin_map':{'size':256,'rgb_srgb_uint8':[[100,80,60]]*65536}}
            coarse={'skin_id':'S00','iris_pattern':'Iris001','iris_primary_id':'C00','iris_secondary_id':'C00','iris_observable':True,'reason':'visible'}
            responses=['source observation',json.dumps(coarse),'{"skin_id":"F03"}']
            with mock.patch.dict(sys.modules,{'torch':None,'transformers':None}), mock.patch.dict(os.environ,{'DASHSCOPE_API_KEY':'dummy'}), mock.patch.object(api,'generate_text',side_effect=responses) as generate:
                answer,model,skin,refinement=infer('no-local-model',[image],'prompt',root,catalog,True)
                self.assertEqual(generate.call_count,3)
                self.assertEqual(model,'qwen3.5-plus');self.assertEqual(answer['skin_id'],'F03')
                self.assertEqual(skin['rgb_srgb_uint8'],[100,80,60])
                self.assertEqual(len(refinement['fine_candidates']),64)

    def test_ssh_sends_secret_in_stdin_only(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'client'))
        from transport import SSH
        ssh=SSH({'ssh':['ssh','example'],'repo':'/tmp/project','python':'/usr/bin/python3'})
        result=mock.Mock(returncode=0,stdout=b'{"ok":true}')
        with mock.patch('transport.subprocess.run',return_value=result) as run:
            self.assertEqual(ssh.run_with_env(['/usr/bin/python3','start'],{'DASHSCOPE_API_KEY':'dummy-secret'}),'{"ok":true}')
            self.assertNotIn('dummy-secret',str(run.call_args.args[0]))
            value=json.loads(run.call_args.kwargs['input'])
            self.assertEqual(value['env']['DASHSCOPE_API_KEY'],'dummy-secret')

    def test_valid_json_with_null_visible_iris_pattern_gets_specific_feedback(self):
        from autohuman.support.appearance import infer, PROMPT
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);image=root/'face.png';image.write_bytes(png())
            catalog={'skin':[{'id':'S19','u':.01,'v':.01}], 'patterns':['Iris001'],
                     'iris_colors':[{'id':'C05'}], 'skin_map':{'size':256,'rgb_srgb_uint8':[[100,80,60]]*65536}}
            bad={'skin_id':'S19','iris_pattern':None,'iris_primary_id':'C05','iris_secondary_id':'C05',
                 'iris_observable':True,'reason':'color visible but pattern unresolved'}
            corrected={**bad,'iris_observable':False,'iris_primary_id':None,'iris_secondary_id':None}
            calls=[]
            replies=iter(['observation',json.dumps(bad),json.dumps(corrected),'{"skin_id":"F03"}'])
            def generate(messages,limit):
                calls.append(json.loads(json.dumps(messages)));return next(replies)
            with mock.patch.dict(os.environ,{'DASHSCOPE_API_KEY':'dummy'}),mock.patch.object(api,'generate_text',side_effect=generate):
                answer,_,_,_=infer('unused',[image],PROMPT,root,catalog,True)
            self.assertFalse(answer['iris_observable'])
            self.assertIsNone(answer['iris_pattern'])
            self.assertIn('Invalid iris pattern',calls[2][-1]['content'])
            self.assertIn('Iris001',calls[2][-1]['content'])
            self.assertEqual(json.loads((root/'validation_errors.json').read_text()),['Invalid iris pattern'])
            with mock.patch.dict(os.environ,{'DASHSCOPE_API_KEY':'dummy'}),mock.patch.object(api,'generate_text',side_effect=['observation',json.dumps(bad),json.dumps(bad)]):
                with self.assertRaisesRegex(ValueError,'JSON/selection validation: Invalid iris pattern'):
                    infer('unused',[image],PROMPT,root,catalog,True)


if __name__=='__main__':unittest.main()

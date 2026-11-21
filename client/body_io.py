"""Body texture synthesis runs on the server; UE supplies native assets only."""
import json
import shutil
import uuid
from common import read,write,sha


def prepare(folder,cfg,ssh,remote_job,run_ue):
    run_ue('body_inputs',folder,cfg)
    attempt=remote_job/'body_texture'/uuid.uuid4().hex[:12]
    inputs=folder/'body_inputs'
    if read(inputs/'export.json').get('native_top_underwear_disabled') is not True:
        raise RuntimeError('Body export must capture native bare torso skin, not composited underwear')
    for name in ('body.obj','head.obj','body_native.png','underwear_mask.png','export.json'):
        ssh.upload(inputs/name,attempt/'inputs'/name)
    head=ssh.upload(folder/'diffuse.png',attempt/'inputs'/'head_diffuse.png')
    command=[ssh.python,ssh.root/'autohuman/support/body_texture.py','--inputs',attempt/'inputs','--output',attempt/'output']
    ssh.run(command,timeout=1200)
    artifacts=ssh.code('import json,hashlib;from pathlib import Path\n'+f'p=Path({str(attempt/"output")!r})\n'+
        "print(json.dumps({n:{'path':str(p/n),'bytes':(p/n).stat().st_size,'sha256':hashlib.sha256((p/n).read_bytes()).hexdigest()} for n in ['body_diffuse.png','manifest.json']}))")
    ssh.download(artifacts['body_diffuse.png'],folder/'body_diffuse.png')
    ssh.download(artifacts['manifest.json'],folder/'body_texture.json')
    write(folder/'body_server.json',{'output':str(attempt/'output')})
    if read(folder/'body_texture.json')['head_diffuse_sha256']!=sha(folder/'diffuse.png'):
        raise RuntimeError('Body texture belongs to a different final head diffuse')
    if not cfg.get('keep_local_intermediates',False):shutil.rmtree(inputs)


def validate(folder,cfg,ssh):
    output=read(folder/'body_server.json')['output']
    actual=ssh.upload(folder/'body_applied_basecolor.png',output+'/body_applied_basecolor.png')
    report=json.loads(ssh.run([ssh.python,ssh.root/'autohuman/support/body_texture.py','--validate-output',output,
                              '--actual',actual['path']],timeout=600))
    local=read(folder/'body_texture.json');local['actual_material_seam']=report;write(folder/'body_texture.json',local)
    if not report['passed']:raise RuntimeError('Actual UE body material does not match the head diffuse seam')
    if not cfg.get('keep_local_intermediates',False):(folder/'body_applied_basecolor.png').unlink()

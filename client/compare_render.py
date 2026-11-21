"""Capture the saved MetaHuman at calibrated cameras in the UE worker."""
import time
from common import ROOT, read, write, sha


def render_in_worker(remote, folder, output=None):
    from ue_remote import run_source, call_json
    out=output if output is not None else folder/'compare_render'
    request=read(out/'input.json');geometry=read(folder/'geometry.json')
    run_source(remote,'import compare_runtime\n'+f"compare_runtime.prepare({geometry['character']!r},{str(out)!r},{geometry['face_geometry']!r})",echo=False)
    run_source(remote,'portrait_runtime.request_render_textures()',echo=False)
    deadline=time.monotonic()+180
    # Head Hair is transiently hidden: compare only personalized geometry/diffuse,
    # independent of manual styling applied after the original job.
    run_source(remote,'portrait_runtime.prepare_static_hair()',echo=False)
    warmup=out/'.warmup.png';warmup.unlink(missing_ok=True)
    run_source(remote,f'portrait_runtime.request_primary_warmup({str(warmup)!r})',echo=False)
    while not warmup.exists() or not call_json(remote,"json.loads(portrait_runtime.render_texture_status())['ready']"):
        if time.monotonic()>deadline:raise TimeoutError('Compare texture residency/main-view warmup timed out')
        time.sleep(.5)
    summary=call_json(remote,'portrait_runtime.summary()')
    expected=read(folder/'ue_config.json')['asset_directory']+'/T_FaceDiffuse'
    if summary['actual_face_basecolor'].split('.')[0]!=expected:
        raise RuntimeError('Saved character no longer uses this job\'s completed diffuse')
    report={'input_manifest_sha256':sha(out/'input.json'),'character':geometry['character'],
        'render_mode':request['render_mode'],'actual_face_basecolor':summary['actual_face_basecolor'],
        'renderer_hash':sha(ROOT/'metahuman_identity/compare_runtime.py')+sha(ROOT/'metahuman_identity/worker/Plugins/IdentityPythonBridge/Source/IdentityPythonBridge/Private/IdentityPythonLibrary.cpp'),
        'frames':{},'asset_snapshot':read(out/'asset_snapshot.json'),
        'geometry_verified':True,'head_hair_hidden':True,'visual_review_checked':False}
    for view in request['views']:
        camera=call_json(remote,f'compare_runtime.setup_camera({view!r})')
        write(out/'camera_debug.json',{'view':view,'actual':camera})
        # Let the editor update the view/LOD once before synchronous readback.
        time.sleep(.5)
        frame=call_json(remote,f'compare_runtime.capture({view!r})')
        frame.update(sha256=sha(out/'renders'/(view['name']+'.png')),camera=camera)
        report['frames'][view['name']]=frame
        write(out/'ue_report.json',report)
        print('COMPARE_RENDER',view['source_frame'],frame['width'],frame['height'],flush=True)
    warmup.unlink(missing_ok=True)

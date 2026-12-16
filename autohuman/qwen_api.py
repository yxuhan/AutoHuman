"""Regional DashScope API clients. No GPU imports; credentials are never persisted."""
import base64
import hashlib
import io
import json
import mimetypes
import os
from pathlib import Path
import shutil
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

IMAGE_MODEL = 'qwen-image-2.1-turbo'
VISION_MODEL = 'qwen3.8-27b'
DEFAULT_BASE_URL = 'https://dashscope.aliyuncs.com'


def normalize_base_url(value):
    base = value.strip()
    if '://' not in base:
        base = 'https://' + base
    base = base.rstrip('/')
    parsed = urlparse(base)
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password
            or parsed.path or parsed.query or parsed.fragment or any(c.isspace() for c in base)):
        raise ValueError('Use a Qwen API host or HTTPS URL without credentials or a path '
                         '(for example https://dashscope.aliyuncs.com; omit /compatible-mode/v1)')
    try:
        parsed.port
    except ValueError:
        raise ValueError('Qwen base URL has an invalid port') from None
    return base


def runtime_environment(key, base_url):
    if not key or not key.strip():
        raise ValueError('Low-VRAM Qwen API requires --qwen-api-key or DASHSCOPE_API_KEY')
    return {'DASHSCOPE_API_KEY': key.strip(),
            'DASHSCOPE_BASE_URL': normalize_base_url(base_url)}


def api_key():
    value = os.environ.get('DASHSCOPE_API_KEY', '').strip()
    if not value:
        raise ValueError('Low-VRAM Qwen API requires --qwen-api-key or DASHSCOPE_API_KEY')
    return value


def _base():
    return normalize_base_url(os.environ.get('DASHSCOPE_BASE_URL', DEFAULT_BASE_URL))


def image_url(path):
    path = Path(path)
    if path.stat().st_size > 10 * 1024 * 1024:
        raise ValueError('Qwen reference image exceeds 10 MiB')
    mime = mimetypes.guess_type(path.name)[0] or 'image/png'
    return 'data:' + mime + ';base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


def _post(route, payload):
    request = Request(_base() + route, data=json.dumps(payload).encode(),
                      headers={'Authorization': 'Bearer ' + api_key(), 'Content-Type': 'application/json'})
    # Never echo response bodies, request headers or signed URLs into job logs.
    # Do not blindly retry an ambiguous POST: generation may already be billed.
    try:
        with urlopen(request, timeout=600) as response:
            value = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f'Qwen API HTTP {exc.code}; check region, model permissions and quota') from None
    except (URLError, TimeoutError, OSError, ValueError):
        raise RuntimeError('Qwen API request failed; check connectivity and provider task history before retrying') from None
    if not isinstance(value, dict) or value.get('code'):
        raise RuntimeError('Qwen API returned an unsuccessful response')
    return value


def generate_text(messages, limit):
    converted = []
    for message in messages:
        content = message['content']
        if isinstance(content, list):
            content = [({'type': 'image_url', 'image_url': {'url': image_url(item['image'])}}
                        if item['type'] == 'image' else {'type': 'text', 'text': item['text']})
                       for item in content]
        converted.append({'role': message['role'], 'content': content})
    result = _post('/compatible-mode/v1/chat/completions', {
        'model': VISION_MODEL, 'messages': converted, 'max_tokens': limit,
        'temperature': 0, 'enable_thinking': False})
    try:
        text = result['choices'][0]['message']['content']
        if not isinstance(text, str) or not text.strip():
            raise ValueError()
        return text
    except (KeyError, IndexError, TypeError, ValueError):
        raise RuntimeError('Qwen vision API returned no text') from None


def _download_image(url):
    if not isinstance(url, str) or urlparse(url).scheme != 'https':
        raise RuntimeError('Qwen image API returned an invalid image URL')
    try:
        # No authentication header is forwarded to the image host.
        with urlopen(url, timeout=180) as response:
            data = response.read(32 * 1024 * 1024 + 1)
        if len(data) > 32 * 1024 * 1024:
            raise ValueError()
        return data
    except (URLError, TimeoutError, OSError, ValueError):
        raise RuntimeError('Could not download Qwen output image') from None


def edit_image(path, prompt, seed, cache):
    from PIL import Image
    path, cache = Path(path), Path(cache)
    with Image.open(path) as original:
        size = original.size
    payload = {'model': IMAGE_MODEL, 'input': {'messages': [{'role': 'user', 'content': [
        {'image': image_url(path)}, {'text': prompt}]}]}, 'parameters': {
        'n': 1, 'size': f'{size[0]}*{size[1]}', 'seed': seed,
        'watermark': False, 'prompt_extend': False}}
    # Preserve existing Beijing cache entries while isolating other API origins.
    cache_input = payload if _base() == DEFAULT_BASE_URL else {'base_url': _base(), 'payload': payload}
    fingerprint = hashlib.sha256(json.dumps(cache_input, sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    target, receipt = cache / (fingerprint + '.png'), cache / (fingerprint + '.json')
    if target.exists() and receipt.exists():
        try:
            with Image.open(target) as image:
                image.load()
                if image.size == size and hashlib.sha256(target.read_bytes()).hexdigest() == json.loads(receipt.read_text())['sha256']:
                    return target
        except (OSError, ValueError, KeyError):
            pass
    result = _post('/api/v1/services/aigc/multimodal-generation/generation', payload)
    try:
        content = result['output']['choices'][0]['message']['content']
        url = next(item['image'] for item in content if 'image' in item)
    except (KeyError, IndexError, TypeError, StopIteration):
        raise RuntimeError('Qwen image API returned no image') from None
    data = _download_image(url)
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            if image.size != size:
                raise RuntimeError(f'Qwen output size {image.size} differs from required {size}')
            temporary = target.with_suffix('.tmp.png')
            image.convert('RGB').save(temporary)
            temporary.replace(target)
    except (OSError, ValueError):
        raise RuntimeError('Qwen output is not a valid image') from None
    receipt.write_text(json.dumps({'model': IMAGE_MODEL, 'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                                   'size': size}, indent=2))
    return target


def bald_main(args):
    api_key()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    cache = Path(os.environ.get('AUTOHUMAN_QWEN_API_CACHE', str(out.parent / 'qwen_api_cache')))
    manifest = {'model': IMAGE_MODEL, 'backend': 'dashscope_api', 'low_vram': True,
                'seed': args.seed, 'prompt': args.prompt, 'images': []}
    for path in args.inputs:
        start = time.monotonic()
        edited = edit_image(path, args.prompt, args.seed, cache)
        original = out / f'{path.stem}_original{path.suffix.lower()}'
        destination = out / f'{path.stem}_bald.png'
        shutil.copy2(path, original);shutil.copy2(edited, destination)
        manifest['images'].append({'input': str(path), 'original_copy': original.name,
                                   'edited': destination.name, 'total_image_seconds': round(time.monotonic()-start, 2)})
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        print(f'Saved {destination.name} via {IMAGE_MODEL}', flush=True)

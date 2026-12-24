"""Studio render device policy, with injectable probe and render operations."""
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess


# Conservative initial cutoff (512x512 at 16 spp); not a hardware benchmark.
AUTO_MIN_WORK = 4 * 1024 * 1024
PROBE_SECONDS = 10
RENDER_SECONDS = 300
PHOTO_RUNNER = Path(__file__).resolve().parents[1] / 'examples/compute/photo.mjs'


@dataclass(frozen=True)
class Adapter:
    reason: str = ''
    software: bool = False
    backend: str = ''
    name: str = ''


@dataclass(frozen=True)
class Choice:
    device: str
    reason: str = ''


def probe_adapter():
    node = shutil.which('node')
    if node is None:
        return Adapter('node runtime unavailable')
    try:
        result = subprocess.run([node, PHOTO_RUNNER, '--probe'], capture_output=True,
                                timeout=PROBE_SECONDS)
        if result.returncode:
            return Adapter(process_error(result, 'WebGPU probe'))
        meta = json.loads(result.stdout)
        if isinstance(meta, dict):
            if isinstance(meta.get('reason'), str) and meta['reason']:
                reason = meta['reason']
                if 'ERR_MODULE_NOT_FOUND' in reason:
                    reason = 'WebGPU not installed. Run pnpm --dir examples/compute install --frozen-lockfile --ignore-scripts'
                return Adapter(reason)
            if type(meta.get('fallback')) is bool:
                return Adapter(software=meta['fallback'], backend=meta.get('backend', ''),
                               name=meta.get('adapter', ''))
        return Adapter('invalid WebGPU probe response')
    except subprocess.TimeoutExpired:
        return Adapter('WebGPU probe timed out')
    except (OSError, ValueError) as error:
        return Adapter(f'WebGPU probe failed: {error}')


def process_error(result, label='WebGPU process'):
    detail = result.stderr.decode(errors='replace').strip()[-1000:]
    return f'{label} exited with status {result.returncode}' + (f': {detail}' if detail else '')


def unsupported_photo(options, extensions, imported=None):
    # Display options run after the readback; the others change the integrator.
    unknown = sorted(options.keys() & (extensions.keys() | {'sky', 'haze'}) - {'tonemap', 'glare'})
    if imported:
        unknown.append('imported models')
    return 'Photoreal GPU does not support: ' + ', '.join(unknown) if unknown else ''


def select(mode, width, spp, *, unsupported='', allow_software=False, probe=probe_adapter):
    if mode == 'cpu':
        return Choice('cpu')
    if mode not in ('auto', 'gpu'):
        raise ValueError('device must be auto, cpu or gpu')
    reason = unsupported or ('WebGPU needs width <= 2048' if width > 2048 else '')
    if not reason and spp > 256:
        reason = 'WebGPU needs spp <= 256'
    if not reason and mode == 'auto' and width * width * spp < AUTO_MIN_WORK:
        reason = f'work below GPU threshold ({AUTO_MIN_WORK} pixel-samples)'
    if not reason:
        adapter = probe()
        reason = adapter.reason
        if not reason and adapter.software and (mode == 'auto' or not allow_software):
            reason = ('auto requires a hardware WebGPU adapter' if mode == 'auto'
                      else 'Software adapter: use --allow-software for validation only')
    if reason and mode == 'gpu':
        raise ValueError(reason)
    return Choice('cpu', reason) if reason else Choice('gpu')


def render(mode, choice, cpu, gpu):
    reason = choice.reason
    if choice.device == 'gpu':
        try:
            body, meta = gpu()
        except subprocess.TimeoutExpired as error:
            reason = f'WebGPU render timed out after {error.timeout} seconds'
            if mode != 'auto':
                raise ValueError(reason) from error
        except (OSError, ValueError) as error:
            reason = str(error) or 'WebGPU render failed'
            if mode != 'auto':
                raise ValueError(reason) from error
        else:
            return body, dict(meta, device='gpu')
    body, meta = cpu()
    return body, dict(meta, device='cpu', **({'device_fallback': reason} if reason else {}))

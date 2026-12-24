"""Device policy and the actual Studio render action, without GPU or C++ dependencies."""
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'studio'))
import cli
import device


def raises(pattern, call):
    try:
        call()
    except ValueError as error:
        assert pattern in str(error), error
    else:
        raise AssertionError(f'expected {pattern}')


def no_probe():
    raise AssertionError('unnecessary adapter probe')


def hardware():
    return device.Adapter()


def software():
    return device.Adapter(software=True)


def test_policy():
    def choose(mode, probe=hardware, **opts):
        return device.select(mode, 512, 16, probe=probe, **opts)

    assert choose('cpu', no_probe) == device.Choice('cpu')
    assert device.select('auto', 512, 15, probe=no_probe).reason.startswith('work below')
    assert device.select('auto', 128, 257, probe=no_probe).device == 'cpu'
    raises('spp', lambda: device.select('gpu', 128, 257, probe=no_probe))
    assert choose('auto') == device.Choice('gpu')
    assert choose('auto', software).reason == 'auto requires a hardware WebGPU adapter'
    assert choose('auto', lambda: device.Adapter('node unavailable')).reason == 'node unavailable'
    assert choose('auto', no_probe, unsupported='unsupported').reason == 'unsupported'
    assert device.select('auto', 2049, 1, probe=no_probe).reason == 'WebGPU needs width <= 2048'
    assert device.select('gpu', 1, 1, probe=hardware) == device.Choice('gpu')
    assert choose('gpu', software, allow_software=True) == device.Choice('gpu')
    raises('Software adapter', lambda: choose('gpu', software))
    raises('no adapter', lambda: choose('gpu', lambda: device.Adapter('no adapter')))
    raises('unknown feature', lambda: choose('gpu', no_probe, unsupported='unknown feature'))
    raises('device must', lambda: choose('no', no_probe))
    assert device.unsupported_photo({'denoise': False}, {}) == ''
    assert device.unsupported_photo(
        {'denoise': True, 'hdri': 'some.hdr', 'tonemap': 'agx', 'glare': .1},
        {'tonemap': 0, 'glare': 0}) == ''
    assert device.unsupported_photo({'z': 0, 'a': False}, {'z': (), 'a': ()}).endswith('a, z')


class FakeSession(cli.Session):
    def __init__(self):
        self.model = SimpleNamespace(imported=None, materials={}, camera=[1, 2, 3, 0, 0, 0, .2, .2, .2, 45, 0])
        self.commands = []

    def request(self, command, payload=None):
        kind = command.split()[0]
        self.commands.append(kind)
        if kind == 'photo-gpu':
            packet = bytearray(192)
            struct.pack_into('<f', packet, 27 * 4, 1.5)
            return packet
        if kind == 'photo-develop':
            assert len(payload) == 16 and command.split()[1:4] == ['1', '2', '0']
            return b'gpu'
        if kind == 'photo-pixels':
            width = int(command.split()[1])
            return b'cpu' * (width * width)
        raise AssertionError(command)


def test_probe():
    with patch.object(device.shutil, 'which', return_value=None):
        assert 'node' in device.probe_adapter().reason
    with patch.object(device.shutil, 'which', return_value='node'):
        for software in (False, True):
            info = dict(fallback=software, backend='vulkan', adapter='test')
            process = subprocess.CompletedProcess('node', 0, json.dumps(info).encode(), b'')
            with patch.object(device.subprocess, 'run', return_value=process):
                assert device.probe_adapter() == device.Adapter('', software, 'vulkan', 'test')


def test_action():
    original_select = device.select

    def selected(*args, **kwargs):
        return original_select(*args, probe=hardware, **kwargs)

    with TemporaryDirectory() as tmp, patch.object(device, 'select', side_effect=selected):
        root = Path(tmp)
        s = FakeSession()

        def run(name, **opts):
            return s.action({'render': dict(out=str(root / (name + '.ppm')), **opts)})

        assert run('default', photo={}, width=1)['device'] == 'cpu'
        assert s.commands == ['photo-pixels']
        s.commands.clear()
        preview = s.action({'preview': dict(out=str(root / 'preview.png'), photo={}, device='auto', width=1)})
        assert preview['device'] == 'cpu' and preview['requested_device'] == 'auto'
        assert 'threshold' in preview['device_fallback']
        s.commands.clear()
        with patch.object(cli.subprocess, 'run', return_value=subprocess.CompletedProcess(
            'node', 0, json.dumps({'fallback': False, 'backend': 'metal', 'adapter': 'mock'}).encode()
            + b'\n' + bytes(16)
        )):
            options = dict(device='gpu', photo={}, width=1, spp=2)
            frame = s.frame(options, view=s.model.camera)
            assert frame['device'] == frame['requested_device'] == 'gpu'
            assert frame['adapter'] == 'mock' and frame['png'].startswith(b'\x89PNG')
            assert 'path' not in frame and frame['total_ms'] is not None
        s.commands.clear()
        report = run('noise', device='auto', photo={'noise': .01}, width=1)
        assert report['device'] == 'cpu' and 'noise' in report['device_fallback']
        assert s.commands == ['photo-pixels']
        s.commands.clear()
        with patch.object(cli.subprocess, 'run', side_effect=subprocess.TimeoutExpired('node', 3)):
            report = run('timeout', device='auto', photo={}, width=512)
            assert s.commands == ['photo-gpu', 'photo-pixels']
            assert report['device'] == 'cpu' and report['device_fallback'].endswith('3 seconds')
            raises('timed out', lambda: run('forced', device='gpu', photo={}, width=1))
            assert not (root / 'forced.ppm').exists()
        s.commands.clear()
        with patch.object(cli.subprocess, 'run', return_value=subprocess.CompletedProcess(
            'node', 1, b'', b'device lost'
        )):
            report = run('lost', device='auto', photo={}, width=512)
            assert s.commands == ['photo-gpu', 'photo-pixels']
            assert report['device'] == 'cpu' and 'device lost' in report['device_fallback']
        s.commands.clear()
        with patch.object(cli.subprocess, 'run', return_value=subprocess.CompletedProcess(
            'node', 0, json.dumps({'fallback': True, 'backend': 'vulkan'}).encode() + b'\n' + bytes(16)
        )):
            report = run('software', device='gpu', photo={}, width=1, spp=2, allow_software=True)
            assert s.commands == ['photo-gpu', 'photo-develop']
            assert report['device'] == 'gpu' and report['compute_readback_ms'] is None
            assert report['render_ms'] is None and report['total_ms'] is None
            assert (root / 'software.ppm').read_bytes().endswith(b'gpu')


def test_mixed_benchmark():
    class Mixed:
        def action(self, cmd):
            Path(cmd['preview']['out']).write_bytes(b'same')
            mode = next(devices)
            return dict(device=mode, backend=mode, total_ms=1)

    devices = iter(['gpu', 'cpu'])
    args = SimpleNamespace(runs=2, device='auto', photo=None)
    raises('device changed', lambda: cli.benchmark(Mixed(), args))


if __name__ == '__main__':
    test_policy()
    test_probe()
    test_action()
    test_mixed_benchmark()
    print('PASS: device selection, CLI fallback and software timing suppression')

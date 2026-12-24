"""PGP1 packet checks and a matched CPU/WebGPU linear Photoreal smoke test."""
import argparse
import json
from math import isfinite, sqrt
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'studio'))
from cli import Session, tokens
from device import PHOTO_RUNNER, probe_adapter
from photo import settings

SCENE = dict(
    version=1,
    camera=dict(eye=[170, 145, 350], target=[0, 48, 0], fov=32),
    materials={
        'matte': dict(color=[.65, .32, .12], metal=0, rough=.62),
        'glass': dict(color=[.97, .98, 1], ior=1.48, metal=0, rough=0),
    },
    parts={
        'box': dict(shape='box', size=[70, 84, 63], pos=[-50, 42, 0], material='matte'),
        'glass': dict(shape='box', size=[38, 71, 30], pos=[52, 36, 0], material='glass'),
    },
)
WIDTH = 21  # Partial workgroup.
SPP = 9    # Partial final sample batch.


def packet_content(packet, triangles, texels):
    header = struct.unpack_from('<16I', packet)
    (magic, total, nodes, count, tris, objs, inks, textures, maps, lights,
     panels, layer, sobol, bounces, marble, pad) = header
    assert magic == 0x31504750 and total * 4 == len(packet)
    assert nodes == 48 and count > 0 and tris == nodes + 8 * count
    assert objs == tris + 36 * triangles and inks == objs + 16 * len(SCENE['parts'])
    assert textures == inks + 8 * len(SCENE['materials']) and maps == textures + 16 * len(SCENE['materials'])
    assert lights == maps + (8 + 4 * texels if texels else 4)
    assert panels == 1 and layer == lights + panels * 20
    assert sobol == layer + 2 * (33 * 33 + 33) and total == sobol + 256 * 10
    assert (bounces, marble, pad) == (5, 1, 0)
    assert struct.unpack_from('<f', packet, 48 * 4)[0] < 0
    assert abs(struct.unpack_from('<f', packet, 27 * 4)[0] - sqrt(2)) < 1e-6
    assert struct.unpack_from('<20I', packet, sobol * 4) == (0,) * 10 + (0x80000000,) * 10
    leaves = []
    for i in range(count):
        word = nodes + i * 8
        first, n = (struct.unpack_from('<I', packet, (word + k) * 4)[0] for k in (3, 7))
        if n:
            leaves.extend(range(first, first + n))
        else:
            assert i < first <= count
    assert sorted(leaves) == list(range(triangles))
    if texels:
        desc = struct.unpack_from('<4I', packet, (maps + 4) * 4)
        assert desc == (maps + 8, 2, 2, 0)
        assert struct.unpack_from('<4f', packet, desc[0] * 4) == (0, 0, 0, 0)
        assert struct.unpack_from('<4f', packet, (desc[0] + 4) * 4) == (1, 1, 1, 0)
        assert 1 in [struct.unpack_from('<I', packet, (i + 15) * 4)[0]
                     for i in range(textures, maps, 16)]
    return packet[4 * tris:4 * objs]


def compare(session, packet, camera, extra, software):
    cpu = session.request(tokens(['photo-linear', WIDTH, SPP, 1, 2, *camera, *extra]))
    cmd = ['node', PHOTO_RUNNER, str(WIDTH), str(SPP)]
    if software:
        cmd.append('--allow-software')
    run = subprocess.run(cmd, input=packet, capture_output=True, timeout=180)
    assert run.returncode == 0, run.stderr.decode(errors='replace')
    _, sep, body = run.stdout.partition(b'\n')
    assert sep and len(body) == WIDTH * WIDTH * 16
    for r, g, b, second in struct.iter_unpack('<4f', body):
        assert all(isfinite(x) and 0 <= x for x in (r, g, b, second))
        assert second / SPP + 1e-3 >= ((.2126*r + .7152*g + .0722*b) / SPP)**2
    gpu = session.request(tokens(['photo-develop', WIDTH, SPP, 1, *camera, *extra]), body)
    assert len(cpu) == len(gpu) == WIDTH * WIDTH * 12
    deltas = [abs(a - b) for (a,), (b,) in zip(struct.iter_unpack('<f', cpu), struct.iter_unpack('<f', gpu))]
    rmse = sqrt(sum(d*d for d in deltas) / len(deltas))
    assert rmse < .015 and max(deltas) < .18, (rmse, max(deltas))
    print(f'PASS: linear CPU/GPU {WIDTH}x{WIDTH} at {SPP} spp (RMSE {rmse:.6g})')


def espresso(session, folder, software):
    """A product photo with an HDR environment, through both public devices."""
    source = ROOT / 'benchmarks/espresso/espresso.json'
    session.update(json.loads(source.read_text()))
    shot = dict(width=72, spp=4, photo=dict(
        hdri=str(source.parent / 'photo/studio.hdr'), rotation=-60, gain=.8, focal_mm=72,
        f_stop=8, bounces=6, denoise=True, tonemap='agx', glare=.04))
    images = []
    for name in ('cpu', 'gpu'):
        path = Path(folder) / f'{name}.ppm'
        options = dict(allow_software=software) if name == 'gpu' else {}
        report = session.action({'render': dict(shot, out=str(path), device=name, **options)})
        assert report['device'] == name and report['denoise'] if name == 'gpu' else True
        images.append(path.read_bytes()[-72 * 72 * 3:])
    close = sum(abs(a - b) <= 2 for a, b in zip(*images)) / len(images[0])
    error = sqrt(sum((a - b)**2 for a, b in zip(*images)) / len(images[0]))
    print(f'Espresso, HDR and denoised: {close:.3%} of channels within 2/255, RMSE {error:.3f}')
    assert close > .985 and error < 1.5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet-only', action='store_true')
    parser.add_argument('--allow-software', action='store_true')
    args = parser.parse_args()
    if not args.packet_only:
        adapter = probe_adapter()
        if adapter.reason or (adapter.software and not args.allow_software):
            print('SKIP: ' + (adapter.reason or 'software adapter (use --allow-software to validate)'))
            return
    worker = ROOT / 'build/studio'
    if not worker.is_file():
        raise SystemExit('Run make build/studio first')
    with TemporaryDirectory() as tmp, subprocess.Popen(
        [worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as proc:
        session = Session(proc)
        try:
            stats = session.update(SCENE)
            camera = [*session.model.camera, 0, 0, 0, 90, .4, .5]
            opts = dict(marble=True, ev=.5, f_stop=8, focus_mm=350, bounces=5,
                        sweep=dict(angle=15, start=150, radius=150),
                        textures={'matte': dict(pattern='glaze', plane='xy')})
            extra = list(settings(opts, session.model.materials))
            packet = session.request(tokens(['photo-gpu', *camera, *extra]))
            rest = packet_content(packet, stats['triangles'], 0)
            height = Path(tmp) / 'height.ppm'
            height.write_bytes(b'P6\n2 2\n255\n' + bytes([0]*3 + [255]*3 + [64]*3 + [128]*3))
            opts['textures']['matte'].update(height=str(height), displacement_mm=4)
            extra = list(settings(opts, session.model.materials))
            packet = session.request(tokens(['photo-gpu', *camera, *extra]))
            assert packet_content(packet, stats['triangles'], 4) != rest
            print('PASS: PGP1 scene strides, BVH, LUT, Sobol and private relief content')
            if not args.packet_only:
                compare(session, packet, camera, extra, args.allow_software)
                espresso(session, tmp, args.allow_software)
        finally:
            proc.stdin.close()


if __name__ == '__main__':
    main()

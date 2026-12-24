"""Studio shutter protocol, rendered blur, and CLI sequence regression checks."""

from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import zlib

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "prisma"
sys.path.insert(0, str(ROOT / "studio"))
from animation import CameraPath, frame_count, slice_times
from cli import Session
from model import tokens
from photo import settings


def scene(moving=True):
    box = dict(shape="box", size=[18, 70, 1], material="black")
    if moving:
        box["motion"] = [
            dict(time=t, pos=[x, 80, 0], rot=[0, 0, 0])
            for t, x in ((0, -60), (1, 60))
        ]
    else:
        box["pos"] = [0, 80, 0]
    return dict(
        version=1,
        camera=dict(eye=[0, 80, 400], target=[0, 80, 0], fov=32),
        materials=dict(black=dict(color=[0, 0, 0], metal=1, rough=0)),
        parts=dict(block=box),
    )


KEYS = [
    dict(time=t, eye=[x, 80, 400], target=[0, 80, 0], fov=fov)
    for t, x, fov in ((0, 0, 32), (0.5, 25, 36), (1.5, -10, 30))
]


def check_camera_and_skip(folder):
    path = CameraPath(KEYS)
    for key in KEYS:
        pose = (*key["eye"], *key["target"], key["fov"])
        assert path.sample(key["time"]) == pose
    assert path.sample(-1) == path.sample(0)
    assert path.sample(2) == path.sample(1.5)
    assert path.sample(0.25)[0] != 12.5  # Cubic, not a linear segment.
    h, mid = 1e-6, KEYS[1]["time"]
    l, m, r = (path.sample(t)[0] for t in (mid - h, mid, mid + h))
    assert abs((r - m) / h - (m - l) / h) < 0.001
    assert list(slice_times(0, 0.5, 4)) == [0, 0, 0.0625, 0.1875]
    assert list(slice_times(0.5, 1, 1)) == [0.5]
    assert frame_count(0.3, 0.9, 5) == 3

    class Recorder(Session):
        def __init__(self):
            super().__init__(None)
            self.commands = []

        def request(self, command):
            self.commands.append(command)
            fields = command.split()
            if fields[0] == "update":
                return "build 0 12 1 0 0 0 0 0 0".split()
            assert fields[0] == "photo-slice", command
            i, n, w = map(int, fields[1:4])
            return bytes(w * w * 3) if i + 1 == n else ["slice"]

    s = Recorder()
    s.update(scene(moving=False), 0.25)
    opts = dict(photo={}, camera=KEYS, out=str(folder / "skip"), width=4, spp=8,
                start=0, end=1, fps=2)
    with redirect_stdout(StringIO()) as log:
        result = s.action({"animate": opts})
    progress = [json.loads(line) for line in log.getvalue().splitlines()]
    assert [(p["frame"], p["time"]) for p in progress] == [(0, 0), (1, 0.5)]
    assert result["frames"] == 2 and s.time == 0.25
    assert len(s.commands) == 17  # One initial update, none for camera-only motion.
    assert {cmd.split()[7] for cmd in s.commands[1:]} > {"0"}  # eye.x changes
    print("PASS camera keyframes, smooth interpolation, shutter times and geometry-update skip")


def rgb_png(path):
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    w, h = struct.unpack_from(">II", data, 16)
    n, tag = struct.unpack_from(">I4s", data, 33)
    assert w == h and tag == b"IDAT"
    pixels = zlib.decompress(data[41:41 + n])
    stride = w * 3 + 1
    assert len(pixels) == stride * h and all(pixels[i] == 0 for i in range(0, len(pixels), stride))
    return b"".join(pixels[i + 1:i + stride] for i in range(0, len(pixels), stride))


def command(*args, ok=True):
    p = subprocess.run([CLI, *args], text=True, capture_output=True, timeout=60)
    replies = [json.loads(line) for line in p.stdout.splitlines()]
    assert not p.stderr and (p.returncode == 0) == ok and replies[-1]["ok"] == ok, p
    return replies


def check_cli(folder):
    source, config = folder / "scene.json", folder / "photo.json"
    source.write_text(json.dumps(scene()))
    photo = dict(bounces=2, denoise=True, ev=0.25)
    config.write_text(json.dumps(photo))
    w, spp = "48", "24"
    plain, once = folder / "plain.png", folder / "once"
    command("render", source, "--photo", config, "--out", plain,
            "--time", "0.5", "--width", w, "--spp", spp)
    args = ("animate", source, "--photo", config, "--out", once, "--start", "0.5", "--end",
            "0.75", "--fps", "4", "--width", w, "--spp", spp, "--slices", "1")
    frame, summary = command(*args)
    assert frame["event"] == "frame" and frame["time"] == 0.5
    assert summary["event"] == "animation" and summary["frames"] == 1
    image = once / "frame-0000.png"
    assert image.read_bytes() == plain.read_bytes()
    command(*args, ok=False)
    assert image.read_bytes() == plain.read_bytes()

    static = scene(moving=False)
    source.write_text(json.dumps(static))
    with subprocess.Popen([CLI, "live", source, "--time", "0.25"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as p:
        assert json.loads(p.stdout.readline())["ok"]
        opts = dict(photo=photo, start=0, end=0.25, fps=4, width=int(w), spp=int(spp), workers=2)

        def batch(request, replies):
            print(json.dumps(request), file=p.stdin, flush=True)
            return [json.loads(p.stdout.readline()) for _ in range(replies)]

        for n in (1, 8):
            out = folder / f"static-{n}"
            out.mkdir()  # An existing empty directory is allowed.
            frame, summary = batch(dict(animate=dict(opts, slices=n, out=str(out))), 2)
            assert frame["ok"] and summary["ok"] and summary["frames"] == 1
        a, b = (rgb_png(folder / f"static-{n}" / "frame-0000.png") for n in (1, 8))
        # The sample set is identical, but sums and moments are reordered.
        assert len(a) == len(b) and max(abs(x - y) for x, y in zip(a, b)) <= 1
        [bad] = batch(dict(animate=dict(opts, spp=7, out=str(folder / "invalid"))), 1)
        assert not bad["ok"] and not (folder / "invalid").exists()
        [state] = batch(dict(inspect=True), 1)
        assert state["ok"] and state["time"] == 0.25
        p.stdin.close()
        assert p.wait(timeout=10) == 0
    print("PASS one-slice PNG byte equality, static eight-slice agreement, JSONL and output protection")


def check_worker():
    w, spp, slices = 96, 256, 32
    # A thin, nearly black silhouette against constant linear sky. Measuring
    # the sky deficit avoids filmic nonlinearity, shadows and lighting noise.
    opts = dict(floor_radius=0, bounces=1, lights=[dict(pos=[1000, 1000, 500],
                target=[0, 80, 0], size=[10, 10], radiance=[0, 0, 0])])
    data = scene()
    binary = ROOT / "build/studio"
    with subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        s = Session(p)
        s.update(data, 0.5)
        extra = list(settings(opts, s.model.materials))

        def request(command, width=w, samples=spp):
            return s.request(tokens([command, width, samples, 2, 2, *s.model.camera,
                                     0, 0, 0, 1, 0, 0, *extra]))

        def rejects(command, **kwargs):
            try:
                request(command, **kwargs)
            except ValueError as error:
                assert "shutter slice" in str(error)
            else:
                raise AssertionError(f"unexpected success: {command} {kwargs}")

        static = request("photo-linear")
        assert request("photo-slice-linear 0 1") == static
        for command, kwargs in (
            ("photo-slice-linear 1 2", {"width": 10}),
            ("photo-slice-linear 1 2", {"samples": 128}),
            ("photo-slice-linear 1 4", {}),
            ("photo-slice-linear 0 2", {}),
            ("photo-slice 1 2", {}),
        ):
            assert request("photo-slice-linear 0 2", width=9) == ["slice"]
            rejects(command, **{"width": 9, **kwargs})
            rejects("photo-slice-linear 1 2", width=9)
        rejects("photo-slice-linear 0 3")
        assert request("photo-slice-linear 0 2", width=9) == ["slice"]
        try:
            s.request("update missing")
        except ValueError:
            pass
        else:
            raise AssertionError("bad update succeeded")
        rejects("photo-slice-linear 1 2", width=9)
        assert request("photo-slice-linear 0 1") == static
        print("PASS linear one-slice identity, rejected mismatches and reset after worker errors")

        for i, t in enumerate(slice_times(0.5, 0.5, slices)):
            status = s.update(data, t)
            assert status["bvh"] == "refit", status
            image = request(f"photo-slice-linear {i} {slices}")
            if i + 1 < slices:
                assert image == ["slice"]
        p.stdin.close()
        assert p.wait(timeout=10) == 0

    def measure(raw):
        assert len(raw) == w * w * 12
        columns = [0.] * w
        for i, (r, g, b) in enumerate(struct.iter_unpack("<fff", raw)):
            columns[i % w] += max(0, 0.16 - (r + g + b) / 3) / 0.16
        # Reject numerical noise, not quarter-covered edges. At this height
        # a single fully covering slice contributes about 0.9 per column.
        occupied = [x for x in range(w) if columns[x] > 0.15]
        return occupied[-1] - occupied[0] + 1, sum(columns)

    still_width, still_energy = measure(static)
    blur_width, blur_energy = measure(image)
    pixels_per_mm = w / (2 * 399.5 * math.tan(math.radians(32) / 2))
    travel = 120 * 0.5 * pixels_per_mm
    assert abs(still_width - 18 * pixels_per_mm) <= 2
    assert abs(blur_width - (18 * pixels_per_mm + travel)) <= 2, (blur_width, travel)
    assert abs(blur_width - still_width - travel) <= 2, (blur_width, still_width, travel)
    energy_error = abs(blur_energy / still_energy - 1)
    assert energy_error <= 0.03, (blur_energy, still_energy)
    print(f"PASS moving blur: {blur_width} px vs {still_width} px static, "
          f"analytic travel {travel:.2f} px, linear energy error {energy_error:.2%}")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        check_camera_and_skip(folder)
        if sys.argv[1:] != ["--python-only"]:
            check_cli(folder)
            check_worker()

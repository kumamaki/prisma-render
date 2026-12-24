"""Exercise Fast and Photoreal on the same worker, including a failed asset load."""

from pathlib import Path
import json
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "benchmarks/espresso/espresso.json"
HDR = SOURCE.parent / "photo/studio.hdr"
CLI = ROOT / "prisma"


def check(folder, worker):
    def reply(ok=True):
        response = json.loads(worker.stdout.readline())
        assert response["ok"] == ok, response
        return response

    assert reply()["plate_bores"] == 91

    def frame(name, settings=None, ok=True, **kwargs):
        dest = folder / name
        opts = dict(out=str(dest), width=80, spp=8, workers=2)
        opts.update(kwargs)
        if settings is not None:
            opts["photo"] = settings
        print(json.dumps({"render": opts}), file=worker.stdin, flush=True)
        status = reply(ok)
        if not ok:
            assert not dest.exists()
            return
        assert status["backend"] == ("cpu" if settings is None else "photoreal")
        return dest.read_bytes()

    fast = frame("a.ppm")
    cfg = dict(hdri=str(HDR), rotation=-60, gain=0.8, focal_mm=72, f_stop=8, bounces=6)
    raw = frame("raw.ppm", cfg)
    assert raw == frame("parallel.ppm", cfg, workers=4)
    assert raw != fast and raw.startswith(b"P6\n80 80\n255\n")
    for i, kwargs in enumerate(
        [
            dict(rotation=130),
            dict(f_stop=1),
            dict(focus_mm=476),
            dict(ev=1),
            dict(focal_mm=35),
            dict(bounces=1),
            dict(floor_radius=0),
            dict(sweep=dict(angle=30, start=185, radius=136)),
        ]
    ):
        data = frame(f"edit{i}.ppm", {**cfg, **kwargs})
        assert sum(a != b for a, b in zip(raw, data)) > 100, kwargs
    # In this fixed shot filtering should remove more noise than detail.
    # Measure the RGB deviation from a higher-sample, unfiltered image;
    # changing bytes alone is not a sufficient test of a denoiser.
    guided = dict(cfg, denoise=True)
    clean = frame("filtered.ppm", guided)
    assert clean == frame("filtered-parallel.ppm", guided, workers=4)
    assert frame("single.ppm", cfg, spp=1) == frame("guide1.ppm", guided, spp=1)
    reference = frame("ref.ppm", cfg, spp=128).split(b"\n", 3)[3]

    def error(image):
        rgb = image.split(b"\n", 3)[3]
        assert len(rgb) == len(reference) == 80 * 80 * 3
        return sum(abs(a - b) for a, b in zip(reference, rgb)) / len(rgb)

    noisy, filtered = error(raw), error(clean)
    assert filtered < noisy, (noisy, filtered)
    print(f"8 vs 128 samples, display MAE: raw {noisy:.3f}, filtered {filtered:.3f}")
    assert frame("a.exr", cfg) == frame("b.exr", dict(cfg, ev=2, denoise=True))
    # All four map channels must affect a render independently. The displaced
    # mesh must not invalidate the shared Fast BVH or modify the scene source.
    pattern = folder / "strip test.ppm"
    pattern.write_bytes(b"P6\n2 2\n255\n" + bytes([65, 0, 250, 240, 220, 70]) * 2)
    for key in ("color", "normal", "roughness", "height"):
        mat = {key: str(pattern), "plane": "xy", "scale_mm": 137}
        if key == "height":
            mat.update(displacement_mm=15)
        test = frame(key + ".ppm", dict(cfg, textures={"chrome": mat}))
        assert sum(x != y for x, y in zip(raw, test)) > 60, key
    bad = folder / "incomplete.hdr"
    bad.write_bytes(HDR.read_bytes()[:77])
    for option in [
        dict(hdri=str(bad)),
        dict(f_stop=0),
        dict(lights=[{}]),
        dict(hdri=""),
        dict(focal_mm=-4),
        dict(textures={"absent": {}}),
        dict(textures={"steel": {"height": str(pattern)}}),
        dict(textures={"chrome": {"normal": str(bad)}}),
        dict(bounces=100),
        dict(denoise=1),
    ]:
        frame("invalid.png", option, False)
    frame("invalid.png", cfg, False, webgpu=True)
    frame("invalid.png", cfg, False, depth=1)
    assert raw == frame("recovered.ppm", cfg)
    assert fast == frame("b.ppm")
    preset = folder / "photo.json"
    preset.write_text(json.dumps(cfg))
    dest = folder / "cli.ppm"
    subprocess.run(
        [
            CLI,
            "render",
            SOURCE,
            "--width",
            "80",
            "--spp",
            "8",
            "--photo",
            preset,
            "--out",
            dest,
        ],
        check=True,
        capture_output=True,
    )
    assert dest.read_bytes() == raw
    worker.stdin.close()
    assert worker.wait(timeout=10) == 0


with tempfile.TemporaryDirectory() as tmp, subprocess.Popen(
    [CLI, "live", SOURCE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
) as session:
    check(Path(tmp), session)
print(
    "PASS Photoreal: camera, environment, bounces, maps, linear EXR, replay and Fast isolation"
)

# The options are render settings, not new palette fields. Compare raw
# linear EXR bytes so display tonemapping cannot hide a material change.
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    scene = dict(
        version=1,
        camera=dict(eye=[0, 110, 385], target=[0, 73, 0], fov=29),
        materials=dict(
            copper=dict(color=[0.88, 0.52, 0.24], rough=0.92, metal=1),
            crystal=dict(color=[1, 1, 1], rough=0, metal=0, ior=1.52),
        ),
        parts=dict(
            metal=dict(shape="sphere", radius=53, pos=[-49, 65, 0], material="copper"),
            glass=dict(shape="sphere", radius=48, pos=[55, 79, 0], material="crystal"),
        ),
    )
    config = dict(hdri=str(HDR), rotation=23, floor_radius=0, bounces=12)
    model = folder / "materials.json"
    preset = folder / "photo.json"
    model.write_text(json.dumps(scene))

    def material_frame(name, success=True, **options):
        preset.write_text(json.dumps(dict(config, **options)))
        dest = folder / f"{name}.exr"
        reply = subprocess.run(
            [
                CLI, "render", model, "--photo", preset,
                "--width", "32", "--spp", "32", "--workers", "1", "--out", dest,
            ],
            capture_output=True,
            text=True,
        )
        if not success:
            assert reply.returncode != 0 and not dest.exists(), reply
            return
        assert reply.returncode == 0, reply.stderr
        return dest.read_bytes()

    raw = material_frame("omitted")
    options = dict(energy=True, metal_edge=1, glass_rough=0.45, dispersion=1)
    assert raw == material_frame("zero", **dict.fromkeys(options, 0))
    for key, value in options.items():
        assert raw != material_frame(key, **{key: value}), key
        for invalid in (-0.1, 1.1):
            material_frame("rejected", False, **{key: invalid})
    material_frame("fractional-energy", False, energy=0.5)
    assert raw == material_frame("omitted-again")
print("PASS Physical material extensions: independent pixel changes, ranges and raw default replay")


# Oblique area light. The box lies between receiver and light, but not
# between camera and receiver. Measure the shadow in the output itself.
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    scene = dict(
        version=1,
        camera=dict(eye=[0, 250, 400], target=[0, 0, 0], fov=28),
        materials=dict(matte=dict(color=[0.42, 0.42, 0.42], rough=0.75, metal=0)),
        parts=dict(
            block=dict(
                shape="box", size=[50, 100, 58], pos=[-90, 50, 0], material="matte"
            )
        ),
    )

    def receiver(name, width, bounces=1):
        light = dict(
            pos=[-360, 300, 0],
            target=[0, 0, 0],
            size=[width, width],
            radiance=[160000 / (width * width)] * 3,
        )
        settings = dict(lights=[light], gain=0, bounces=bounces)
        model = folder / "model.json"
        model.write_text(json.dumps(scene))
        config = folder / "light.json"
        config.write_text(json.dumps(settings))
        frame = folder / f"{name}.ppm"
        subprocess.run(
            [
                CLI,
                "render",
                model,
                "--photo",
                config,
                "--width",
                "72",
                "--spp",
                "64",
                "--out",
                frame,
            ],
            capture_output=True,
            check=True,
        )
        rgb = frame.read_bytes().split(b"\n", 3)[3]
        return [
            sum(rgb[3 * (y * 72 + x) + k] for y in range(34, 38) for x in range(34, 38))
            / 16
            for k in range(3)
        ]

    umbra = receiver("umbra", 38)
    soft = receiver("penumbra", 300)
    scene["parts"]["block"]["pos"] = [-90, 50, 200]
    lit = receiver("lit", 38)
    assert max(umbra) < 4 and min(lit) > 25 and sum(umbra) < sum(soft) < sum(lit), (
        umbra,
        soft,
        lit,
    )
    # The central patch is still in shadow. A red card outside the
    # camera-to-patch segment can color it only via indirect illumination.
    scene["parts"]["block"]["pos"] = [-90, 50, 0]
    scene["materials"]["red"] = dict(color=[0.85, 0.012, 0.012], rough=0.85, metal=0)
    scene["parts"]["card"] = dict(
        shape="box", size=[280, 190, 6], pos=[0, 95, -82], material="red"
    )
    direct = receiver("direct", 38)
    indirect = receiver("bounce", 38, bounces=2)
    assert max(direct) < 4 and indirect[0] > max(indirect[1:]) + 4, (direct, indirect)
print("PASS geometry-based area shadow, penumbra and indirect color bleeding")


def check_handle(parts):
    # In the cup's local space both cap rings must be buried between
    # the outer and inner lathed walls, not intrude into the drink.
    from math import cos, hypot, pi, sin

    profile = parts["demitasse"]["profile"]
    tube = parts["ear"]
    path = tube["path"]
    for (x, y, _), (a, b, _) in ((path[0], path[1]), (path[-1], path[-2])):
        length = hypot(a - x, b - y)
        for i in range(128):
            angle = 2 * pi * i / 128
            r = tube["radius"] * cos(angle)
            radial = hypot(x + (b - y) * r / length, tube["radius"] * sin(angle))
            height = y - (a - x) * r / length
            crossings = [
                r0 + (r1 - r0) * (height - h0) / (h1 - h0)
                for (r0, h0), (r1, h1) in zip(profile, profile[1:])
                if min(h0, h1) <= height < max(h0, h1)
            ]
            assert len(crossings) == 2
            assert min(crossings) + 0.1 < radial < max(crossings) - 0.1, (
                height,
                radial,
            )


def check_takes(folder):
    import sys

    script = SOURCE.parent / "photo" / "takes.py"
    shots = folder / "three takes"
    subprocess.run([sys.executable, script, shots, "--prepare-only"], check=True)
    assert not list(shots.glob("*.png"))

    def cli(*args):
        result = subprocess.run(
            [CLI, *args], cwd=ROOT, check=True, text=True, capture_output=True
        )
        return json.loads(result.stdout)

    frames = set()
    for name, count in (("studio", 410), ("morning", 418), ("macro", 410)):
        source = shots / (name + ".json")
        settings = shots / (name + "-photo.json")
        check_handle(json.loads(source.read_text())["parts"])
        target = shots / (name + ".ppm")
        result = cli(
            "render",
            source,
            "--photo",
            settings,
            "--width",
            "64",
            "--spp",
            "4",
            "--out",
            target,
        )
        assert result["parts"] == count and result["plate_bores"] == 91
        assert result["backend"] == "photoreal" and result["materials"] == 19
        image = target.read_bytes().split(b"\n", 3)[3]
        assert len(image) == 64 * 64 * 3 and max(image) - min(image) > 150
        frames.add(image)
    assert len(frames) == 3

    # The photographic environment and maps are not part of the model recipe.
    # A GLB carries editable geometry and basic materials, not a baked render.
    glb = shots / "morning.glb"
    recovered = shots / "recovered.json"
    cli("export", shots / "morning.json", "--out", glb)
    cli("import", glb, "--out", recovered)
    assert json.loads(recovered.read_text()) == json.loads(
        (shots / "morning.json").read_text()
    )
    assert b"dial.ppm" not in glb.read_bytes() and b"studio.hdr" not in glb.read_bytes()


with tempfile.TemporaryDirectory() as root:
    check_takes(Path(root))
print("PASS three editable Espresso V2 takes; model-only GLB round trip")

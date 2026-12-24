"""Exercise the public CLI from a clean directory and inspect the actual GLB."""

import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "prisma"
SCENE = ROOT / "benchmarks/espresso/espresso.json"


def run(*args, ok=True):
    p = subprocess.run([CLI, *args], capture_output=True, timeout=45)
    result = json.loads(p.stdout)
    assert not p.stderr and (p.returncode == 0) == ok and result["ok"] == ok, (
        p,
        result,
    )
    return result


def decode(path):
    data = path.read_bytes()
    tag, v, size, n, kind = struct.unpack_from("<4s4I", data)
    assert (tag, v, size, kind) == (b"glTF", 2, len(data), 0x4E4F534A) and n % 4 == 0
    doc = json.loads(data[20 : 20 + n])
    length, label = struct.unpack_from("<I4s", data, 20 + n)
    assert (
        label == b"BIN\0"
        and length == len(data) - 28 - n == doc["buffers"][0]["byteLength"]
    )

    def read(i):
        a = doc["accessors"][i]
        view = doc["bufferViews"][a["bufferView"]]
        fmt = {5125: "I", 5126: "f"}[a["componentType"]]
        width = {"VEC3": 3, "VEC4": 4, "SCALAR": 1}[a["type"]]
        offset = 28 + n + view["byteOffset"]
        end = offset + view["byteLength"]
        assert (
            offset % 4 == 0
            and end <= len(data)
            and end - offset == a["count"] * width * 4
        )
        return list(struct.iter_unpack(f"<{width}{fmt}", data[offset:end]))

    return doc, read


def topology(points, faces, holes):
    # Weld by exact float32 position: hard normals may split vertices.
    owner = {}
    verts = set()
    volume = 0
    for face, (i, j, k) in enumerate(faces):
        a, b, c = points[i], points[j], points[k]
        verts.update((a, b, c))
        assert a != b != c and a != c
        for edge in ((a, b), (b, c), (c, a)):
            assert edge not in owner
            owner[edge] = face
        volume += sum(
            a[j] * (b[j - 2] * c[j - 1] - c[j - 2] * b[j - 1]) for j in range(3)
        )
    assert volume > 0
    assert all((b, a) in owner for a, b in owner)
    # The Euler formula below assumes one connected surface. Traverse
    # opposite edges between faces, not vertices shared at just one point.
    pending, reached = [0], {0}
    while pending:
        i, j, k = faces[pending.pop()]
        a, b, c = points[i], points[j], points[k]
        for edge in ((b, a), (c, b), (a, c)):
            adjacent = owner[edge]
            if adjacent not in reached:
                pending.append(adjacent)
                reached.add(adjacent)
    assert len(reached) == len(faces)
    assert len(verts) - len(owner) // 2 + len(faces) == 2 - 2 * holes


def bores(coords, faces):
    # Probe the *exported* plate in metres. Check five clear vertical paths
    # inside each opening plus an unbroken web between every adjacent pair.
    # Bucket projected triangles by cell so the test stays linear in grid size.
    pitch = 0.009
    grid = {}
    for tri in faces:
        a, b, c = [(coords[i][0], coords[i][2]) for i in tri]
        u, v = b[0] - a[0], b[1] - a[1]
        w, h = c[0] - a[0], c[1] - a[1]
        det = u * h - v * w
        if abs(det) < 1e-15:
            continue
        for i in range(
            math.floor(min(a[0], b[0], c[0]) / pitch + 0.5),
            math.floor(max(a[0], b[0], c[0]) / pitch + 0.5) + 1,
        ):
            for j in range(
                math.floor(min(a[1], b[1], c[1]) / pitch + 0.5),
                math.floor(max(a[1], b[1], c[1]) / pitch + 0.5) + 1,
            ):
                grid.setdefault((i, j), []).append((a, u, v, w, h, det))

    def hit(x, z):
        for a, u, v, w, h, det in grid.get(
            (math.floor(x / pitch + 0.5), math.floor(z / pitch + 0.5)), []
        ):
            dx, dz = x - a[0], z - a[1]
            s, t = (dx * h - dz * w) / det, (u * dz - v * dx) / det
            if min(s, t, 1 - s - t) >= -1e-7:
                return True
        return False

    for i in range(-6, 7):
        for j in range(-3, 4):
            x, z = i * pitch, j * pitch
            for dx, dz in ((0, 0), (0.002, 0), (-0.002, 0), (0, -0.002), (0, 0.002)):
                assert not hit(x + dx, z + dz), "blocked bore"
            if i < 6:
                assert hit(x + 0.0044, z), "missing X web"
            if j < 3:
                assert hit(x, z + 0.0044), "missing Z web"


def inspect(path, status):
    source = json.loads(SCENE.read_text())["parts"]
    doc, read = decode(path)
    nodes = doc["nodes"]
    parts = [n for n in nodes if "mesh" in n]
    assert len(parts) == status["parts"] >= 127
    assert len({n["name"] for n in nodes}) == len(nodes)
    assert len(doc["meshes"]) < len(parts)
    assert len(doc["materials"]) == status["materials"] >= 14
    assert "KHR_materials_transmission" in doc["extensionsUsed"]
    used = set()
    seen = set()
    triangles = 0
    for node in parts:
        p = doc["meshes"][node["mesh"]]["primitives"][0]
        used.add(p["material"])
        triangles += doc["accessors"][p["indices"]]["count"] // 3
        if p["indices"] in seen:
            continue
        seen.add(p["indices"])
        ai = p["attributes"]["POSITION"]
        coords = read(ai)
        normals = read(p["attributes"]["NORMAL"])
        assert len(normals) == len(coords) and all(
            abs(math.hypot(*v) - 1) < 1e-5 for v in normals
        )
        for key, fn in (("min", min), ("max", max)):
            assert doc["accessors"][ai][key] == [fn(c) for c in zip(*coords)]
        indices = [i for i, in read(p["indices"])]
        faces = list(zip(*[iter(indices)] * 3))
        kind = source[node["name"].split("[")[0]]["shape"]
        holes = {"plate": 91, "torus": 1}.get(kind, 0)
        topology(coords, faces, holes)
        if holes == 91:
            bores(coords, faces)
            # Negative control: a thin floating cap must fail even without
            # touching the existing bore boundary.
            first = len(coords)
            cap = [(-0.003, 0, -0.003), (0.003, 0, -0.003), (0, 0, 0.003)]
            try:
                bores(coords + cap, faces + [(first, first + 1, first + 2)])
            except AssertionError as e:
                assert str(e) == "blocked bore"
            else:
                raise AssertionError("undetected cap")
            assert math.isclose(max(x for x, y, z in coords), 0.0585, rel_tol=1e-6)
            assert math.isclose(max(z for x, y, z in coords), 0.0315, rel_tol=1e-6)
    assert len(used) == len(doc["materials"])
    assert triangles == status["triangles"] and len(seen) == status["shapes"]
    motion = doc["animations"][0]
    assert {"lever", "pointer"} <= set(
        nodes[c["target"]["node"]]["name"] for c in motion["channels"]
    )
    for sampler in motion["samplers"]:
        keys = read(sampler["input"])
        assert keys == sorted(set(keys)) and len(keys) == len(read(sampler["output"]))


def live(root):
    with subprocess.Popen(
        [CLI, "live", SCENE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as p:
        assert json.loads(p.stdout.readline())["bvh"] == "build"

        def send(cmd, ok=True):
            p.stdin.write((cmd if isinstance(cmd, str) else json.dumps(cmd)) + "\n")
            p.stdin.flush()
            result = json.loads(p.stdout.readline())
            assert result["ok"] == ok, result
            return result

        out = lambda filename: str(root / filename)
        preview = lambda filename: send(
            {"preview": {"width": 112, "spp": 3, "out": out(filename), "workers": 2}}
        )
        preview("initial.ppm")
        for bad in (
            "{",
            " " * (1024 * 1024 + 5),
            '{"time":1e309}',
            {"set": {"parts.boiler.radius": False}},
            {"set": {"parts.boiler": {"shape": "box", "size": [8, 2, 1]}}},
            {"set": {"parts.boiler.shape": ["box"]}},
            {"render": {"out": out("no.png"), "allow_software": True}},
            {"preview": {"out": out("no.png"), "vapor": False}},
            {
                "preview": {
                    "out": out("no.png"),
                    "vapor": {"base": [0, 0, 0], "height": 0, "density": 1},
                }
            },
            {
                "preview": {
                    "out": out("no.png"),
                    "vapor": {"base": [0, 0, 0], "height": 1, "density": -1},
                }
            },
            {
                "preview": {
                    "out": out("stages/001.ppm"),
                    "webgpu": True,
                    "spp": 5,
                    "progressive": out("stages"),
                }
            },
            {"render": {"out": out("no.png"), "webgpu": True, "depth": 2}},
            '{"time":0,"time":2}',
            {"time": None},
            {"set": {"parts.tray.radius": 5, "light": 30}},
            {"set": {"parts.tray.columns": True}},
            {"set": {"parts.rod.material": "typo"}},
            {"set": {"materials.walnut": {"preset": "unknown"}}},
            {"set": {"materials.glass": {"preset": "opticalGlass", "coat": 1}}},
            {
                "set": {
                    "materials.steel": {"preset": "stainlessSteel", "anisotropy": 1.1}
                }
            },
            {"set": {"parts.tower.parent": "tower"}},
            {"set": {"parts.tray.sides": 5}},
            {"set": {"camera.eye": [0, 138, 9]}},
            {"set": {"parts.boiler.radius": -1}},
            {"preview": {"out": out("bad.png"), "width": -1}},
            {"export": out("bogus.txt")},
        ):
            send(bad, False)
        assert not (root / "stages").exists() and not (root / "no.png").exists()
        preview("preserved.ppm")
        assert (root / "initial.ppm").read_bytes() == (
            root / "preserved.ppm"
        ).read_bytes()
        assert send({"set": {"parts.boiler.material": "enamel"}})["bvh"] == "reuse"
        preview("green.ppm")
        assert (root / "green.ppm").read_bytes() != (root / "initial.ppm").read_bytes()
        assert send({"set": {"parts.boiler.radius": 52}})["bvh"] == "refit"
        assert send({"time": 2.5})["bvh"] == "refit"
        preview("pose.ppm")
        send({"save": out("pose.json")})
        run(
            "preview",
            out("pose.json"),
            "--time",
            "2.5",
            "--width",
            "112",
            "--spp",
            "3",
            "--workers",
            "1",
            "--out",
            out("cold.ppm"),
        )
        assert (root / "cold.ppm").read_bytes() == (root / "pose.ppm").read_bytes()
        assert send({"set": {"parts.tray.rows": 6}})["bvh"] == "build"
        assert send({"inspect": True})["plate_bores"] == 78
        reset = send(
            {"set": {"parts": json.loads(SCENE.read_text())["parts"]}, "time": 0}
        )
        assert reset["bvh"] == "build" and reset["plate_bores"] == 91
        preview("restored.ppm")
        assert (root / "restored.ppm").read_bytes() == (
            root / "initial.ppm"
        ).read_bytes()
        send({"export": out("restored.glb")})
        run("export", SCENE, "--time", "0.0", "--out", root / "explicit.glb")
        assert (root / "restored.glb").read_bytes() == (
            root / "explicit.glb"
        ).read_bytes()
        p.stdin.close()
        assert p.wait(timeout=10) == 0


def small_scene(root):
    scene = root / "pair.json"
    parts = {
        "cheek": dict(
            shape="extrude",
            material="bronze",
            height=4,
            outline=[[-6, -3], [9, -3], [3, 5]],
            rot=[20, 34, 13],
            pos=[24, 12, 0],
            mirror="x",
        ),
        "pin": dict(
            shape="cylinder",
            material="bronze",
            height=18,
            radius=1.6,
            pos=[0, 9, 0],
            repeat=dict(count=2, step=[0, 16, 0]),
        ),
    }
    doc = dict(
        version=1,
        materials={"bronze": dict(color=[0.7, 0.3, 0.05], metal=1, rough=0.14)},
        camera=dict(eye=[60, 50, 120], target=[0, 10, 0], fov=37),
        parts=parts,
    )
    scene.write_text(json.dumps(doc))
    record = run("inspect", scene)
    assert record["parts"] == 4 and record["shapes"] == 3
    boxes = record["part_bounds_mm"]
    a, b = boxes["cheek"], boxes["cheek[mirror]"]
    assert set(record["isolated_aabbs"]) == {"cheek", "cheek[mirror]"}
    for i, v in enumerate(a):
        assert abs(v - (-b[(i + 3) % 6] if i % 3 == 0 else b[i])) < 0.0001
    # OBJ bakes the hierarchy, so this checks the actual reflected mesh
    # independently of the AABBs produced by the native worker.
    obj = root / "pair.obj"
    run("export", scene, "--out", obj)
    points = {}
    for line in obj.read_text().splitlines():
        if line.startswith("o "):
            current = line[2:]
            points[current] = []
        if line.startswith("v "):
            points[current].append(tuple(map(float, line.split()[1:])))
        if line.startswith("f "):
            for index in line.split()[1:]:
                i, j = map(int, index.split("//"))
                assert 1 <= i == j <= sum(map(len, points.values()))
    assert len(points["cheek"]) == len(points["cheek[mirror]"]) > 0
    for (x, y, z), mirrored in zip(points["cheek"], points["cheek[mirror]"]):
        assert math.dist((-x, y, z), mirrored) < 1e-7
    bench = run("benchmark", scene, "--width", "53", "--runs", "3", "--workers", "2")
    assert len(bench["ms"]) == 3 and bench["median_ms"] == sorted(bench["ms"])[1]
    assert len(bench["sha256"]) == 64
    auto = run("benchmark", scene, "--width", "53", "--runs", "2", "--device", "auto")
    assert auto["requested_device"] == "auto" and auto["device"] == "cpu"
    assert "threshold" in auto["device_fallback"] and auto["sha256"] == bench["sha256"]
    photo = run("benchmark", scene, "--width", "32", "--runs", "2", "--device", "cpu",
                "--photo", ROOT / "examples/studio/tabletop.json")
    assert photo["backend"] == "photoreal" and "depth" not in photo
    run("preview", scene, "--device", "gpu", "--depth", "2", "--out", root / "forced.png", ok=False)
    assert not (root / "forced.png").exists()
    for path, value in (
        ("parts.cheek.mirror", '"w"'),
        ("parts.cheek.mirror", "null"),
        ("parts.pin.repeat.count", "0"),
        ("parts.pin.repeat.step", "[0,0]"),
    ):
        run("set", scene, path, value, "--out", root / "rejected.json", ok=False)
    assert not (root / "rejected.json").exists()


def editable(root, glb):
    scene = root / "restored.json"
    report = run("import", glb, "--out", scene)
    assert report["time"] == 0
    assert run("diff", SCENE, scene)["changed"] == []
    run("export", scene, "--out", root / "roundtrip.glb")
    assert glb.read_bytes() == (root / "roundtrip.glb").read_bytes()
    shot = root / "posed.glb"
    run("export", scene, "--time", "2.5", "--out", shot)
    assert run("import", shot, "--out", root / "posed.json")["time"] == 2.5
    payload = glb.read_bytes()
    for bad in (
        payload[:15],
        payload[:-1],
        payload + b"x",
        payload[:-1] + bytes([payload[-1] ^ 1]),
        payload.replace(b'"rough":0.095', b'"rough":0.195', 1),
    ):
        file = root / "stale.glb"
        file.write_bytes(bad)
        run("import", file, "--out", root / "bad.json", ok=False)
        assert not (root / "bad.json").exists()


def linear_export(root):
    # Inspect the actual uncompressed OpenEXR scanlines and compare a
    # tone-mapped reconstruction to the PPM from a different worker count.
    width = 53
    hdr = root / "image.exr"
    ppm = root / "image.ppm"
    for path, workers in ((hdr, "2"), (ppm, "1")):
        run(
            "preview",
            SCENE,
            "--width",
            str(width),
            "--spp",
            "2",
            "--workers",
            workers,
            "--out",
            path,
        )
    data = hdr.read_bytes()
    assert struct.unpack_from("<2I", data) == (20000630, 2)
    i = 8
    while data[i]:
        i = data.index(0, data.index(0, i) + 1) + 1
        i += 4 + struct.unpack_from("<I", data, i)[0]
    offsets = struct.unpack_from(f"<{width}Q", data, i + 1)
    rgb = ppm.read_bytes().split(b"\n", 3)[-1]
    peak = 0
    for y, start in enumerate(offsets):
        assert struct.unpack_from("<2i", data, start) == (y, width * 12)
        for c in range(3):
            row = struct.unpack_from(
                f"<{width}f", data, start + 8 + (2 - c) * width * 4
            )
            for x, v in enumerate(row):
                peak = max(peak, v)
                v = max(v, 0)
                if v > 0.56:
                    v = 1 - 0.44 * math.exp(-((v - 0.56) / 0.44))
                srgb = 12.92 * v if v < 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055
                assert abs(rgb[3 * (y * width + x) + c] - round(srgb * 255)) <= 1
    assert 1 < peak <= 10 and offsets[-1] + 8 + 12 * width == len(data)


def volume(root):
    # The same plume may affect the foreground, never shine through an
    # opaque plate, and never change pixels when disabled.
    path = root / "plate.json"
    path.write_text(
        json.dumps(
            dict(
                version=1,
                camera=dict(eye=[0, 0, 200], target=[0, 0, 0], fov=26),
                materials={"dark": {"preset": "rubber"}},
                parts={"wall": dict(shape="box", material="dark", size=[150, 150, 4])},
            )
        )
    )

    def draw(name, z=40, density=4, seconds=0):
        dest = root / (name + ".ppm")
        flags = (
            ()
            if name == "plain"
            else (
                "--vapor",
                json.dumps(
                    dict(base=[0, -26, z], height=52, density=density, seconds=seconds)
                ),
            )
        )
        run("preview", path, "--width", "64", "--out", dest, *flags)
        return dest.read_bytes()

    plain = draw("plain")
    assert plain == draw("disabled", density=0) == draw("behind", z=-40)
    visible = draw("front")
    assert plain != visible and visible != draw("advected", seconds=1)
    run("preview", path, "--out", root / "no.png", "--vapor", "null", ok=False)
    assert not (root / "no.png").exists()


def views(root):
    """Four framed views, scaled lights and notes from the product guide's helper."""

    def call(scene, out, ok=True):
        p = subprocess.run(
            [sys.executable, ROOT / "studio/views.py", scene, "--width", "96", "--out", out],
            capture_output=True,
            timeout=45,
        )
        result = json.loads(p.stdout)
        assert not p.stderr and (p.returncode == 0) == ok == result["ok"], (p, result)
        return result

    result = call(ROOT / "examples/studio/mill.json", root / "mill")
    assert result["notes"] == [] and all(Path(v).stat().st_size for v in result["views"])
    light = json.loads(Path(result["photo"]["paper"]).read_text())
    assert light["textures"]["wood"] == {"pattern": "wood"} and light["bounces"] == 8
    call(ROOT / "examples/studio/mill.json", root / "mill", ok=False)

    def ball(**place):
        return {"shape": "sphere", "radius": 10, "material": "glass", **place}

    scene = {
        "version": 1,
        "camera": {"eye": [0, 50, 200], "target": [0, 10, 0], "fov": 30},
        "materials": {"glass": {"preset": "opticalGlass"}},
        "parts": {
            "low": ball(pos=[0, 15, 0]),
            "mover": ball(
                motion=[{"time": t, "pos": [200 * t, 15, 0], "rot": [0, 0, 0]} for t in (0, 1)]
            ),
        },
    }
    path = root / "ball.json"
    path.write_text(json.dumps(scene))
    result = call(path, root / "ball")
    # Size describes the current pose. The camera is centred on all of them.
    assert result["size_mm"][0] < 21 and abs(result["camera"]["target"][0] - 100) < 1, result
    assert "5 mm above the floor" in result["notes"][0], result
    assert json.loads(Path(result["photo"]["paper"]).read_text())["bounces"] == 24
    path.write_text("{}")
    assert "missing" in call(path, root / "empty", ok=False)["error"]


def main():
    devices = run("devices")
    assert devices["worker_built"] and devices["default"] == "cpu"
    assert devices["gpu_available"] == (not devices["software"] and not devices["reason"])
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        glb = root / "machine.glb"
        result = run("export", SCENE, "--out", glb)
        assert result["plate_bores"] == 91
        inspect(glb, result)
        original = glb.read_bytes()
        run("export", SCENE, "--out", glb, ok=False)
        assert glb.read_bytes() == original
        edited = root / "edited.json"
        run("set", SCENE, "parts.tray.radius", "2.5", "--out", edited)
        assert run("diff", SCENE, edited)["changed"] == ["parts.tray.radius"]
        for payload in (
            "{}",
            "[]",
            "null",
            '{"version":1,"version":2}',
            "NaN",
            "{} trailing",
        ):
            broken = root / "broken.json"
            broken.write_text(payload)
            run("validate", broken, ok=False)
        run("nonsense", SCENE, ok=False)
        run("preview", SCENE, "--width", "many", "--out", root / "no.png", ok=False)
        run(
            "preview",
            SCENE,
            "--out",
            root / "no.png",
            "--progressive",
            root / "no",
            ok=False,
        )
        run("render", SCENE, "--webgpu", "--out", root / "no.exr", ok=False)
        assert not (root / "no").exists() and not (root / "no.png").exists()
        live(root)
        small_scene(root)
        editable(root, glb)
        linear_export(root)
        volume(root)
        views(root)
        print(
            "PASS Studio: CLI, atomic edits, refit vs rebuild, GLB round-trip, HDR, topology and motion"
        )


if __name__ == "__main__":
    main()

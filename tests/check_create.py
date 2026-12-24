"""Black-box native authoring checks. No GPU, DCC, browser or node runtime."""

from base64 import b64decode, b64encode
from hashlib import sha256
import json
import struct
import zlib
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from studio.create import Scene, bounce, orbit
from examples.create.studies import STUDIES


def run(*args, ok=True):
    p = subprocess.run(
        [ROOT / "prisma", *map(str, args)], capture_output=True, text=True, timeout=90
    )
    assert p.returncode == int(not ok), (args, p.returncode, p.stdout[-1200:], p.stderr)
    out = json.loads(p.stdout.splitlines()[-1])
    assert out["ok"] == ok, out
    return out


def read(file):
    return json.loads(file.read_bytes())


def rpc(d):
    with subprocess.Popen(
        [ROOT / "prisma", "mcp"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as p:

        def send(method, params, notification=False):
            msg = dict(jsonrpc="2.0", method=method, params=params)
            if not notification:
                msg["id"] = 1
            print(json.dumps(msg), file=p.stdin, flush=True)
            if not notification:
                return json.loads(p.stdout.readline())

        assert "error" in send("tools/list", {})
        assert send(
            "initialize",
            dict(
                protocolVersion="2025-06-18",
                capabilities={},
                clientInfo=dict(name="studio-test", version="1"),
            ),
        )["result"]["capabilities"] == {"tools": {}}
        send("notifications/initialized", {}, True)
        assert {t["name"] for t in send("tools/list", {})["result"]["tools"]} == {
            "prisma_study",
            "prisma_preview",
            "prisma_render",
            "prisma_fit",
        }
        doc = json.loads(
            send("tools/call", dict(name="prisma_study", arguments=dict(subject="berry")))[
                "result"
            ]["content"][0]["text"]
        )
        for scene in ({}, dict(doc, extra="not allowed")):
            assert send("tools/call", dict(name="prisma_preview", arguments=dict(scene=scene)))[
                "result"
            ]["isError"]
        result = send(
            "tools/call", dict(name="prisma_preview", arguments=dict(scene=doc, width=64))
        )
        auto = send("tools/call", dict(name="prisma_preview", arguments=dict(scene=doc, width=64, device="auto")))
        content = auto["result"]["content"]
        device = json.loads(content[0]["text"])["render"]
        assert device["device"] == "cpu" and device["device_fallback"]
        assert content[1] == result["result"]["content"][1]
        image = result["result"]["content"][1]
        assert image["mimeType"] == "image/png" and b64decode(image["data"]).startswith(b"\x89PNG")
        assert send(
            "tools/call", dict(name="prisma_preview", arguments=dict(scene=doc, out="path"))
        )["result"]["isError"]
        render = send(
            "tools/call",
            dict(
                name="prisma_render",
                arguments={
                    "subject": "perfume",
                    "width": 48,
                    "spp": 4,
                    "set": {"parts.flacon_cap.height": 25},
                },
            ),
        )["result"]
        assert not render.get("isError"), render
        meta = json.loads(render["content"][0]["text"])["render"]
        assert meta["device"] == "cpu" and meta["backend"] == "photoreal" and meta["spp"] == 4
        # A named subject should preserve its lights and procedural finishes
        # when moving from MCP to the regular authoring and rendering CLI.
        expected = send(
            "tools/call", dict(name="prisma_render", arguments=dict(subject="berry", width=48, spp=4))
        )["result"]
        fruit, lights, png = (d / n for n in ("rpc-berry.json", "rpc-lights.json", "rpc-berry.png"))
        run("create", "berry", "--out", fruit, "--lighting", lights)
        run(
            "render", fruit, "--width", 48, "--spp", 4, "--workers", 3,
            "--photo", lights, "--device", "cpu", "--out", png,
        )
        assert png.read_bytes() == b64decode(expected["content"][1]["data"])
        for args in [
            {"subject": "dress", "scene": doc},
            {"subject": "dress", "photo": {"hdri": "/path"}},
            {"subject": "dress", "set": {"parts": None}},
            {"subject": "perfume", "set": {"parts.flacon_cap.shape": "boolean"}},
        ]:
            assert send("tools/call", dict(name="prisma_render", arguments=args))["result"][
                "isError"
            ]
        bad = send("tools/call", dict(name="prisma_fit", arguments={"png": "!bad"}))
        assert bad["result"]["isError"]
        payload = b64encode((d / "profile.png").read_bytes()).decode("ascii")
        result = send(
            "tools/call", dict(name="prisma_fit", arguments={"png": payload, "mode": "loft"})
        )["result"]
        assert not result.get("isError"), result
        assert json.loads(result["content"][1]["text"])["silhouette_iou"] > 0.89
        p.stdin.close()
        assert p.wait(timeout=5) == 0


def reference(d):
    # Analytic, off-centre stepped flask; includes a dark cap and tapered shoulder.
    ref = d / "reference.ppm"
    rgb = bytearray()
    for y in range(140):
        r = 10 if y < 35 else min(35, 10 + 1.25 * (y - 35))
        for x in range(120):
            rgb += bytes([52, 82, 120] if 10 <= y < 130 and abs(x - 49) <= r else [255] * 3)
    ref.write_bytes(b"P6\n120 140\n255\n" + rgb)
    for mode in ("lathe", "loft"):
        model = d / (mode + ".json")
        fit = run("fit", ref, "--mode", mode, "--height", 132, "--out", model)
        assert fit["silhouette_iou"] > 0.90, fit
        assert abs(fit["bounds_mm"][4] - 132) < 0.01
        assert not run("review", model)["edge_warnings"]
        print(mode, "reference silhouette IoU", round(fit["silhouette_iou"], 4))
    result = run(
        "challenge",
        model,
        "--reference",
        ref,
        "--width",
        96,
        "--runs",
        2,
        "--spp",
        3,
        "--out",
        d / "check",
    )
    report = read(Path(result["report"]))
    assert report["identical_png"] and len(report["runs"]) == 3
    assert report["review"]["silhouette_iou"] > 0.90
    assert (d / "check" / "front-diff.png").is_file()
    assert report["final_sha256"] == report["crosscheck_sha256"]
    assert sha256((d / "check" / "final.png").read_bytes()).hexdigest() == report["final_sha256"]
    assert report["review"]["reference_sha256"] == sha256(ref.read_bytes()).hexdigest()
    run("challenge", model, "--out", d / "check", ok=False)
    run("fit", ref, "--out", model, ok=False)

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    rgba = b"".join(
        b"\x00"
        + b"".join(
            bytes([30, 69, 140, int(y > 5 and y < 84 and abs(x - y * 0.2 - 33) < 15) * 255])
            for x in range(96)
        )
        for y in range(96)
    )
    png = d / "profile.png"
    image = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 96, 96, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rgba))
        + chunk(b"IEND", b"")
    )
    png.write_bytes(image)
    fit = run("fit", png, "--mode", "loft", "--out", d / "asymmetric.json")
    assert fit["reference_mask"] == "alpha" and fit["silhouette_iou"] > 0.89
    print("loft with alpha", round(fit["silhouette_iou"], 4))
    png.write_bytes(image[:-2])
    run("fit", png, "--out", d / "fail.json", ok=False)
    png.write_bytes(image)
    ref.write_bytes(b"invalid")
    run("fit", ref, "--out", d / "bad.json", ok=False)


def two_views(d):
    # Aperture in the front; a step on only one side. Both the hole and
    # the sign of Z must survive. First withhold the second image.
    def mask(name, inside):
        out = d / (name + ".ppm")
        data = bytearray(b"P6\n120 120\n255\n")
        for y in range(120):
            for x in range(120):
                active = 10 <= y < 110 and inside(x, y)
                data.extend((35, 82, 150) if active else (252, 252, 252))
        out.write_bytes(data)
        return out

    front = mask("front", lambda x, y: 20 <= x < 100 and not (38 <= x < 82 and 32 <= y < 85))
    side = mask("side", lambda x, y: 36 <= x < (84 if y >= 66 else 56))
    one, two = d / "one.json", d / "two.json"
    run("fit", front, "--mode", "hull", "--height", 100, "--out", one)
    holdout = run("review", one, "--side", side)
    inflated = d / "inflated.json"
    result = run("fit", front, "--mode", "inflate", "--height", 100, "--out", inflated)
    assert result["silhouette_iou"] > 0.9
    assert not run("review", inflated)["edge_warnings"]
    fit = run("fit", front, "--mode", "hull", "--side", side, "--height", 100, "--out", two)
    print(
        "front / blind side / fitted side",
        *(
            round(v, 4)
            for v in [
                fit["silhouette_iou"],
                holdout["side_silhouette_iou"],
                fit["side_silhouette_iou"],
            ]
        ),
        flush=True,
    )
    assert fit["silhouette_iou"] > 0.91 and fit["side_silhouette_iou"] > 0.89, fit
    assert holdout["side_silhouette_iou"] < fit["side_silhouette_iou"] - 0.12
    assert not run("review", two)["edge_warnings"]
    assert abs(fit["bounds_mm"][4] - 100) < 0.001 and abs(fit["bounds_mm"][5] - 24) < 0.001
    run("fit", front, "--side", side, "--out", d / "invalid.json", ok=False)
    run(
        "fit",
        front,
        "--mode",
        "hull",
        "--side",
        side,
        "--depth-ratio",
        1,
        "--out",
        d / "ambiguous.json",
        ok=False,
    )
    photo = d / "lens.json"
    photo.write_text(json.dumps({"focal_mm": 120, "hdri": "benchmarks/espresso/photo/studio.hdr"}))
    report = d / "holdout"
    result = run(
        "challenge",
        one,
        "--photo",
        photo,
        "--side",
        side,
        "--min-side-iou",
        0.95,
        "--runs",
        1,
        "--width",
        48,
        "--spp",
        4,
        "--out",
        report,
        ok=False,
    )
    assert "side_silhouette_iou" in result["error"]
    info = read(report / "report.json")
    assert (
        info["missed_targets"] == ["side_silhouette_iou"] and (report / "side-diff.png").is_file()
    )
    assert (
        info["asset_sha256"]["hdri"]
        == sha256((ROOT / "benchmarks/espresso/photo/studio.hdr").read_bytes()).hexdigest()
    )
    assert 17.0 < info["review"]["pinhole_fov"] < 17.1
    assert read(report / "photo.json") == read(photo)
    run("challenge", one, "--min-iou", 0.95, "--out", d / "no-ref", ok=False)
    assert not (d / "no-ref").exists()
    data = read(two)
    data["parts"]["subject"]["front"][0] = "01;0"
    bad = d / "bad-hull.json"
    bad.write_text(json.dumps(data))
    run("validate", bad, ok=False)


def motion(d):
    s = Scene()
    s.material("brass", "polishedBrass")
    for i in (-1, 1):
        s.part("ball" + str(i), "sphere", "brass", radius=10, pos=[i * 22, 60, 0])
    bounce(s, {"ball-1": [200, 0, 0], "ball1": [-200, 0, 0]}, seconds=0.3)
    for part in s.parts.values():
        assert min(f["pos"][1] for f in part["motion"]) >= 10
    assert s.parts["ball1"]["motion"][-1]["pos"][0] > 22
    report = s.render(d / "balls.png", width=64, spp=2, time=0.25, device="auto")
    assert report["device"] == "cpu" and report["requested_device"] == "auto"
    assert (d / "balls.png").stat().st_size > 150
    path = orbit(s.data["camera"])
    assert abs(path[-1]["eye"][0] - path[0]["eye"][0]) < 0.001
    # A tracking adjustment at one key must not accumulate in other keys
    # or mutate a camera loaded from JSON (whose target is a list).
    camera = json.loads(json.dumps(s.data["camera"]))
    track = orbit(camera)
    track[0]["target"][1] += 9
    assert camera["target"] == track[1]["target"] != track[0]["target"]
    f = d / "path.json"
    f.write_text(json.dumps(path))
    scene = d / "dress.json"
    cmd = run(
        "animate",
        scene,
        "--photo",
        "examples/studio/tabletop.json",
        "--start",
        0,
        "--end",
        0.2,
        "--fps",
        10,
        "--width",
        48,
        "--spp",
        4,
        "--slices",
        2,
        "--camera",
        f,
        "--out",
        d / "frames",
    )
    assert cmd["frames"] == 2
    assert len({p.read_bytes() for p in (d / "frames").glob("*.png")}) == 2

    for subject in ("splash", "dress"):
        scene = d / (subject + ".json")
        with subprocess.Popen(
            [ROOT / "prisma", "live", scene],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as p:
            assert json.loads(p.stdout.readline())["ok"]
            poses = []
            for i, t in enumerate([0, 0.125, 0.25, 0.125, 0]):
                model = d / f"{subject}{i}.glb"
                for msg in [dict(time=t), dict(export=str(model))]:
                    print(json.dumps(msg), file=p.stdin, flush=True)
                    reply = json.loads(p.stdout.readline())
                    assert reply["ok"], reply
                poses.append(model.read_bytes())
            assert poses[0] == poses[4] and poses[1] == poses[3] and len(set(poses)) == 3
            p.stdin.close()
        standalone = d / (subject + "-alone.glb")
        run("export", scene, "--time", 0.125, "--out", standalone)
        assert standalone.read_bytes() == poses[1]
        recovered = d / (subject + "-restored.json")
        run("import", standalone, "--out", recovered)
        assert read(recovered) == read(scene)


def cloth_glb(d):
    from studio.gltf_import import load_gltf

    source = d / "character.json"
    baked = d / "baked.glb"
    result = run("export", source, "--bake-cloth", 0.5, "--keys", 5, "--out", baked)
    assert result["cloth_keys"] == 5
    ir = load_gltf(baked)
    clip = ir.animations[0]
    assert len(clip.morph_tracks) == 4 and clip.transform_tracks
    for i, track in enumerate(clip.morph_tracks):
        values = [k.value[0] for k in track.weights]
        assert values == [int(k == i + 1) for k in range(5)]
    mesh = next(m for m in ir.geometries if m.morph_targets)
    assert len(mesh.morph_targets) == 4
    for i, m in enumerate(mesh.morph_targets):
        # Read with the separate glTF importer, ignoring editable extras.
        # Each key must match a fresh simulation, not just contain nonzero deltas.
        posed = d / f"posed{i}.glb"
        run("export", source, "--time", (i + 1) / 8, "--out", posed)
        expected = next(g for g in load_gltf(posed).geometries if g.name == mesh.name)
        for values, deltas, target in (
            (mesh.positions, m.position_deltas, expected.positions),
            (mesh.normals, m.normal_deltas, expected.normals),
        ):
            assert len(target) == len(deltas) == len(values) > 0
            assert (
                max(
                    abs(a + b - c)
                    for v, dv, w in zip(values, deltas, target)
                    for a, b, c in zip(v, dv, w)
                )
                < 2e-6
            )
    recovered = d / "baked.json"
    run("import", baked, "--out", recovered)
    assert read(source) == read(recovered)
    for scene, opts in [
        ("perfume", ()),
        ("splash", ()),
        ("dress", ("--time", 0.2)),
        ("dress", ("--keys", 40)),
    ]:
        run(
            "export",
            d / (scene + ".json"),
            "--bake-cloth",
            1,
            *opts,
            "--out",
            d / "bad-bake.glb",
            ok=False,
        )
        assert not (d / "bad-bake.glb").exists()


def checks(d):
    for name in STUDIES:
        dest = d / (name + ".json")
        rig = d / (name + "-lighting.json")
        result = run("create", name, "--out", dest, "--time", 0.18, "--lighting", rig)
        output = run(
            "render",
            dest,
            "--photo",
            rig,
            "--width",
            48,
            "--spp",
            4,
            "--time",
            0.18,
            "--out",
            d / (name + ".png"),
        )
        assert output["backend"] == "photoreal" and output["device"] == "cpu"
        assert result["triangles"] > 100
        review = run("review", dest, "--time", 0.18)
        issues = review["edge_warnings"]
        print(name, review["triangles"], review["warnings"], list(issues)[:5], flush=True)
        assert review["visible_pixels"] > 300 and not review["warnings"]
        assert all(
            k.endswith("_skirt") and v["repeated_directed_edges"] == 0 for k, v in issues.items()
        ), issues
        if name == "sneaker":
            assert not any(k.startswith("lace") for k in review["hidden"])
    doc = read(d / "perfume.json")
    doc["camera"]["eye"] = [0, 70, 30]
    doc["parts"]["flacon"]["pos"] = [0, 3, 0]
    bad = d / "bad-frame.json"
    bad.write_text(json.dumps(doc))
    fixed = run("review", bad, "--ground", "--out", d / "fixed.json")
    assert fixed["before"]["warnings"] and not fixed["after"]["warnings"], fixed
    for subject, node, attr, value in [
        ("splash", "pour", "lattice", 99),
        ("splash", "pour", "width", 3),
        ("dress", "alma_skirt", "columns", True),
        ("dress", "alma_skirt", "obstacles", [[1]]),
        ("sneaker", "upper", "brushes", []),
        ("sneaker", "upper", "resolution", 9999),
    ]:
        obj = read(d / (subject + ".json"))
        obj["parts"][node][attr] = value
        bad.write_text(json.dumps(obj))
        run("validate", bad, ok=False)
    reference(d)
    two_views(d)
    motion(d)
    cloth_glb(d)
    rpc(d)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        checks(Path(tmp))
    print("Native creation, topology, camera repair, fit, replay, GLB, MCP and CPU parity passed.")

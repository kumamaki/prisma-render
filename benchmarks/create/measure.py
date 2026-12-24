"""Run all eight CPU challenges and compare incremental vs fresh simulation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "studio"))
from author import studies
from cli import Session


def command(*args):
    p = subprocess.run([ROOT / "prisma", *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stdout + p.stderr)
    return json.loads(p.stdout)


def replay(scene, ticks):
    """Alternate fresh and streaming workers. Time only model + geometry update.
    Compare the geometry bytes, not the embedded pose metadata."""
    doc = json.loads(scene.read_bytes())
    result = []

    def sample(session, t):
        data = session.update(doc, t / 120, skip_unchanged=True)
        h = sha256()
        for i, p in enumerate(session.model.objects):
            if p.name in ("pour", "alma_skirt"):
                h.update(session.request("mesh " + str(i)))
        assert h.digest() != sha256().digest()
        return data["update_ms"], h.hexdigest()

    def fresh(tick):
        with subprocess.Popen(
            [ROOT / "build/studio"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as worker:
            return sample(Session(worker), tick)

    with subprocess.Popen(
        [ROOT / "build/studio"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as worker:
        live = Session(worker)
        for i, t in enumerate(ticks):
            if i % 2 == 0:
                a = fresh(t)
                b = sample(live, t)
            else:
                b = sample(live, t)
                a = fresh(t)
            assert a[1] == b[1], (scene, t, a, b)
            result.append(dict(tick=t, fresh_ms=a[0], incremental_ms=b[0], mesh_sha256=a[1]))
    assert len(set(row["mesh_sha256"] for row in result)) > 1
    return dict(
        poses=result,
        fresh_ms=median(r["fresh_ms"] for r in result[1:]),
        incremental_ms=median(r["incremental_ms"] for r in result[1:]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--spp", type=int, default=8)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--photo", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    data = dict(system=platform.platform(), cpu=platform.processor(), studies={}, replay={})
    if Path("/proc/cpuinfo").is_file():
        data["cpu"] = next(
            (
                l.split(":", 1)[1].strip()
                for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")
            ),
            data["cpu"],
        )
    for name in studies():
        scene = out / (name + ".json")
        rig = out / (name + "-rig.json")
        command("create", name, "--out", scene, "--lighting", rig)
        t = 0.133 if name == "splash" else 0.18
        result = command(
            "challenge",
            scene,
            "--out",
            out / name,
            "--time",
            t,
            "--width",
            args.width,
            "--spp",
            args.spp,
            "--workers",
            args.workers,
            "--runs",
            args.runs,
            *(["--photo", rig] if args.photo else []),
        )
        report = json.loads(Path(result["report"]).read_bytes())
        assert report["identical_png"] and report["review"]["visible_pixels"] > 0
        data["studies"][name] = dict(
            triangles=report["review"]["triangles"],
            warnings=report["review"]["warnings"],
            png=report["runs"][0]["sha256"],
            total_ms=report["median_total_ms"],
            render_ms=report["median_render_ms"],
        )
        if name in ("splash", "dress"):
            data["replay"][name] = replay(scene, range(12, 49, 4))
        print(name, data["studies"][name], flush=True)
    (out / "measurements.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()

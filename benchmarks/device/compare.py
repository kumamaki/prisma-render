"""Matched Studio renders. Hardware only unless --validate-software is explicit."""

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "studio"))
from cli import Session, read
from device import probe_adapter


def compare(a, b):
    diffs = [abs(x - y) for x, y in zip(a, b)]
    return dict(
        rmse=round(math.sqrt(sum(d * d for d in diffs) / len(diffs)), 5),
        max_channel=max(diffs),
        channels_within_2_pct=round(100 * sum(d <= 2 for d in diffs) / len(diffs), 4),
        identical=a == b,
    )


def measure(session, args, folder, name, options, software):
    images, timings, digests = {}, {"cpu": [], "gpu": []}, {}
    adapter = None
    for pair in range(args.runs + 1):
        for mode in (("cpu", "gpu") if pair % 2 == 0 else ("gpu", "cpu")):
            path = folder / f"{name}-{mode}.ppm"
            opts = dict(options, width=args.width, spp=args.spp, device=mode, out=str(path))
            if mode == "cpu":
                opts["workers"] = args.workers
            elif software:
                opts["allow_software"] = True
            shot = session.action({"render": opts})
            if shot["device"] != mode:
                raise ValueError("unexpected device")
            if mode == "gpu":
                current = (shot["backend"], shot.get("adapter", ""))
                if shot["fallback"] != software or (adapter and current != adapter):
                    raise ValueError("adapter changed during measurement")
                adapter = current
            raw = path.read_bytes()
            header = f"P6\n{args.width} {args.width}\n255\n".encode()
            pixels = raw[len(header):]
            if not raw.startswith(header) or len(pixels) != args.width**2 * 3:
                raise ValueError("invalid image")
            digest = hashlib.sha256(raw).hexdigest()
            if digests.setdefault(mode, digest) != digest:
                raise ValueError(f"{name}: non-repeatable {mode} output")
            if pair and not (software and mode == "gpu"):
                timings[mode].append(shot["total_ms"])
            images[mode] = pixels
            if pair != args.runs:
                path.unlink()
    cpu = statistics.median(timings["cpu"])
    gpu = None if software else statistics.median(timings["gpu"])
    return dict(
        case=name, backend=adapter[0], adapter=adapter[1], software=software,
        cpu_ms=timings["cpu"], cpu_median_ms=cpu, gpu_ms=timings["gpu"] or None,
        gpu_median_ms=gpu, speedup=round(cpu / gpu, 4) if gpu else None,
        ppm_sha256=digests, **compare(images["cpu"], images["gpu"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--spp", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--validate-software", action="store_true")
    args = parser.parse_args()
    if not (2 <= args.runs <= 100 and 1 <= args.width <= 2048 and 1 <= args.spp <= 256):
        parser.error("use 2–100 pairs, 1–2048 px and 1–256 spp")
    adapter = probe_adapter()
    if adapter.reason:
        parser.error(adapter.reason)
    if adapter.software and not args.validate_software:
        parser.error("hardware required; --validate-software checks images only")
    args.out.mkdir(parents=True, exist_ok=False)
    espresso = ROOT / "benchmarks/espresso"
    studies = [
        ("dial", ROOT / "examples/studio/dial.json", read(ROOT / "examples/studio/tabletop.json")),
        ("espresso", espresso / "espresso.json", dict(
            hdri=str(espresso / "photo/studio.hdr"), rotation=-60, gain=.8, focal_mm=72,
            f_stop=8, bounces=6, denoise=True, tonemap="agx", glare=.04)),
    ]
    binary = ROOT / "build/studio"
    cpu = platform.processor()
    if Path("/proc/cpuinfo").is_file():
        cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), cpu)
    report = dict(system=platform.platform(), cpu=cpu, workers=args.workers or "auto",
                  width=args.width, spp=args.spp, pairs=args.runs,
                  worker_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), results=[])
    with subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        session = Session(worker)
        for name, scene, photo in studies:
            session.update(read(scene))
            for kind, settings in (("fast", dict(depth=1)), ("photo", dict(photo=photo))):
                result = measure(session, args, args.out, f"{name}-{kind}", settings, adapter.software)
                report["results"].append(result)
                print(json.dumps(result), flush=True)
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

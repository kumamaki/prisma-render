"""Matched output checks, first-hit diagnostics and measured CPU render runs."""

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import time

from model import count, read, require, number
from vision import review, pixels, coverage, normalize, iou
from export import png


def digest(path):
    value = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def hardware():
    info = dict(
        architecture=platform.machine(),
        system=platform.system(),
        python=platform.python_version(),
        cpu=platform.processor(),
        logical_cpus=os.cpu_count(),
    )
    if hasattr(os, "sched_getaffinity"):
        info["available_cpus"] = len(os.sched_getaffinity(0))
    path = Path("/proc/cpuinfo")
    if path.is_file():
        info["cpu"] = next(
            (
                line.split(":", 1)[1].strip()
                for line in path.read_text().splitlines()
                if line.startswith("model name") and ":" in line
            ),
            info["cpu"],
        )
    return info


def photo_assets(photo):
    # Called after validating settings with the same path allowlist used by the renderer.
    assets = {}
    if "hdri" in photo:
        assets["hdri"] = digest(photo["hdri"])
    for material, texture in photo.get("textures", {}).items():
        for key in ("color", "roughness", "normal", "height"):
            if key in texture:
                assets[f"textures.{material}.{key}"] = digest(texture[key])
    return assets


def comparison(session, reference, side, fov, score):
    # A diagnostic ID map, not a composite of reference or render pixels.
    width = 192
    mask, _ = coverage(session, width, side=side, fov=fov)
    candidate = normalize(mask, width, width)
    require(iou(candidate, reference.normalized) == score, "review changed during measurement")
    palette = (
        bytes.fromhex("142238"),
        bytes.fromhex("ef6849"),
        bytes.fromhex("25bad5"),
        bytes.fromhex("eef2f6"),
    )
    rgb = b"".join(palette[a * 2 + b] for a, b in zip(reference.normalized, candidate))
    return png(160, rgb)


def measure(session, args, binary, reference, initial, side=None):
    from cli import save

    out = Path(args.out)
    count(args.runs, 1, 20)
    count(args.width, 16, 4096)
    count(args.spp)
    count(args.workers, 1, 128)
    targets = {}
    if args.min_iou is not None:
        require(reference is not None, "--min-iou requires --reference")
        targets["silhouette_iou"] = number(args.min_iou, 0, 1)
    if args.min_side_iou is not None:
        require(side is not None, "--min-side-iou requires --side")
        targets["side_silhouette_iou"] = number(args.min_side_iou, 0, 1)
    options = dict(width=args.width, spp=args.spp, workers=args.workers, device="cpu")
    if args.photo:
        from photo import settings

        options["photo"] = read(args.photo)
        list(settings(options["photo"], session.model.materials))
    out.mkdir(parents=True, exist_ok=False)
    doc = session.model.data
    if args.photo:
        save(
            str(out / "photo.json"),
            (json.dumps(options["photo"], indent=2, allow_nan=False) + "\n").encode(),
        )
    # Preserve the scene, pose and preflight separately from render timings.
    session.action({"save": str(out / "scene.json")})
    started = time.perf_counter()
    fov = doc["camera"]["fov"]
    if "focal_mm" in options.get("photo", {}):
        fov = math.degrees(2 * math.atan(18 / options["photo"]["focal_mm"]))
    audit = review(session, reference, deep=True, side=side, fov=fov)
    audit["pinhole_fov"] = fov
    geometry_ms = round(1000 * (time.perf_counter() - started), 3)
    if reference:
        save(
            str(out / "front-diff.png"),
            comparison(session, reference, False, fov, audit["silhouette_iou"]),
        )
    if side:
        save(
            str(out / "side-diff.png"),
            comparison(session, side, True, fov, audit["side_silhouette_iou"]),
        )
    session.action({"export": str(out / "model.glb")})
    cam = doc["camera"]
    x, y, z = [a - b for a, b in zip(cam["eye"], cam["target"])]
    for i, a in enumerate((0, math.pi / 2, math.pi)):
        offset = [x * math.cos(a) + z * math.sin(a), y, z * math.cos(a) - x * math.sin(a)]
        eye = [u + v for u, v in zip(cam["target"], offset)]
        session.action({"set": {"camera.eye": eye, "camera.fov": fov}})
        session.action(
            {
                "preview": dict(
                    out=str(out / f"view-{i}.png"),
                    width=min(320, args.width),
                    spp=2,
                    workers=args.workers,
                )
            }
        )
    session.update(doc, args.time)
    renders = []
    for i in range(args.runs + 1):
        path = out / ("final.png" if i == 1 else f"pass-{i}.png")
        result = session.action({"render": dict(options, out=str(path))})
        require(result.get("device") == "cpu", "unexpected compute device")
        renders.append(
            dict(
                warmup=i == 0,
                sha256=digest(path),
                render_ms=result["render_ms"],
                total_ms=result["total_ms"],
            )
        )
    measured = renders[1:]
    hashes = {r["sha256"] for r in renders}
    # Independent worker count, same scene and exact requested quality.
    check = out / "crosscheck.png"
    session.action({"render": dict(options, out=str(check), workers=1 if args.workers != 1 else 2)})
    same = hashes == {digest(check)}
    _, _, _, rgb, _ = pixels(out / "final.png", limit=64 << 20)
    colors = zip(rgb[::3], rgb[1::3], rgb[2::3])
    dark = white = 0
    for p in colors:
        dark += max(p) <= 2
        white += min(p) >= 253
    n = args.width**2
    if reference:
        # Compare object colours only, not the background or a differently
        # sized crop. This is a colour diagnostic, not a pixel-perfect score.
        grid = min(args.width, 512)
        mask, _ = coverage(session, grid, fov=fov)
        if sum(mask):
            step = args.width / grid
            totals = [0, 0, 0]
            for j, valid in enumerate(mask):
                if valid:
                    x, y = int((j % grid + 0.5) * step), int((j // grid + 0.5) * step)
                    for c in range(3):
                        totals[c] += rgb[(y * args.width + x) * 3 + c]
            audit["mean_srgb_delta_255"] = [
                round(v / sum(mask) - b, 3) for v, b in zip(totals, reference.srgb)
            ]
    if reference or side:
        audit["threshold"] = args.threshold
    failed = [k for k, v in targets.items() if audit[k] < v]
    report = dict(
        targets=targets,
        missed_targets=failed,
        protocol="prisma-cpu-1",
        hardware=hardware(),
        photo_sha256=digest(out / "photo.json") if args.photo else None,
        asset_sha256=photo_assets(options.get("photo", {})),
        binary_sha256=digest(binary),
        scene_sha256=digest(out / "scene.json"),
        pose_s=args.time,
        crosscheck_workers=1 if args.workers != 1 else 2,
        options=options,
        build=initial,
        review=audit,
        glb_sha256=digest(out / "model.glb"),
        review_ms=geometry_ms,
        levels=dict(near_black=dark / n, near_white=white / n),
        runs=renders,
        final_sha256=digest(out / "final.png"),
        identical_png=same,
        crosscheck_sha256=digest(check),
        median_render_ms=median(x["render_ms"] for x in measured),
        median_total_ms=median(x["total_ms"] for x in measured),
    )
    target = str(out / "report.json")
    save(target, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    require(same, "CPU PNG mismatch; inspect " + target)
    require(not failed, "missed " + ", ".join(failed) + "; inspect " + target)
    return dict(
        report=target,
        median_total_ms=report["median_total_ms"],
        identical_png=same,
        silhouette_iou=audit.get("silhouette_iou"),
        side_silhouette_iou=audit.get("side_silhouette_iou"),
        warnings=audit["warnings"],
    )

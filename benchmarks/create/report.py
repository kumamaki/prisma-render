"""Package one or more unmodified 'prisma challenge' folders in offline HTML."""

import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import struct


def check(ok, message):
    if not ok:
        raise ValueError(message)


def bundle(path):
    folder = Path(path)

    def read(name, digest=None):
        source = folder / name
        check(source.is_file() and source.stat().st_size <= 96 << 20, f"invalid {source}")
        data = source.read_bytes()
        check(digest is None or sha256(data).hexdigest() == digest, f"hash mismatch: {source}")
        return data

    def image(name, digest=None):
        data = read(name, digest)
        check(data.startswith(b"\x89PNG\r\n\x1a\n"), f"not a PNG: {name}")
        w, h = struct.unpack_from(">II", data, 16)
        check(0 < w == h <= 4096, f"invalid image size: {name}")
        return "data:image/png;base64," + b64encode(data).decode("ascii")

    root = json.loads(read("report.json"))
    check(root["protocol"] == "prisma-cpu-1", "unsupported report")
    opts = root["options"]
    check(opts["device"] == "cpu", "not a CPU report")
    read("model.glb", root["glb_sha256"])
    read("scene.json", root["scene_sha256"])
    if "photo" in opts:
        check(
            json.loads(read("photo.json", root["photo_sha256"])) == opts["photo"],
            "settings mismatch",
        )
    runs = root["runs"]
    check(
        len(runs) > 1 and runs[0]["warmup"] and not any(r["warmup"] for r in runs[1:]),
        "invalid warmup",
    )
    durations = [r["total_ms"] for r in runs[1:]]
    check(median(durations) == root["median_total_ms"] and min(durations) > 0, "unmatched timing")
    for i, r in enumerate(runs):
        read("final.png" if i == 1 else f"pass-{i}.png", r["sha256"])
    read("crosscheck.png", root["crosscheck_sha256"])
    check(root["final_sha256"] == runs[1]["sha256"], "wrong final pass")
    identical = {r["sha256"] for r in runs} == {root["crosscheck_sha256"]}
    check(
        identical == root["identical_png"] and opts["workers"] != root["crosscheck_workers"],
        "invalid cross-check",
    )
    review = root["review"]
    views = {"Final": image("final.png", root["final_sha256"])}
    for i, label in enumerate(("Camera", "Right", "Back")):
        views[label] = image(f"view-{i}.png")
    for label, key, file in (
        ("Mask", "silhouette_iou", "front"),
        ("Side mask", "side_silhouette_iou", "side"),
    ):
        if key in review:
            views[label] = image(f"{file}-diff.png")
    # Do not embed local paths, scene contents, or private reference images.
    return dict(
        title=folder.resolve().name.replace("-", " ").replace("_", " ").title(),
        mode="Photoreal" if "photo" in opts else "Fast",
        width=opts["width"],
        spp=opts["spp"],
        workers=opts["workers"],
        check=root["crosscheck_workers"],
        cpu=root["hardware"]["cpu"] or root["hardware"]["architecture"],
        times=durations,
        total=median(durations),
        update=root["build"]["update_ms"],
        triangles=review["triangles"],
        visible=review["visible_pixels"],
        warnings=review["warnings"],
        identical=identical,
        sha=root["final_sha256"],
        seconds=root["pose_s"],
        missed=root["missed_targets"],
        front=review.get("silhouette_iou"),
        side=review.get("side_silhouette_iou"),
        views=views,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.dumps(
        [bundle(p) for p in args.folders], separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("report.html.in").read_text()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        f.write(template.replace("/*CHALLENGES*/[]", data))
    print(args.out)


if __name__ == "__main__":
    main()

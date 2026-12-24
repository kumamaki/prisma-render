"""Command glue for authoring, review and reproducible CPU challenges."""

import json
import subprocess
from pathlib import Path
import sys

from model import read, require

COMMANDS = {
    "create": "start from one of eight editable studies",
    "fit": "build an initial shape from clean front or paired silhouette images",
    "review": "inspect framing, topology and reference overlap",
    "challenge": "save CPU results, timing, hashes, comparisons and a GLB",
    "mcp": "serve local modeling and render tools over standard input/output",
}


def commands(jobs):
    for name in COMMANDS:
        p = jobs.add_parser(
            name, allow_abbrev=False, help=COMMANDS[name], description=COMMANDS[name]
        )
        if name == "mcp":
            continue
        p.add_argument(
            "source",
            help=("study: " + ", ".join(studies()))
            if name == "create" and sys.argv[1:2] == ["create"]
            else ("reference image" if name == "fit" else "Studio JSON"),
        )
        p.add_argument("--out", required=name != "review")
        p.add_argument("--time", type=float, default=0)
        if name == "create":
            p.add_argument("--lighting", help="save a separate, fitted Photoreal rig")
        if name == "fit":
            p.add_argument("--height", type=float, default=150)
            p.add_argument("--mode", choices=("lathe", "loft", "hull", "inflate"), default="lathe")
            p.add_argument("--depth-ratio", type=float)
        if name != "create":
            p.add_argument("--threshold", type=int, default=32)
            p.add_argument("--side", help="second silhouette from 90 degrees to camera right")
        if name in ("review", "challenge"):
            p.add_argument("--reference")
        if name == "review":
            p.add_argument("--frame", action="store_true")
            p.add_argument("--ground", action="store_true")
        if name == "challenge":
            p.add_argument("--width", type=int, default=384)
            p.add_argument("--spp", type=int, default=8)
            p.add_argument("--workers", type=int, default=3)
            p.add_argument("--runs", type=int, default=3)
            p.add_argument("--min-iou", type=float, help="required front mask IoU, 0..1")
            p.add_argument("--min-side-iou", type=float, help="required right-view mask IoU, 0..1")
            p.add_argument("--photo")


def studies():
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from examples.create.studies import STUDIES

    return STUDIES


def study(name):
    require(name in studies(), "choose a study: " + ", ".join(studies()))
    from examples.create.studies import build

    # Normalize tuples just as if the scene had arrived on stdin.
    return json.loads(json.dumps(build(name), allow_nan=False))


def run(args, binary, session_type):
    from cli import output
    from vision import Reference, frame, review

    if args.job == "mcp":
        from agent_stdio import serve

        return serve(binary, session_type)
    ref = None
    side = Reference(args.side, args.threshold) if getattr(args, "side", None) else None
    if args.job == "create":
        data = study(args.source)
    elif args.job == "fit":
        ref = Reference(args.source, args.threshold)
        data = ref.model(args.height, args.mode, args.depth_ratio, side)
    else:
        data = read(args.source)
        if args.reference:
            ref = Reference(args.reference, args.threshold)
    with subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        session = session_type(worker)
        result = session.update(data, args.time)
        if args.job == "challenge":
            from challenge import measure

            result = measure(session, args, binary, ref, result, side)
        elif args.job == "review":
            require(
                bool(args.out) == (args.frame or args.ground),
                "use --out with --frame or --ground to write a corrected copy",
            )
            result = review(session, ref, deep=True, side=side)
            if args.out:
                frame(session, ground=args.ground)
                result = dict(
                    before=result,
                    after=review(session, ref, deep=True, side=side),
                    **session.action({"save": args.out}),
                )
        else:
            if args.job == "fit":
                result.update(review(session, ref, side=side))
            if args.job == "create" and args.lighting:
                from cli import save

                sizes = result["bounds_mm"]
                span = max(b - a for a, b in zip(sizes, sizes[3:]))
                require(
                    Path(args.out).resolve() != Path(args.lighting).resolve()
                    and not Path(args.out).exists(),
                    "use separate new scene and lighting paths",
                )
                from examples.create.studies import studio_lights

                rig = studio_lights(args.source, data, span)
                result["lighting"] = save(
                    args.lighting, (json.dumps(rig, indent=2) + "\n").encode()
                )
            result.update(session.action({"save": args.out}))
        output(ok=True, **result)

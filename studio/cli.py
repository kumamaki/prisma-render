"""Prisma Studio. One-shot actions and a transactional JSON Lines editing session."""

import argparse
from hashlib import sha256
from statistics import median
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import export
import photo
from model import (
    Model,
    count,
    fields,
    number,
    parse,
    read,
    require,
    tokens,
    vector,
    LIMIT,
)

ROOT = Path(__file__).resolve().parents[1]
ERRORS = (ValueError, OSError, OverflowError, RecursionError)


def now():
    return time.perf_counter_ns()


def elapsed(start):
    return round((now() - start) / 1e6, 3)


def save(path, body):
    require(isinstance(path, str) and path, "expected output path")
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # A failed write never leaves a partial destination or replaces an existing file.
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        try:
            tmp.write(body)
            tmp.close()
            os.link(tmp.name, dest)
        finally:
            os.unlink(tmp.name)
    return dict(path=path, bytes=len(body))


def edit(data, edits):
    require(isinstance(edits, dict) and edits, "expected nonempty edit map")
    result = data.copy()
    for key, value in edits.items():
        parts = key.split(".")
        target = result
        for i, part in enumerate(parts):
            if (
                isinstance(target, list)
                and part.isascii()
                and part.isdecimal()
                and int(part) < len(target)
            ):
                part = int(part)
            elif not isinstance(target, dict) or part not in target:
                raise ValueError("unknown path: " + key)
            if i == len(parts) - 1:
                target[part] = value
            else:
                require(isinstance(target[part], (dict, list)), "unknown path: " + key)
                target[part] = target[part].copy()
                target = target[part]
    return result


def differences(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys()):
            child = path + "." + key if path else key
            if key not in a or key not in b:
                yield child
            else:
                yield from differences(a[key], b[key], child)
    elif a != b:
        yield path


class Session:
    def __init__(self, worker):
        self.worker = worker
        self.time = 0

    def request(self, command):
        self.worker.stdin.write((command + "\n").encode("ascii"))
        self.worker.stdin.flush()
        reply = self.worker.stdout.readline().decode("ascii").strip()
        if reply.startswith("error "):
            raise ValueError(reply[6:])
        if reply.startswith("data "):
            n = int(reply[5:])
            data = self.worker.stdout.read(n)
            if len(data) != n:
                raise OSError("short worker reply")
            return data
        if not reply.startswith("ok "):
            raise OSError("worker terminated")
        return reply.split()[1:]

    def update(self, data, t=0):
        start = now()
        model = Model(data, t, getattr(self, "model", None), self.request)
        mode, ms, tri, unique, *bounds = self.request(model.command())
        self.model, self.time = model, t
        self.stats = dict(
            parts=len(model.objects),
            materials=len(model.materials),
            plate_bores=model.holes,
            triangles=int(tri),
            shapes=int(unique),
            bounds_mm=[round(float(x), 5) for x in bounds],
        )
        return dict(
            **self.stats, bvh=mode, native_ms=float(ms), update_ms=elapsed(start)
        )

    def inspection(self):
        values = [round(float(v), 5) for v in self.request("bounds")]
        nodes = self.model.objects
        require(len(values) == 6 * len(nodes), "incomplete bounds")
        boxes = {node.name: values[i * 6 : i * 6 + 6] for i, node in enumerate(nodes)}
        # Broad phase only. An isolated box proves a gap, but overlapping
        # projections are not evidence of contact between actual surfaces.
        tolerance = 0.05
        isolated = []
        if len(nodes) > 1:
            for key, a in boxes.items():
                if not any(
                    other != key
                    and a[0] <= b[3] + tolerance
                    and b[0] <= a[3] + tolerance
                    and a[1] <= b[4] + tolerance
                    and b[1] <= a[4] + tolerance
                    and a[2] <= b[5] + tolerance
                    and b[2] <= a[5] + tolerance
                    for other, b in boxes.items()
                ):
                    isolated.append(key)
        return dict(
            **self.stats,
            time=self.time,
            parts_by_name={node.name: node.material for node in nodes},
            part_bounds_mm=boxes,
            isolated_aabbs=isolated,
            gap_tolerance_mm=tolerance,
        )

    def action(self, cmd):
        fields(cmd, "", "set time inspect export render preview save")
        require(
            cmd and (len(cmd) == 1 or set(cmd) == {"set", "time"}),
            "one action per request",
        )
        if "set" in cmd or "time" in cmd:
            data = self.model.data
            if "set" in cmd:
                data = edit(data, cmd["set"])
            return self.update(data, cmd.get("time", self.time))
        if "inspect" in cmd:
            require(cmd["inspect"] is True, "inspect must be true")
            return self.inspection()
        if "save" in cmd:
            pretty = (
                json.dumps(self.model.data, indent=2, allow_nan=False) + "\n"
            ).encode()
            return save(
                cmd["save"], pretty if len(pretty) <= LIMIT else self.model.serialized
            )
        if "export" in cmd:
            path = cmd["export"]
            require(
                isinstance(path, str) and path.endswith((".glb", ".obj")),
                "choose .glb or .obj",
            )
            writer = export.glb if path.endswith(".glb") else export.obj
            start = now()
            result = save(path, writer(self.model, lambda i: self.request(f"mesh {i}")))
            return dict(**result, export_ms=elapsed(start))
        draft = "preview" in cmd
        opts = cmd["preview" if draft else "render"]
        fields(
            opts,
            "out",
            "width height spp workers depth webgpu allow_software progressive vapor photo",
        )
        gpu = opts.get("webgpu", False)
        allow = opts.get("allow_software", False)
        require(
            type(gpu) is bool and type(allow) is bool and (gpu or not allow),
            "allow_software requires webgpu",
        )
        w = count(opts.get("width", 512 if draft else 2048), 1, 4096)
        h = count(opts.get("height", w), 1, 4096)
        spp = count(opts.get("spp", 1 if draft else 16))
        workers = count(opts.get("workers", 0), 0, 128)
        depth = count(opts.get("depth", 1 if draft or gpu else 2), 0, 2)
        extra = []
        rgba = False
        if "photo" in opts:
            require(
                not gpu and "depth" not in opts,
                "Photoreal is CPU only; use bounces instead of depth",
            )
            extra = list(photo.settings(opts["photo"], self.model.materials))
            rgba = bool(opts["photo"].get("shadow_catcher", False))
        path = opts["out"]
        require(
            isinstance(path, str) and path.endswith((".png", ".ppm", ".exr")),
            "choose .png, .ppm or .exr",
        )
        if rgba:
            require(path.endswith(".png"), "shadow_catcher requires .png output")
        if "progressive" in opts:
            folder = opts["progressive"]
            require(
                gpu
                and spp > 1
                and isinstance(folder, str)
                and folder
                and Path(folder).resolve() != Path(path).resolve()
                and not os.path.lexists(path),
                "progressive needs --webgpu, spp > 1 and fresh output paths",
            )
            # Checkpoints are durable outputs. A failed final link must not
            # leave a lower-spp image masquerading as the requested result.
            final = Path(path).resolve()
            if final.parent == Path(folder).resolve():
                require(
                    final.name.lower()
                    not in {f"{step:03}.ppm" for step in (1, 4, 16, 64) if step < spp},
                    "final path conflicts with a progressive checkpoint",
                )
        linear = path.endswith(".exr")
        require(not (gpu and linear), "EXR needs CPU linear pixels")
        vapor = [0, 0, 0, 1, 0, 0]
        if "vapor" in opts:
            plume = opts["vapor"]
            fields(plume, "base height density", "seconds")
            vapor = [
                *vector(plume["base"]),
                number(plume["height"], 1, 5000),
                number(plume["density"], 0, 10),
                number(plume.get("seconds", self.time), 0, 3600),
            ]
        camera = [*self.model.camera, *vapor]
        start = now()
        meta = {"backend": "cpu"}
        if gpu:
            require(
                w <= 2048 and h == w and depth == 1 and not workers,
                "WebGPU needs square width <= 2048, depth 1 and no worker override",
            )
            args = ["node", ROOT / "examples/compute/studio.mjs", str(w), str(spp)]
            if allow:
                args.append("--allow-software")
            if "progressive" in opts:
                Path(folder).parent.mkdir(parents=True, exist_ok=True)
                args.extend(["--progressive", folder])
            packet = self.request(tokens(["gpu", *camera]))
            result = subprocess.run(args, input=packet, capture_output=True)
            if result.returncode:
                raise ValueError(result.stderr.decode(errors="replace")[-2000:])
            header, _, rgb = result.stdout.partition(b"\n")
            meta = json.loads(header)
        else:
            if extra:
                meta = {
                    "backend": "photoreal",
                    "bounces": opts["photo"].get("bounces", 7),
                }
            cmd_name = (
                "photo-rgba"
                if rgba
                else ("photo-" if extra else "") + ("linear" if linear else "pixels")
            )
            rgb = self.request(
                tokens(
                    [
                        cmd_name,
                        w,
                        h,
                        spp,
                        workers,
                        depth,
                        *camera,
                        *extra,
                    ]
                )
            )
        render_ms = elapsed(start)
        stride = 12 if linear else (4 if rgba else 3)
        require(len(rgb) == w * h * stride, "incomplete pixels")
        body = (
            export.exr(w, rgb, h)
            if linear
            else (
                export.png_rgba(w, h, rgb)
                if rgba
                else (
                    export.png(w, rgb, h)
                    if path.endswith(".png")
                    else f"P6\n{w} {h}\n255\n".encode() + rgb
                )
            )
        )
        return dict(
            **save(path, body),
            width=w,
            **({"height": h} if h != w else {}),
            spp=spp,
            **({} if extra else {"depth": depth}),
            **meta,
            render_ms=None if meta.get("fallback") else render_ms,
            total_ms=None if meta.get("fallback") else elapsed(start),
        )


def benchmark(session, args):
    """Warm CPU frames, including encoding and a new file per run."""
    count(args.runs, 2, 100)
    timings, hashes = [], set()
    with tempfile.TemporaryDirectory() as folder:
        for i in range(args.runs + 1):
            path = Path(folder) / f"frame-{i}.png"
            options = {
                k: v
                for k, v in vars(args).items()
                if k in ("width", "spp", "workers", "depth") and v is not None
            }
            shot = session.action({"preview": dict(out=str(path), **options)})
            hashes.add(sha256(path.read_bytes()).hexdigest())
            path.unlink()
            if i:
                timings.append(shot["total_ms"])
    require(len(hashes) == 1, "non-deterministic output")
    return dict(
        backend="cpu",
        width=shot["width"],
        spp=shot["spp"],
        depth=shot["depth"],
        workers=options.get("workers") or "auto",
        ms=timings,
        median_ms=round(median(timings), 3),
        sha256=hashes.pop(),
    )


def output(**result):
    print(json.dumps(result, separators=(",", ":"), allow_nan=False), flush=True)


class CommandParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main():
    parser = CommandParser(description=__doc__, allow_abbrev=False)
    jobs = parser.add_subparsers(dest="job", required=True)
    for name in (
        "validate",
        "import",
        "benchmark",
        "inspect",
        "diff",
        "live",
        "set",
        "export",
        "preview",
        "render",
    ):
        p = jobs.add_parser(name, allow_abbrev=False)
        p.add_argument("scene")
        if name == "diff":
            p.add_argument("other")
        if name == "set":
            p.add_argument("path")
            p.add_argument(
                "value", help="JSON value; quote material names as JSON strings"
            )
        if name in ("preview", "render", "export", "set", "import"):
            p.add_argument("--out", required=True)
        if name in ("preview", "render", "export", "inspect", "live", "benchmark"):
            p.add_argument("--time", type=float, default=0)
        if name in ("preview", "render"):
            p.add_argument(
                "--photo",
                metavar="SETTINGS.json",
                help="CPU path tracing; local asset paths relative to working directory",
            )
            p.add_argument("--webgpu", action="store_true")
            p.add_argument(
                "--vapor",
                help="world-space vapor: JSON base, height, density, optional seconds",
            )
            p.add_argument(
                "--progressive",
                metavar="NEW_DIRECTORY",
                help="save intermediate WebGPU PPMs",
            )
            p.add_argument("--allow-software", action="store_true")
        if name == "benchmark":
            p.add_argument("--runs", type=int, default=5)
        if name in ("preview", "render", "benchmark"):
            for key in ("width", "height", "spp", "workers", "depth"):
                p.add_argument("--" + key, type=int)
    args = parser.parse_args()
    binary = ROOT / "build/studio"
    require(binary.is_file(), "run make build/studio first")
    if args.job == "import":
        data, args.time = export.recipe(args.scene)
    else:
        data = read(args.scene)
    with subprocess.Popen(
        [binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as worker:
        session = Session(worker)
        status = session.update(data, getattr(args, "time", 0))
        job = args.job
        if job == "live":
            output(ok=True, **status)
            while True:
                line = sys.stdin.buffer.readline(LIMIT + 1)
                if not line:
                    break
                try:
                    if len(line) > LIMIT:
                        while line and not line.endswith(b"\n"):
                            line = sys.stdin.buffer.readline(LIMIT + 1)
                        raise ValueError("input exceeds 1 MiB")
                    output(ok=True, **session.action(parse(line)))
                except ERRORS as e:
                    output(ok=False, error=str(e))
            return
        if job == "import":
            status.update(session.action({"save": args.out}), time=args.time)
        elif job == "set":
            data = edit(data, {args.path: parse(args.value)})
            status = session.update(data)
            status.update(session.action({"save": args.out}))
        elif job == "diff":
            other = read(args.other)
            session.update(other)
            status = {"changed": list(differences(data, other))}
        elif job == "inspect":
            status.update(session.action({"inspect": True}))
        elif job == "benchmark":
            status.update(benchmark(session, args))
        elif job == "export":
            status.update(session.action({"export": args.out}))
        elif job in ("preview", "render"):
            opts = {
                k: v
                for k, v in vars(args).items()
                if k
                in (
                    "out",
                    "width",
                    "height",
                    "spp",
                    "workers",
                    "depth",
                    "webgpu",
                    "allow_software",
                    "progressive",
                    "vapor",
                    "photo",
                )
                and v is not None
            }
            if "photo" in opts:
                opts["photo"] = read(opts["photo"])
            if "vapor" in opts:
                opts["vapor"] = parse(opts["vapor"])
            status.update(session.action({job: opts}))
        output(ok=True, **status)


if __name__ == "__main__":
    try:
        main()
    except ERRORS as error:
        output(ok=False, error=str(error))
        sys.exit(1)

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

from animation import CameraPath, frame_count, slice_times
import device
import export
import photo
from imported import SUFFIXES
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


def require_path(path):
    require(isinstance(path, str) and path, "expected output path")
    return path


def save(path, body):
    dest = Path(require_path(path))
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


def vapor_settings(plume, t):
    fields(plume, "base height density", "seconds")
    return [
        *vector(plume["base"]),
        number(plume["height"], 1, 5000),
        number(plume["density"], 0, 10),
        number(plume.get("seconds", t), 0, 3600),
    ]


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


def document(path):
    """A scene document, or one that imports the given model file."""
    path = Path(path)
    if path.suffix.lower() in SUFFIXES:
        require(path.is_file(), f"missing file: {path}")
        return {"version": 1, "import": path.name}
    return read(path)


class Session:
    def __init__(self, worker, folder=None):
        """`folder` is where "import" looks; None keeps documents off the disk."""
        self.worker = worker
        self.folder = folder
        self.time = 0

    def request(self, command, payload=None):
        self.worker.stdin.write((command + "\n").encode("ascii"))
        if payload is not None:
            self.worker.stdin.write(payload)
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
            raise OSError(self.ending())
        return reply.split()[1:]

    def ending(self):
        """Why the worker stopped answering."""
        try:
            code = self.worker.wait(timeout=5)
        except (AttributeError, subprocess.TimeoutExpired):
            return "worker terminated"
        if code in (-9, 137):
            return "worker terminated: the system stopped it, most likely out of memory"
        return f"worker terminated with status {code}"

    def update(self, data, t=0, *, skip_unchanged=False):
        start = now()
        previous = getattr(self, "model", None)
        same_scene = skip_unchanged and previous is not None and previous.data is data
        if same_scene and t == self.time:
            return dict(**self.stats, bvh="reuse", native_ms=0, update_ms=elapsed(start))
        model = Model(data, t, previous, self.request, self.folder)
        # Simulation can change geometry without moving the parent transform.
        # Compare solids, since some non-rendered parents may move independently.
        if same_scene and all(
            model.world[node.name] == previous.world[node.name]
            and node.shape == previous.nodes[node.name].shape for node in model.objects
        ):
            self.model, self.time = model, t
            return dict(**self.stats, bvh="reuse", native_ms=0, update_ms=elapsed(start))
        return self.adopt(model, t, start)

    def adopt(self, model, t, start):
        """Send a model to the worker. The old one stays if that fails."""
        mode, ms, tri, unique, *rest = self.request(model.command())
        bounds, extra = rest[:6], rest[6:]
        self.model, self.time = model, t
        notes = list(model.notes)
        if extra and int(extra[0]):
            notes.append(f"{extra[0]} shapes or images could not be read and were left out")
        self.stats = dict(
            parts=len(model.names()),
            materials=len(model.materials),
            plate_bores=model.holes,
            triangles=int(tri),
            shapes=int(unique),
            bounds_mm=[round(float(x), 5) for x in bounds],
            **({"notes": notes} if notes else {}),
        )
        return dict(
            **self.stats, bvh=mode, native_ms=float(ms), update_ms=elapsed(start)
        )

    def inspection(self):
        values = [round(float(v), 5) for v in self.request("bounds")]
        nodes = self.model.names()
        require(len(values) == 6 * len(nodes), "incomplete bounds")
        boxes = {key: values[i * 6 : i * 6 + 6] for i, key in enumerate(nodes)}
        # Broad phase only. An isolated box proves a gap, but overlapping
        # projections are not evidence of contact between actual surfaces.
        tolerance = 0.05
        isolated = []
        # Every pair is compared, which only pays while there are few parts.
        if 1 < len(nodes) <= 4096:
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
            parts_by_name=nodes,
            part_bounds_mm=boxes,
            isolated_aabbs=isolated,
            gap_tolerance_mm=tolerance,
        )

    def photo(self, options):
        return list(photo.settings(options, self.model.materials, self.model.imported))

    def action(self, cmd):
        fields(cmd, "", "set time inspect export render preview save animate")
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
            data = self.model.data
            if "import" in data and not os.path.isabs(data["import"]):
                # The document may land in another folder than its model.
                source = Path(self.folder) / data["import"]
                target = Path(require_path(cmd["save"])).parent
                data = {**data, "import": Path(os.path.relpath(source, target)).as_posix()}
            pretty = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
            return save(cmd["save"], pretty)
        if "export" in cmd:
            path = cmd["export"]
            require(
                isinstance(path, str) and path.endswith((".glb", ".obj")),
                "choose .glb or .obj",
            )
            require(
                self.model.imported is None,
                "this scene draws an imported model: export writes only parts made in Studio, "
                "so keep using the original file",
            )
            writer = export.glb if path.endswith(".glb") else export.obj
            start = now()
            result = save(path, writer(self.model, lambda i: self.request(f"mesh {i}")))
            return dict(**result, export_ms=elapsed(start))
        if "animate" in cmd:
            return self.animate(cmd["animate"])
        draft = "preview" in cmd
        return self.frame(cmd["preview" if draft else "render"], draft=draft)

    def frame(self, opts, *, draft=False, view=None):
        """Use the same render policy for files and in-memory editor views."""
        fields(
            opts,
            "out" if view is None else "",
            "width spp workers depth webgpu allow_software progressive vapor photo device",
        )
        legacy_gpu = opts.get("webgpu", False)
        mode = opts.get("device", "cpu")
        require(mode in ("auto", "cpu", "gpu"), "device must be auto, cpu or gpu")
        require(not (legacy_gpu and "device" in opts), "use --device or --webgpu, not both")
        fast_gpu = legacy_gpu or (mode != "cpu" and "photo" not in opts)
        allow = opts.get("allow_software", False)
        require(
            type(legacy_gpu) is bool and type(allow) is bool
            and (legacy_gpu or mode == "gpu" or not allow),
            "allow_software requires --webgpu or --device gpu",
        )
        if self.model.imported and not legacy_gpu and "photo" not in opts and "depth" not in opts:
            # Imported materials are made for a path tracer, so use it.
            opts = {"spp": 8 if draft else 64, **opts, "photo": photo.daylight(self.model.imported)}
        w = count(opts.get("width", 512 if draft else 2048), 1, 16384)
        spp = count(opts.get("spp", 1 if draft else 16))
        workers = count(opts.get("workers", 0), 0, 128)
        depth = count(opts.get("depth", 1 if draft or legacy_gpu else 2), 0, 2)
        extra = []
        if "photo" in opts:
            require(
                not legacy_gpu and "depth" not in opts,
                "Photoreal uses --device instead of --webgpu and bounces instead of depth",
            )
            extra = self.photo(opts["photo"])
        path = opts["out"] if view is None else "editor.png"
        require(
            isinstance(path, str) and path.endswith((".png", ".ppm", ".exr")),
            "choose .png, .ppm or .exr",
        )
        if "progressive" in opts:
            folder = opts["progressive"]
            require(
                fast_gpu and mode != "auto"
                and spp > 1
                and isinstance(folder, str)
                and folder
                and Path(folder).resolve() != Path(path).resolve()
                and not os.path.lexists(path),
                "progressive needs explicit Fast WebGPU, spp > 1 and fresh output paths",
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
        require(not (legacy_gpu and linear), "EXR needs CPU linear pixels for Fast")
        vapor = [0, 0, 0, 1, 0, 0]
        if "vapor" in opts:
            vapor = vapor_settings(opts["vapor"], self.time)
        camera = [*(self.model.camera if view is None else view), *vapor]
        start = now()

        def gpu_render():
            if extra:
                args = ["node", device.PHOTO_RUNNER, str(w), str(spp)]
                packet = self.request(tokens(["photo-gpu", *camera, *extra]))
                require(len(packet) >= 192, "incomplete Photoreal packet")
            else:
                args = ["node", ROOT / "examples/compute/studio.mjs", str(w), str(spp)]
                packet = self.request(tokens(["gpu", *camera]))
            if allow:
                args.append("--allow-software")
            if "progressive" in opts:
                Path(folder).parent.mkdir(parents=True, exist_ok=True)
                args.extend(["--progressive", folder])
            result = subprocess.run(args, input=packet, capture_output=True,
                                    timeout=device.RENDER_SECONDS)
            if result.returncode:
                raise ValueError(device.process_error(result))
            header, _, body = result.stdout.partition(b"\n")
            meta = json.loads(header)
            require(isinstance(meta, dict) and type(meta.get("fallback")) is bool,
                    "invalid WebGPU response")
            require(not meta["fallback"] or allow, "WebGPU selected a software adapter")
            if meta["fallback"]:
                meta["compute_readback_ms"] = None
            if extra:
                require(len(body) == w * w * 16, "incomplete Photoreal sums")
                develop = ["photo-develop", w, spp, int(linear), *camera, *extra]
                body = self.request(tokens(develop), body)
                meta.update(integrator="photoreal", bounces=opts["photo"].get("bounces", 7),
                            denoise=bool(opts["photo"].get("denoise")) and not linear)
            require(len(body) == w * w * (12 if linear else 3), "incomplete WebGPU pixels")
            return body, meta

        def cpu_render():
            meta = {"backend": "cpu"}
            if extra:
                meta = {"backend": "photoreal", "bounces": opts["photo"].get("bounces", 7)}
            body = self.request(tokens([
                ("photo-" if extra else "") + ("linear" if linear else "pixels"),
                w, spp, workers, depth, *camera, *extra,
            ]))
            return body, meta

        unsupported = ""
        if extra:
            unsupported = device.unsupported_photo(
                opts["photo"], photo.EXTENSIONS, self.model.imported
            )
            if workers and not unsupported:
                unsupported = "WebGPU does not support a CPU worker override"
        elif fast_gpu:
            if linear:
                unsupported = "Fast WebGPU cannot produce linear EXR pixels"
            elif workers or (depth != 1 and (mode == "auto" or "depth" in opts)):
                unsupported = "Fast WebGPU needs depth 1 and no worker override"
        if legacy_gpu:
            require(w <= 2048 and not unsupported,
                    "WebGPU needs width <= 2048, depth 1 and no worker override")
            choice = device.Choice("gpu")
            mode = "gpu"
        else:
            choice = device.select(mode, w, spp, unsupported=unsupported, allow_software=allow)
        if not extra and choice.device == "gpu":
            depth = 1  # Fast WebGPU has one reflected split.

        def fallback_cpu():
            nonlocal depth
            if not extra and "depth" not in opts:
                depth = 2 if not draft else 1
            return cpu_render()

        rgb, meta = device.render(mode, choice, fallback_cpu, gpu_render)
        render_ms = elapsed(start)
        require(len(rgb) == w * w * (12 if linear else 3), "incomplete pixels")
        body = (
            export.exr(w, rgb)
            if linear
            else (
                export.png(w, rgb)
                if path.endswith(".png")
                else f"P6\n{w} {w}\n255\n".encode() + rgb
            )
        )
        return dict(
            **(save(path, body) if view is None else {"png": body}),
            requested_device=mode,
            width=w,
            spp=spp,
            **({} if extra else {"depth": depth}),
            **meta,
            render_ms=None if meta.get("fallback") else render_ms,
            total_ms=None if meta.get("fallback") else elapsed(start),
        )

    def animate(self, opts):
        begin = now()
        fields(opts, "out photo start end fps width spp", "shutter slices workers camera vapor")
        start, end = (number(opts[k], 0, 3600) for k in ("start", "end"))
        require(start < end, "start must be before end")
        fps = number(opts["fps"], 0.001, 1000)
        shutter = number(opts.get("shutter", 0.5), 0, 1)
        slices = count(opts.get("slices", 8))
        w = count(opts["width"], 1, 16384)
        spp = count(opts["spp"])
        workers = count(opts.get("workers", 0), 0, 128)
        require(spp % slices == 0, "spp must be divisible by slices")
        extra = self.photo(opts["photo"])
        camera = CameraPath(opts["camera"]) if "camera" in opts else None
        vapor = [0, 0, 0, 1, 0, 0]
        if "vapor" in opts:
            vapor = vapor_settings(opts["vapor"], start)
        timed_vapor = "vapor" in opts and "seconds" not in opts["vapor"]
        path = opts["out"]
        require(isinstance(path, str) and path, "expected output directory")
        folder = Path(path)
        require(not folder.is_symlink(), "animation output must be a directory, not a symlink")
        folder.mkdir(parents=True, exist_ok=True)
        require(not any(folder.iterdir()), "animation output directory must be empty")

        data, prior_time = self.model.data, self.time
        pending = False
        frames = frame_count(start, end, fps)
        total_update = total_render = 0
        try:
            for frame in range(frames):
                center = start + frame / fps
                started = now()
                update_ms = render_ms = 0
                for i, t in enumerate(slice_times(center, shutter / fps, slices)):
                    update_ms += self.update(data, t, skip_unchanged=True)["update_ms"]
                    lens = self.model.camera.copy()
                    if camera:
                        pose = camera.sample(t)
                        lens[:6], lens[9] = pose[:6], pose[6]
                    if timed_vapor:
                        vapor[-1] = t
                    started_render = now()
                    pending = True
                    rgb = self.request(
                        tokens(["photo-slice", i, slices, w, spp, workers, 2,
                                *lens, *vapor, *extra])
                    )
                    render_ms += elapsed(started_render)
                    if i + 1 < slices:
                        require(rgb == ["slice"], "expected shutter slice acknowledgement")
                    else:
                        require(isinstance(rgb, bytes) and len(rgb) == w * w * 3,
                                "incomplete shutter pixels")
                        pending = False
                result = save(str(folder / f"frame-{frame:04d}.png"), export.png(w, rgb))
                output(ok=True, event="frame", frame=frame, time=center, **result,
                       update_ms=round(update_ms, 3), render_ms=round(render_ms, 3),
                       total_ms=elapsed(started))
                total_update += update_ms
                total_render += render_ms
        finally:
            try:
                if pending:
                    self.request("photo-cancel")
            finally:
                restored = self.update(data, prior_time, skip_unchanged=True)
        return dict(
            event="animation",
            backend="photoreal",
            out=path,
            frames=frames,
            width=w,
            spp=spp,
            start=start,
            end=end,
            fps=fps,
            shutter=shutter,
            slices=slices,
            update_ms=round(total_update, 3),
            render_ms=round(total_render, 3),
            restore_ms=restored["update_ms"],
            total_ms=elapsed(begin),
        )


def benchmark(session, args):
    """Warm scene, fresh output. Never pool different adapters or time emulation."""
    count(args.runs, 2, 100)
    options = {
        k: v for k, v in vars(args).items()
        if k in ("width", "spp", "workers", "depth", "device") and v is not None
    }
    if args.photo:
        options["photo"] = read(args.photo)
    timings, hashes = [], set()
    with tempfile.TemporaryDirectory() as folder:
        for i in range(args.runs + 1):
            path = Path(folder) / f"frame-{i}.png"
            shot = session.action({"preview": dict(out=str(path), **options)})
            identity = tuple(shot.get(k) for k in ("device", "backend", "adapter", "device_fallback"))
            if not i:
                first = identity
            require(first == identity, "device changed during benchmark; retry with a fixed device")
            require(shot["total_ms"] is not None, "cannot benchmark a software adapter")
            hashes.add(sha256(path.read_bytes()).hexdigest())
            path.unlink()
            if i:
                timings.append(shot["total_ms"])
    require(len(hashes) == 1, "non-deterministic output")
    return dict(
        **{k: shot[k] for k in ("requested_device", "device", "backend", "adapter",
                                "device_fallback", "width", "spp", "depth", "bounces") if k in shot},
        workers=(options.get("workers") or "auto") if shot["device"] == "cpu" else None,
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
    import author

    jobs.add_parser("devices", help="check the optional WebGPU adapter without rendering")
    author.commands(jobs)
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
        "animate",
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
        if name == "export":
            p.add_argument("--bake-cloth", type=float, metavar="SECONDS")
            p.add_argument("--keys", type=int, help="cloth poses including t=0 (2..33)")
        if name == "animate":
            p.add_argument("--out", required=True)
            p.add_argument("--photo", required=True, metavar="SETTINGS.json")
            for key in ("start", "end", "fps"):
                p.add_argument("--" + key, type=float, required=True)
            for key in ("width", "spp"):
                p.add_argument("--" + key, type=int, required=True)
            p.add_argument("--shutter", type=float)
            p.add_argument("--slices", type=int)
            p.add_argument("--workers", type=int)
            p.add_argument("--camera", metavar="PATH.json")
            p.add_argument("--vapor", help="world-space vapor JSON (seconds default to slice time)")
        if name in ("preview", "render"):
            p.add_argument(
                "--photo",
                metavar="SETTINGS.json",
                help="Photoreal path tracing; asset paths relative to working directory",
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
        if name in ("preview", "render", "benchmark"):
            p.add_argument("--device", choices=("auto", "cpu", "gpu"),
                           help="render device (default cpu)")
        if name == "benchmark":
            p.add_argument("--photo", metavar="SETTINGS.json")
            p.add_argument("--runs", type=int, default=5)
        if name in ("preview", "render", "benchmark"):
            for key in ("width", "spp", "workers", "depth"):
                p.add_argument("--" + key, type=int)
    args = parser.parse_args()
    binary = ROOT / "build/studio"
    if args.job == "devices":
        adapter = device.probe_adapter()
        output(
            ok=True, default="cpu", worker_built=binary.is_file(),
            gpu_available=not (adapter.reason or adapter.software),
            backend=adapter.backend, adapter=adapter.name, software=adapter.software,
            reason=adapter.reason or ("software adapter only" if adapter.software else ""),
        )
        return
    require(binary.is_file(), "run make build/studio first")
    if args.job in author.COMMANDS:
        return author.run(args, binary, Session)
    folder = Path(args.scene).parent
    if args.job == "import" and (
        args.scene.lower().endswith((".gltf", ".obj")) or not export.editable(args.scene)
    ):
        data, args.time = document(args.scene), 0
    elif args.job == "import":
        data, args.time = export.recipe(args.scene)
    else:
        data = document(args.scene)
    with subprocess.Popen(
        [binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as worker:
        session = Session(worker, folder)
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
                        raise ValueError(f"input exceeds {LIMIT >> 30} GiB")
                    output(ok=True, **session.action(parse(line)))
                except ERRORS as e:
                    output(ok=False, error=str(e))
            return
        if job == "import":
            status.update(session.action({"save": args.out}), time=args.time)
        elif job == "set":
            data = edit(session.model.data, {args.path: parse(args.value)})
            status = session.update(data)
            status.update(session.action({"save": args.out}))
        elif job == "diff":
            other = document(args.other)
            session.folder = Path(args.other).parent
            session.update(other)
            status = {"changed": list(differences(data, other))}
        elif job == "inspect":
            status.update(session.action({"inspect": True}))
        elif job == "benchmark":
            status.update(benchmark(session, args))
        elif job == "export":
            if args.bake_cloth is None:
                require(args.keys is None, "--keys needs --bake-cloth")
                status.update(session.action({"export": args.out}))
            else:
                from cloth_export import bake

                require(args.out.endswith(".glb"), "cloth animation needs .glb")
                keys = 17 if args.keys is None else args.keys
                start = now()
                status.update(save(args.out, bake(session, args.bake_cloth, keys)))
                status.update(cloth_keys=keys, export_ms=elapsed(start))
        elif job == "animate":
            opts = {
                k: v for k, v in vars(args).items()
                if k not in ("scene", "job") and v is not None
            }
            opts["photo"] = read(opts["photo"])
            if "camera" in opts:
                opts["camera"] = read(opts["camera"])
            if "vapor" in opts:
                opts["vapor"] = parse(opts["vapor"])
            status = dict(setup_ms=status["update_ms"], **session.action({job: opts}))
        elif job in ("preview", "render"):
            opts = {
                k: v
                for k, v in vars(args).items()
                if k
                in (
                    "out",
                    "width",
                    "spp",
                    "workers",
                    "depth",
                    "webgpu",
                    "device",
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

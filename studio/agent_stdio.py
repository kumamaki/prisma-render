"""Local MCP tools. No network listener, command execution or caller-supplied paths."""

from base64 import b64encode, b64decode
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from author import studies, study
from model import count, fields, LIMIT, number, parse, require
from vision import Reference, review

VERSION = "2025-06-18"


def definitions():
    subject = dict(type="string", enum=list(studies()))

    def tool(name, description, properties, required=()):
        return dict(
            name=name,
            description=description,
            inputSchema=dict(
                type="object",
                properties=properties,
                required=list(required),
                additionalProperties=False,
            ),
        )

    options = dict(
        device=dict(type="string", enum=["cpu", "auto", "gpu"], default="cpu",
                    description="CPU by default; gpu requires hardware, auto may fall back."),
        scene=dict(type="object", description="Studio JSON in mm. Supply either scene or subject."),
        subject=subject,
        set=dict(type="object", description="Optional patch keyed by existing dotted paths."),
        time=dict(type="number", minimum=0, maximum=3600),
        width=dict(type="integer", minimum=32, maximum=512),
    )
    return [
        tool(
            "prisma_study",
            "Get an editable Studio JSON scene in millimetres.",
            dict(subject=subject),
            ["subject"],
        ),
        tool(
            "prisma_fit",
            "Fit an upright silhouette from a base64 PNG. Returns editable geometry, not a 3D scan.",
            dict(
                png=dict(type="string"),
                side_png=dict(type="string", description="Optional right view for hull."),
                mode=dict(type="string", enum=["lathe", "loft", "hull", "inflate"]),
                height=dict(type="number", minimum=1, maximum=2000),
                threshold=dict(type="integer", minimum=1, maximum=255),
            ),
            ["png"],
        ),
        tool(
            "prisma_preview",
            "Check a scene or study, optionally edit, and return visibility and a Fast PNG. Time in seconds.",
            options,
        ),
        tool(
            "prisma_render",
            "Render a scene or study with fitted Photoreal tabletop lights. Time in seconds.",
            dict(**options, spp=dict(type="integer", minimum=1, maximum=64)),
        ),
    ]


def text(value):
    return dict(type="text", text=json.dumps(value, separators=(",", ":"), allow_nan=False))


def call(session, params):
    name = params.get("name")
    args = params.get("arguments", {})
    if name == "prisma_study":
        fields(args, "subject")
        require(isinstance(args["subject"], str), "invalid subject")
        return [text(study(args["subject"]))]
    if name == "prisma_fit":
        fields(args, "png", "mode side_png height threshold")
        threshold = count(args.get("threshold", 32), 1, 255)

        def reference(key):
            encoded = args[key]
            require(isinstance(encoded, str), "expected a base64 PNG")
            raw = b64decode(encoded, validate=True)
            require(raw.startswith(b"\x89PNG\r\n\x1a\n"), "expected PNG bytes")
            return Reference(raw, threshold)

        front = reference("png")
        side = reference("side_png") if "side_png" in args else None
        scene = front.model(args.get("height", 150), args.get("mode", "lathe"), side=side)
        session.update(scene)
        return [text(scene), text(review(session, front, side=side))]

    photo = name == "prisma_render"
    require(name in ("prisma_preview", "prisma_render"), "unknown tool")
    fields(args, "", "scene subject set width time device" + (" spp" if photo else ""))
    width = count(args.get("width", 256), 32, 512)
    spp = count(args.get("spp", 12 if photo else 2), 1, 64)
    t = number(args.get("time", 0), 0, 3600)
    require(("scene" in args) != ("subject" in args), "supply either scene or subject")
    scene = study(args["subject"]) if "subject" in args else args["scene"]
    require(isinstance(scene, dict) and isinstance(scene.get("parts"), dict), "expected scene")
    if "set" in args:
        from cli import edit

        scene = edit(scene, args["set"])
    require(
        isinstance(scene.get("parts"), dict)
        and all(
            isinstance(p, dict) and p.get("shape") != "boolean" for p in scene["parts"].values()
        ),
        "MCP uses native shapes only",
    )
    status = session.update(scene, t)
    with TemporaryDirectory() as d:
        path = Path(d) / "preview.png"
        mode = args.get("device", "cpu")
        options = dict(width=width, spp=spp, device=mode, out=str(path))
        if mode == "cpu":
            options["workers"] = 3
        if photo:
            from create import lighting, ROOT

            box = status["bounds_mm"]
            span = max(b - a for a, b in zip(box, box[3:]))
            if "subject" in args:
                from examples.create.studies import studio_lights

                config = studio_lights(args["subject"], scene, span)
            else:
                config = lighting(scene["camera"], span)
            # The HDR and config are bundled assets, not client paths.
            config["hdri"] = str(ROOT / config["hdri"])
            options.update(photo=config)
        result = session.action({"render" if photo else "preview": options})
        image = b64encode(path.read_bytes()).decode("ascii")
    info = review(session)
    info["render"] = {k: result[k] for k in (
        "width", "spp", "backend", "requested_device", "device", "adapter", "device_fallback", "render_ms"
    ) if k in result}
    return [text(info), dict(type="image", mimeType="image/png", data=image)]


def serve(binary, session_type):
    def reply(ident, **value):
        print(json.dumps(dict(jsonrpc="2.0", id=ident, **value), allow_nan=False), flush=True)

    tools = {d["name"]: d for d in definitions()}
    with subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        session = session_type(worker)
        source = sys.stdin.buffer
        state = "new"
        while True:
            line = source.readline(LIMIT + 1)
            if not line:
                break
            if len(line) > LIMIT:
                while line and not line.endswith(b"\n"):
                    line = source.readline(LIMIT + 1)
                reply(None, error=dict(code=-32700, message=f"request exceeds {LIMIT >> 30} GiB"))
                continue
            try:
                request = parse(line)
            except (ValueError, RecursionError):
                reply(None, error=dict(code=-32700, message="invalid JSON"))
                continue
            if (
                not isinstance(request, dict)
                or request.get("jsonrpc") != "2.0"
                or not isinstance(request.get("method"), str)
                or ("id" in request and type(request["id"]) not in (int, str))
            ):
                reply(None, error=dict(code=-32600, message="invalid request"))
                continue
            method = request["method"]
            if "id" not in request:
                if method == "notifications/initialized" and state == "initializing":
                    state = "ready"
                continue
            ident = request["id"]
            params = request.get("params", {})
            if not isinstance(params, dict):
                reply(ident, error=dict(code=-32602, message="invalid parameters"))
            elif method == "initialize" and state == "new":
                if not (
                    isinstance(params.get("protocolVersion"), str)
                    and isinstance(params.get("capabilities"), dict)
                    and isinstance(params.get("clientInfo"), dict)
                ):
                    reply(ident, error=dict(code=-32602, message="invalid initialization"))
                    continue
                reply(
                    ident,
                    result=dict(
                        protocolVersion=VERSION,
                        capabilities=dict(tools={}),
                        serverInfo=dict(name="prisma-studio", version="1.0"),
                    ),
                )
                state = "initializing"
            elif method == "ping":
                reply(ident, result={})
            elif state != "ready":
                reply(ident, error=dict(code=-32002, message="initialize first"))
            elif method == "tools/list":
                reply(ident, result=dict(tools=list(tools.values())))
            elif method == "tools/call":
                if not isinstance(params.get("name"), str) or params["name"] not in tools:
                    reply(ident, error=dict(code=-32602, message="unknown tool"))
                    continue
                try:
                    reply(ident, result=dict(content=call(session, params)))
                except (ValueError, OSError, OverflowError, RecursionError) as e:
                    reply(ident, result=dict(isError=True, content=[text({"error": str(e)})]))
            else:
                reply(ident, error=dict(code=-32601, message="method not found"))

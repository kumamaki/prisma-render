#!/usr/bin/env python3
"""Prisma Studio editor: local bridge server (Python stdlib only).

Serves the browser editor, the WebGPU runtime modules and a JSON API backed by
one persistent build/studio worker. Binds to 127.0.0.1 only.

    python3 editor/server.py --port 8765
    python3 editor/server.py --port 0      # prints LISTENING http://127.0.0.1:<port>
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import signal
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from studio_bridge import DEFAULT_SCENE, ROOT, EditorError, StudioBridge  # noqa: E402

ALLOWED_HOSTS = ("127.0.0.1", "localhost")
RUNTIME_FILES = {"scene_pack.mjs", "pbr_raster.wgsl", "pathtrace.wgsl"}
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".wgsl": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".json": "application/json",
}
MAX_BODY = 48 << 20


class Handler(BaseHTTPRequestHandler):
    server_version = "PrismaEditor/1"
    protocol_version = "HTTP/1.1"

    # quiet access log; errors still go to stderr
    def log_message(self, fmt, *args):
        if os.environ.get("PRISMA_EDITOR_LOG"):
            sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    @property
    def bridge(self) -> StudioBridge:
        return self.server.bridge  # type: ignore[attr-defined]

    def _host_ok(self):
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        return host in ALLOWED_HOSTS

    def _send(self, status, body, ctype="application/json", extra=None):
        data = body if isinstance(body, bytes) else json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _error(self, status, message):
        self._send(status, {"ok": False, "error": message, "worker_pid": self.bridge.pid})

    # ------------------------------------------------------------ GET
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._host_ok():
            return self._error(403, "host not allowed")
        path = urlsplit(self.path).path
        try:
            if path == "/api/state":
                return self._send(200, self.bridge.state())
            if path == "/api/health":
                return self._send(200, {"ok": True, "worker_pid": self.bridge.pid, "alive": self.bridge.alive()})
            if path == "/api/mesh":
                query = urlsplit(self.path).query
                keys = []
                for pair in query.split("&"):
                    if pair.startswith("keys="):
                        keys = [k for k in pair[5:].split(",") if k]
                if not keys or len(keys) > 4096 or not all(k.isalnum() and len(k) <= 32 for k in keys):
                    return self._error(400, "expected keys=<shape ids>")
                return self._send(200, self.bridge.mesh_payload(keys))
            if path in ("/", "/index.html"):
                return self._static(HERE / "index.html")
            if path.startswith("/runtime/webgpu/"):
                name = path[len("/runtime/webgpu/"):]
                if name not in RUNTIME_FILES:
                    return self._error(404, "not found")
                return self._static(ROOT / "runtime" / "webgpu" / name)
            if path.startswith("/editor/"):
                rel = path[len("/editor/"):]
                target = (HERE / rel).resolve()
                if HERE not in target.parents or target.suffix not in STATIC_TYPES or target.suffix == ".py":
                    return self._error(404, "not found")
                return self._static(target)
            if path == "/favicon.ico":
                return self._static(HERE / "favicon.svg", "image/svg+xml")
            return self._error(404, "not found")
        except EditorError as exc:
            return self._error(exc.status, str(exc))

    def _static(self, file: Path, ctype=None):
        if not file.is_file():
            return self._error(404, "not found")
        body = file.read_bytes()
        ctype = ctype or STATIC_TYPES.get(file.suffix) or mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        self._send(200, body, ctype)

    def _receive(self, n):
        """A model file of any size, straight to disk."""
        def copy(out):
            left = n
            while left:
                block = self.rfile.read(min(left, 1 << 20))
                if not block:
                    raise EditorError("the upload ended early")
                out.write(block)
                left -= len(block)

        name = parse_qs(urlsplit(self.path).query).get("name", [""])[0]
        try:
            return self._send(200, _with(self.bridge, self.bridge.upload(name, copy)))
        except EditorError as exc:
            # Part of the body may be unread, so this connection cannot go on.
            self.close_connection = True
            return self._error(exc.status, str(exc))
        except OSError as exc:
            self.close_connection = True
            return self._error(507, f"could not store the file: {exc.strerror}")

    # ------------------------------------------------------------ POST
    def do_POST(self):
        if not self._host_ok():
            return self._error(403, "host not allowed")
        path = urlsplit(self.path).path
        length = self.headers.get("Content-Length")
        try:
            n = int(length or 0)
        except ValueError:
            return self._error(400, "invalid Content-Length")
        ctype = (self.headers.get("Content-Type") or "application/json").split(";")[0].strip()
        if path == "/api/scene/upload" and ctype == "application/octet-stream" and n > 0:
            return self._receive(n)
        if n < 0 or n > MAX_BODY:
            return self._error(413, "request body too large")
        raw = self.rfile.read(n) if n else b"{}"
        if ctype != "application/json":
            return self._error(415, "expected application/json")
        try:
            body = json.loads(raw or b"{}", parse_constant=_reject_constant)
        except ValueError as exc:
            return self._error(400, f"invalid JSON: {exc}")
        if not isinstance(body, dict):
            return self._error(400, "expected JSON object")
        b = self.bridge
        if path == "/api/export":
            try:
                payload = b.download(body)
            except EditorError as exc:
                return self._error(exc.status, str(exc))
            ext = body["format"]
            ctype = "model/gltf-binary" if ext == "glb" else "application/json"
            return self._send(200, payload, ctype, {"Content-Disposition": f'attachment; filename="scene.{ext}"'})
        routes = {
            "/api/scene/load": lambda: _with(b, b.load(body.get("path", DEFAULT_SCENE))),
            "/api/scene/upload": lambda: _with(b, b.upload(body.get("filename"), body.get("data_base64"))),
            "/api/pick": lambda: b.pick(body),
            "/api/edit": lambda: _with(b, b.edit(body)),
            "/api/time": lambda: _with(b, b.set_time(body.get("time"))),
            "/api/undo": lambda: _with(b, b.undo()),
            "/api/redo": lambda: _with(b, b.redo()),
            "/api/render/photoreal": lambda: b.photoreal(body),
            "/api/render/preview": lambda: b.preview(body),
        }
        handler = routes.get(path)
        if handler is None:
            return self._error(404, "not found")
        try:
            return self._send(200, handler())
        except EditorError as exc:
            return self._error(exc.status, str(exc))
        except Exception as exc:  # never leak a traceback to the client
            traceback.print_exc()
            return self._error(500, f"internal error: {type(exc).__name__}")


def _reject_constant(value):
    raise ValueError("non-finite number: " + value)


def _with(bridge, status):
    """Every mutating reply carries the live worker identity and history depth."""
    out = dict(status)
    out.update(
        ok=True,
        worker_pid=bridge.pid,
        time=bridge.time,
        version=bridge.version,
        undo=len(bridge.undo_stack),
        redo=len(bridge.redo_stack),
        counts=dict(bridge.counts),
    )
    return out


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prisma Studio interactive editor (local only)")
    parser.add_argument("--host", default="127.0.0.1", help="127.0.0.1 or localhost only")
    parser.add_argument("--port", type=int, default=8765, help="0 picks a free port")
    parser.add_argument("--scene", default=DEFAULT_SCENE, help="repository-relative scene to open")
    parser.add_argument("--worker", default=None, help="path to the build/studio binary")
    args = parser.parse_args(argv)
    if args.host not in ALLOWED_HOSTS:
        print(f"error: refusing to bind {args.host!r}; the editor only listens on 127.0.0.1", file=sys.stderr)
        return 2
    if not 0 <= args.port <= 65535:
        print("error: invalid port", file=sys.stderr)
        return 2
    try:
        bridge = StudioBridge(args.worker)
    except EditorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        bridge.load(args.scene)
    except EditorError as exc:
        bridge.close()
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        httpd = Server(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        bridge.close()
        print(f"error: {exc}", file=sys.stderr)
        return 1
    httpd.bridge = bridge
    stopping = threading.Event()

    def stop(signum, _frame):
        if not stopping.is_set():
            stopping.set()
            threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    port = httpd.server_address[1]
    print(f"LISTENING http://127.0.0.1:{port}", flush=True)
    print(f"WORKER pid={bridge.pid}", flush=True)
    try:
        httpd.serve_forever(poll_interval=0.2)
    finally:
        httpd.server_close()
        bridge.close()
        print("STOPPED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

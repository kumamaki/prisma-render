"""End-to-end check for the interactive Studio editor (editor/server.py).

Starts the real bridge on 127.0.0.1:0 against build/studio and drives the JSON
API the browser uses: state, pick, transform and OpenPBR edits, time, undo/redo,
Photoreal in the same worker, glTF import, path rejection and clean shutdown.
Python stdlib only.
"""

import base64
import json
import os
import signal
import subprocess
import sys
import urllib.error
import urllib.request
import zlib
from pathlib import Path

from check_scenes import glowing, quad

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "editor" / "server.py"
BINARY = ROOT / "build" / "studio"
PASSED = []


def check(condition, label, detail=""):
    if not condition:
        raise AssertionError(f"FAIL {label} {detail}".strip())
    PASSED.append(label)
    print(f"ok   {label}" + (f"  ({detail})" if detail else ""), flush=True)


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    if sys.platform == "darwin":
        state = subprocess.run(["ps", "-p", str(pid), "-o", "state="],
                               capture_output=True, text=True).stdout.strip()
        return bool(state) and not state.startswith("Z")
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return False


class Client:
    def __init__(self, base):
        self.base = base

    def call(self, method, path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=120) as res:
                raw = res.read()
                ctype = res.headers.get("Content-Type", "")
                return res.status, (json.loads(raw) if ctype.startswith("application/json") else raw)
        except urllib.error.HTTPError as err:
            raw = err.read() or b"{}"
            try:
                return err.code, json.loads(raw)
            except ValueError:
                return err.code, {"error": raw[:200].decode("utf-8", "replace")}

    def upload(self, name, body):
        req = urllib.request.Request(self.base + "/api/scene/upload?name=" + name, data=body, method="POST")
        req.add_header("Content-Type", "application/octet-stream")
        try:
            with urllib.request.urlopen(req, timeout=120) as res:
                return res.status, json.loads(res.read())
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read() or b"{}")

    def get(self, path, **kw):
        return self.call("GET", path, **kw)

    def post(self, path, body=None, **kw):
        return self.call("POST", path, body if body is not None else {}, **kw)


def pixels(data):
    """(x, y) -> RGB of the unfiltered PNG the server writes."""
    width = int.from_bytes(data[16:20], "big")
    at, packed = 8, b""
    while at < len(data):
        size = int.from_bytes(data[at : at + 4], "big")
        if data[at + 4 : at + 8] == b"IDAT":
            packed += data[at + 8 : at + 8 + size]
        at += 12 + size
    raw = zlib.decompress(packed)
    assert all(raw[y * (3 * width + 1)] == 0 for y in range(width)), "filtered PNG"
    return lambda x, y: tuple(raw[y * (3 * width + 1) + 1 + 3 * x :][:3])


def start():
    proc = subprocess.Popen(
        [sys.executable, str(SERVER), "--port", "0"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    # readline blocks until the server prints; it returns "" if the server dies.
    while True:
        line = proc.stdout.readline()
        if line.startswith("LISTENING "):
            return proc, line.split()[1]
        if not line:
            proc.wait(timeout=10)
            raise AssertionError("server did not start: " + proc.stderr.read())


def stop(proc, sig):
    proc.send_signal(sig)
    try:
        out, _ = proc.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise AssertionError("server did not exit after " + sig.name)
    return proc.returncode, out


def main():
    if not BINARY.is_file():
        raise SystemExit("build/studio missing: run make build/studio first")

    # 1. Host policy: anything but loopback is refused before binding.
    bad = subprocess.run(
        [sys.executable, str(SERVER), "--host", "0.0.0.0", "--port", "0"],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    check(bad.returncode != 0 and "LISTENING" not in bad.stdout and "refusing" in bad.stderr,
          "rejects --host 0.0.0.0", f"exit {bad.returncode}")

    proc, url = start()
    pid = None
    try:
        check(url.startswith("http://127.0.0.1:") and not url.endswith(":0"), "listens on 127.0.0.1 with --port 0", url)
        api = Client(url)

        # 2. State of the default dial scene.
        status, st = api.get("/api/state")
        pid = st["worker_pid"]
        check(status == 200 and st["scene"]["id"] == "examples/studio/dial.json", "state loads dial.json")
        check(alive(pid) and st["worker"]["alive"], "persistent worker is alive", f"pid {pid}")
        check(st["parts"]["grip"]["parent"] == "rotor" and len(st["objects"]) == 174,
              "scene tree has hierarchy and 174 objects")
        check(all(len(o["aabb"]) == 6 for o in st["objects"]), "every object has an AABB")
        brass0 = dict(st["materials"]["brass"])
        check({"base_color", "metalness", "specular_roughness", "specular_ior", "coat_weight", "sheen_weight",
               "thin_film_thickness_nm", "transmission_weight", "emission_luminance"} <= set(brass0),
              "OpenPBR material records")
        check(st["undo"]["count"] == 0 and st["redo"]["count"] == 0 and st["time"] == 0, "fresh undo/redo and time")
        check({"mode", "native_ms", "update_ms"} <= set(st["bvh"]) and st["stats"]["triangles"] > 0,
              "telemetry has bvh mode, native_ms, update_ms, triangles",
              f"{st['bvh']['mode']} {st['stats']['triangles']} tris")
        builds0 = st["bvh"]["counts"]["build"]

        # 3. Static assets and the shared WebGPU runtime modules.
        for path in ("/", "/editor/app.js", "/editor/styles.css", "/runtime/webgpu/scene_pack.mjs",
                     "/runtime/webgpu/pbr_raster.wgsl", "/runtime/webgpu/pathtrace.wgsl"):
            code, _ = api.get(path)
            check(code == 200, "serves " + path)
        for path in ("/runtime/webgpu/daemon.mjs", "/editor/server.py"):
            code, _ = api.get(path)
            check(code == 404, "does not serve " + path)
        code, _ = api.get("/api/state", headers={"Host": "attacker.example"})
        check(code == 403, "rejects foreign Host header")

        # 4. Picking through the scene camera centre ray.
        cam = dict(st["camera"], aspect=1.0)
        code, pick = api.post("/api/pick", {"u": 0.5, "v": 0.5, "camera": cam, "instance_id": 0})
        check(code == 200 and pick["hit"] and pick["triangles_tested"] > 0, "pick hits geometry",
              f"{pick.get('object')} at {pick.get('distance_mm')} mm")
        check(pick["worker_pid"] == pid and "mrt_agrees" in pick, "pick reports worker and id-buffer agreement")
        code, miss = api.post("/api/pick", {"u": 0.01, "v": 0.01, "camera": cam})
        check(code == 200 and not miss["hit"], "pick in an empty corner misses")

        # 5. Transform edits on the live worker: same pid, refit or reuse, never rebuild.
        pointer0 = list(st["parts"]["pointer"]["pos"])
        code, ed = api.post("/api/edit", {"target": "part", "name": "pointer", "transform": {"pos": [0, 30, 10]}})
        check(code == 200 and ed["worker_pid"] == pid and ed["bvh"] in ("refit", "reuse"),
              "translate edit keeps worker and refits", ed.get("bvh"))
        code, ed2 = api.post("/api/edit", {"target": "part", "name": "grip", "transform": {"rot": [0, 15, 0]}})
        check(code == 200 and ed2["bvh"] in ("refit", "reuse"), "rotate edit refits", ed2.get("bvh"))
        code, live = api.post("/api/edit", {"target": "part", "name": "body", "transform": {"pos": [0, 14, 0]},
                                            "transient": True})
        check(code == 200 and live.get("transient") and live["undo"] == 2,
              "transient drag update adds no undo step")
        code, done = api.post("/api/edit", {"target": "part", "name": "body", "transform": {"pos": [0, 15, 0]}})
        check(code == 200 and done["undo"] == 3, "drag commit adds one undo step")
        code, sc = api.post("/api/edit", {"target": "part", "name": "collar", "transform": {"scale": [1.1, 1, 1.1]}})
        check(code == 200 and sc["worker_pid"] == pid and sc["bvh"] in ("refit", "reuse"), "scale edit refits", sc.get("bvh"))

        # 6. OpenPBR edit: CPU-mapped and GPU-only fields.
        code, me = api.post("/api/edit", {"target": "material", "name": "brass",
                                          "openpbr": {"specular_roughness": 0.41, "sheen_weight": 0.25}})
        check(code == 200 and me["bvh"] == "reuse" and me["worker_pid"] == pid
              and me["cpu_applied"] == ["specular_roughness"] and me["gpu_only"] == ["sheen_weight"],
              "OpenPBR edit reuses the BVH")
        _, st2 = api.get("/api/state")
        check(st2["materials"]["brass"]["specular_roughness"] == 0.41 and st2["materials"]["brass"]["sheen_weight"] == 0.25,
              "OpenPBR values read back")
        code, _ = api.post("/api/edit", {"target": "material", "name": "brass", "openpbr": {"metalness": 7}})
        _, st3 = api.get("/api/state")
        check(code == 400 and st3["undo"]["count"] == 5 and st3["materials"]["brass"] == st2["materials"]["brass"],
              "invalid edit answers 400 and rolls back")

        # 7. Time on the live worker.
        code, tm = api.post("/api/time", {"time": 1.5})
        check(code == 200 and tm["worker_pid"] == pid and tm["bvh"] in ("reuse", "refit") and tm["time"] == 1.5,
              "time update without rebuild", tm.get("bvh"))

        # 8. Undo/redo restore exact values on the same worker.
        code, u1 = api.post("/api/undo")
        _, s_u1 = api.get("/api/state")
        check(code == 200 and s_u1["materials"]["brass"] == brass0 and u1["worker_pid"] == pid,
              "undo restores exact OpenPBR values", u1.get("bvh"))
        for _ in range(4):
            api.post("/api/undo")
        _, s_u = api.get("/api/state")
        check(s_u["parts"]["pointer"]["pos"] == pointer0 and s_u["undo"]["count"] == 0 and s_u["redo"]["count"] == 5,
              "undo restores exact transform", str(s_u["parts"]["pointer"]["pos"]))
        code, _ = api.post("/api/undo")
        check(code == 409, "undo past the start answers 409")
        code, r1 = api.post("/api/redo")
        _, s_r = api.get("/api/state")
        check(code == 200 and s_r["parts"]["pointer"]["pos"] == [0.0, 30.0, 10.0] and r1["worker_pid"] == pid
              and r1["bvh"] in ("refit", "reuse"), "redo restores exact transform", r1.get("bvh"))
        for _ in range(4):
            api.post("/api/redo")
        _, s_r5 = api.get("/api/state")
        check(s_r5["materials"]["brass"]["specular_roughness"] == 0.41 and s_r5["redo"]["count"] == 0,
              "redo replays the OpenPBR edit")
        code, _ = api.post("/api/redo")
        check(code == 409, "redo past the end answers 409")
        check(s_r5["time"] == 1.5, "timeline position survives undo/redo")

        # 9. Keyframes on the timeline.
        code, _ = api.post("/api/edit", {"target": "keyframe", "name": "pointer", "time": 2.0})
        _, s_k = api.get("/api/state")
        check(code == 200 and 2.0 in s_k["parts"]["pointer"]["keys"], "keyframe added at 2.0 s",
              str(s_k["parts"]["pointer"]["keys"]))

        # 10. Photoreal and Fast preview in the same worker, no rebuild.
        _, before = api.get("/api/state")
        code, ph = api.post("/api/render/photoreal", {"width": 128, "spp": 2, "camera": cam})
        png = base64.b64decode(ph["png_base64"]) if code == 200 else b""
        _, after = api.get("/api/state")
        check(code == 200 and png[:4] == b"\x89PNG", "Photoreal returns a valid PNG",
              f"{len(png)} bytes, {ph.get('render_ms')} ms, {ph.get('error', 'no error')}")
        check(ph["worker_pid"] == pid and ph["scene_rebuilt"] is False
              and after["bvh"]["counts"] == before["bvh"]["counts"], "Photoreal reuses the live worker scene",
              f"bvh {ph.get('bvh')}")
        check(ph["device"] == ph["requested_device"] == "cpu", "Photoreal defaults to CPU")
        code, auto = api.post("/api/render/photoreal", dict(width=128, spp=2, camera=cam, device="auto"))
        check(code == 200 and auto["device"] == "cpu" and auto["device_fallback"]
              and auto["png_base64"] == ph["png_base64"], "Auto preserves the camera and CPU pixels")
        code, bad = api.post("/api/render/photoreal", dict(device="invalid"))
        check(code == 400 and "device" in bad["error"], "reject unknown render device")
        code, pv = api.post("/api/render/preview", {"width": 96, "spp": 2, "camera": cam})
        check(code == 200 and base64.b64decode(pv["png_base64"])[:4] == b"\x89PNG" and pv["worker_pid"] == pid,
              "Fast preview frame from the live worker", f"{pv.get('render_ms')} ms")
        check(after["bvh"]["counts"]["build"] == builds0, "no full rebuild since load", str(after["bvh"]["counts"]))
        code, saved = api.post("/api/export", {"format": "json", "camera": cam, "version": after["version"]})
        check(code == 200 and "aspect" not in saved["camera"] and saved["camera"]["eye"] == cam["eye"]
              and any(k["time"] == 2 for k in saved["parts"]["pointer"]["motion"]),
              "scene export includes the viewport camera and keyed edits")
        code, _ = api.post("/api/export", {"format": "glb", "path": "ignored.glb"})
        check(code == 400, "downloads never accept output paths")
        code, _ = api.post("/api/export", {"format": "json", "version": -1})
        check(code == 409, "stale export refuses to capture a different pose")

        # 11. glTF import into the same worker.
        code, gl = api.post("/api/scene/load", {"path": "tests/fixtures/gltf/Box.glb"})
        _, sg = api.get("/api/state")
        check(code == 200 and gl["worker_pid"] == pid and sg["scene"]["kind"] == "import" and len(sg["objects"]) >= 1,
              "loads tests/fixtures/gltf/Box.glb", sg["scene"]["id"])
        part = next(iter(sg["parts"]))
        code, ge = api.post("/api/edit", {"target": "part", "name": part, "transform": {"pos": [120, 0, 0]}})
        check(code == 200 and ge["bvh"] in ("refit", "reuse") and ge["worker_pid"] == pid,
              "imported mesh edit refits", ge.get("bvh"))
        code, gp = api.post("/api/pick", {"u": 0.5, "v": 0.5, "camera": dict(sg["camera"], aspect=1.0)})
        check(code == 200 and gp["worker_pid"] == pid, "pick on the imported scene")
        code, _ = api.post("/api/export", {"format": "json"})
        check(code == 409, "no partial studio recipe for imported meshes")

        # A scene far past the old 5 m volume, with a picture on it and a flaw.
        sign = quad(**glowing(), nodes=[{"mesh": 0, "name": "board", "scale": [30, 30, 30]}, {"mesh": 7}])
        sign["scenes"] = [{"nodes": [0, 1]}]
        code, up = api.upload("sign.gltf", json.dumps(sign).encode())
        _, big = api.get("/api/state")
        check(code == 200 and big["stats"]["bounds_mm"][3] == 30000, "streams a 60 m model at its real size",
              str(big["stats"]["bounds_mm"]))
        check(len(big["scene"]["import"]["notes"]) == 1, "names what it left out", big["scene"]["import"]["notes"][0])
        front = {"eye": [0, 0, 120000], "target": [0, 0, 0], "fov": 28, "aspect": 1}
        code, hit = api.post("/api/pick", {"u": 0.25, "v": 0.25, "camera": front, "instance_id": 1})
        check(hit.get("part") == "board" and hit["mrt_agrees"] and abs(hit["point_mm"][2]) < 1,
              "picks with the worker's own ray", hit.get("method"))
        code, ph = api.post("/api/render/photoreal", {"width": 64, "spp": 4, "camera": front})
        rgb = pixels(base64.b64decode(ph["png_base64"])) if code == 200 else None
        check(code == 200 and all(rgb(x, y)[k] == max(rgb(x, y)) > min(rgb(x, y)) + 40
                                  for x, y, k in ((16, 16, 0), (48, 16, 1), (16, 48, 2))),
              "Photoreal shows the texture", ph.get("settings"))
        code, bad = api.post("/api/render/photoreal", dict(width=64, spp=4, camera=front, device="gpu"))
        check(code == 400 and "imported models" in bad["error"], "no silent CPU for forced GPU")
        api.post("/api/edit", {"target": "part", "name": "board", "transform": {"pos": [500, 0, 0]}})
        _, moved = api.get("/api/state")
        api.post("/api/undo")
        _, back = api.get("/api/state")
        check(moved["stats"]["bounds_mm"][3] == 30500 and back["stats"] == big["stats"], "moves and restores the model")
        code, bad = api.upload("broken.glb", b"glTF nothing here")
        _, kept = api.get("/api/state")
        check(code == 400 and kept["stats"] == back["stats"], "an unreadable upload keeps the open scene", bad.get("error"))
        code, _ = api.post("/api/render/preview", {"width": 64})
        check(code == 200, "the kept scene still renders")

        # 12. Path rejection and the espresso scene.
        for bad_path in ("../README.md", "examples/../../etc/passwd", "/etc/passwd"):
            code, err = api.post("/api/scene/load", {"path": bad_path})
            check(code == 400, "rejects " + bad_path, err.get("error"))
        code, _ = api.post("/api/scene/load", {"path": "examples/studio/missing.json"})
        check(code == 404, "missing scene answers 404")
        code, esp = api.post("/api/scene/load", {"path": "benchmarks/espresso/espresso.json"})
        check(code == 200 and esp["worker_pid"] == pid, "loads benchmarks/espresso/espresso.json")
        code, et = api.post("/api/time", {"time": 2.5})
        check(code == 200 and et["bvh"] in ("refit", "reuse"), "animated espresso time refits", et.get("bvh"))

        # 13. Native studies share a worker. Scrubbing must not keep every
        # historic simulation mesh or serve stale bytes after seeking back.
        code, _ = api.post("/api/scene/load", {"path": "study:../dial"})
        check(code == 400, "study names use the built-in allowlist")
        studies = {s["id"] for s in st["scenes"] if s["kind"] == "study"}
        check(len(studies) == 8, "eight built-in native studies")
        for name in sorted(studies):
            code, info = api.post("/api/scene/load", {"path": name})
            check(code == 200 and info["worker_pid"] == pid, "loads " + name)
            if name not in ("study:dress", "study:splash"):
                continue
            part = "pour" if name == "study:splash" else "alma_skirt"
            poses = []
            for t in (0, 0.08, 0.16, 0.08):
                api.post("/api/time", {"time": t})
                _, current = api.get("/api/state")
                assert current["time"] == t and current["parts"][part]["animated"]
                assert current["stats"]["cached_meshes"] == 0
                key = next(o["shape"] for o in current["objects"] if o["part"] == part)
                _, packet = api.get("/api/mesh?keys=" + key)
                poses.append(packet["meshes"][key]["positions"])
            check(poses[1] == poses[3] and poses[0] != poses[1] != poses[2],
                  name + " mesh replay and eviction")
            code, payload = api.post("/api/export", {"format": "glb"})
            check(code == 200 and payload[:4] == b"glTF", name + " live model download")
            code, photo = api.post("/api/render/photoreal", {"width": 64, "spp": 2})
            check(code == 200 and photo["settings"] == name, name + " native study lights")
    finally:
        rc, out = stop(proc, signal.SIGTERM)
    # bridge.close() waits for the worker before the server prints STOPPED.
    check("STOPPED" in out and rc == 0, "SIGTERM shuts down cleanly", f"exit {rc}")
    check(pid is not None and not alive(pid), "worker exits with the server (no orphan)", f"pid {pid}")

    proc2, url2 = start()
    _, st = Client(url2).get("/api/state")
    pid2 = st["worker_pid"]
    rc2, out2 = stop(proc2, signal.SIGINT)
    check("STOPPED" in out2 and rc2 == 0 and not alive(pid2), "SIGINT shuts down and reaps the worker", f"pid {pid2}")
    print(f"check_editor: {len(PASSED)} checks passed", flush=True)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as err:
        print(err, flush=True)
        sys.exit(1)

"""Live bridge between the browser editor and one persistent build/studio worker.

The bridge reuses the transactional Studio session from studio/cli.py and the
scene schema from studio/model.py without editing them. Every edit is applied to
the same worker process; undo and redo replay earlier document snapshots whose
untouched parts keep their identity, so the worker answers with reuse or refit
instead of rebuilding the scene.

glTF, GLB and OBJ files are loaded through studio/imported.py, as in the CLI:
the same worker reads vertices and images straight from the file.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDIO = ROOT / "studio"
if str(STUDIO) not in sys.path:
    sys.path.insert(0, str(STUDIO))

import author  # noqa: E402
import cli  # noqa: E402  (studio/cli.py, imported read-only)
import export  # noqa: E402
import imported  # noqa: E402
import photo  # noqa: E402
from model import FAR, PRESETS, Model, aim, fields, read, rotate, rotation, tokens  # noqa: E402

DURATION = 4.0
SCENE_EXTENSIONS = (".json", ".glb", ".gltf", ".obj")
DEFAULT_SCENE = "examples/studio/dial.json"
DEFAULT_PHOTO = "examples/studio/tabletop.json"
NAME_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
DEFAULT_BG = [0.15, 0.16, 0.17]

# OpenPBR parameters the inspector exposes. "cpu" names the Studio worker field
# that consumes the value; None means the WebGPU PBR path consumes it and the
# CPU worker material schema (color metal rough ior grain coat anisotropy) does not.
OPENPBR_FIELDS = {
    "base_color": ("color", "color"),
    "metalness": ("number", "metal"),
    "specular_roughness": ("number", "rough"),
    "specular_ior": ("number", "ior"),
    "coat_weight": ("number", "coat"),
    "coat_roughness": ("number", None),
    "sheen_weight": ("number", None),
    "thin_film_weight": ("number", None),
    "thin_film_thickness_nm": ("number", None),
    "transmission_weight": ("number", "ior"),
    "subsurface_weight": ("number", None),
    "emission_luminance": ("number", None),
    "specular_anisotropy": ("number", "anisotropy"),
}
OPENPBR_RANGES = {
    "metalness": (0, 1),
    "specular_roughness": (0, 1),
    "specular_ior": (1.0, 2.5),
    "coat_weight": (0, 1),
    "coat_roughness": (0, 1),
    "sheen_weight": (0, 1),
    "thin_film_weight": (0, 1),
    "thin_film_thickness_nm": (0, 2000),
    "transmission_weight": (0, 1),
    "subsurface_weight": (0, 1),
    "emission_luminance": (0, 1000),
    "specular_anisotropy": (0, 1),
}
SIDECAR_DEFAULTS = {
    "coat_roughness": 0.08,
    "sheen_weight": 0.0,
    "thin_film_weight": 0.0,
    "thin_film_thickness_nm": 500.0,
    "subsurface_weight": 0.0,
    "emission_luminance": 0.0,
}
SCALABLE = {"box", "cylinder", "sphere", "torus"}


class EditorError(ValueError):
    """A request the editor refuses. Maps to an HTTP status."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def require(condition, message, status=400):
    if not condition:
        raise EditorError(message, status)


def finite_vector(value, n=3, low=-FAR, high=FAR, label="vector"):
    require(isinstance(value, list) and len(value) == n, f"{label}: expected {n} numbers")
    out = []
    for x in value:
        require(type(x) in (int, float) and math.isfinite(x), f"{label}: non-finite value")
        require(low <= x <= high, f"{label}: value out of range [{low}, {high}]")
        out.append(float(x))
    return out


def r5(x):
    return round(float(x), 5)


# ---------------------------------------------------------------- quaternions


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]


def qconj(q):
    return [-q[0], -q[1], -q[2], q[3]]


def qrotate(q, v):
    return qmul(qmul(q, [*v, 0.0]), qconj(q))[:3]


def mat3_to_quat(m):
    """Column-major 3x3 rotation (cols = images of x, y, z) to quaternion xyzw."""
    (m00, m10, m20), (m01, m11, m21), (m02, m12, m22) = m
    trace = m00 + m11 + m22
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2
        q = [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2
        q = [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2
        q = [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return [c / n for c in q]


def quat_to_euler_xyz(q):
    """Inverse of model.rotation(): q = qz * qy * qx (angles in degrees)."""
    x, y, z, w = q
    sinr = 2 * (w * x + y * z)
    cosr = 1 - 2 * (x * x + y * y)
    rx = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2 * (w * y - z * x)))
    ry = math.asin(sinp)
    siny = 2 * (w * z + x * y)
    cosy = 1 - 2 * (y * y + z * z)
    rz = math.atan2(siny, cosy)
    return [math.degrees(rx), math.degrees(ry), math.degrees(rz)]


# ---------------------------------------------------------------- picking


def ray_from_camera(camera, u, v):
    eye = camera["eye"]
    target = camera["target"]
    fov = camera["fov"]
    aspect = camera.get("aspect", 1.0)
    fwd = [t - e for t, e in zip(target, eye)]
    fl = math.sqrt(sum(c * c for c in fwd))
    require(fl > 1e-6, "camera eye equals target")
    fwd = [c / fl for c in fwd]
    up_ref = [0.0, 1.0, 0.0]
    right = [fwd[1] * up_ref[2] - fwd[2] * up_ref[1], fwd[2] * up_ref[0] - fwd[0] * up_ref[2], fwd[0] * up_ref[1] - fwd[1] * up_ref[0]]
    rl = math.sqrt(sum(c * c for c in right)) or 1.0
    right = [c / rl for c in right]
    up = [right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0]]
    half = math.tan(math.radians(fov) / 2)
    sx = (2 * u - 1) * half * aspect
    sy = (1 - 2 * v) * half
    d = [fwd[i] + sx * right[i] + sy * up[i] for i in range(3)]
    dl = math.sqrt(sum(c * c for c in d))
    return list(eye), [c / dl for c in d]


def ray_aabb(origin, direction, box):
    tmin, tmax = -math.inf, math.inf
    for i in range(3):
        o, d = origin[i], direction[i]
        lo, hi = box[i], box[i + 3]
        if abs(d) < 1e-12:
            if o < lo or o > hi:
                return None
            continue
        t1, t2 = (lo - o) / d, (hi - o) / d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin, tmax = max(tmin, t1), min(tmax, t2)
        if tmin > tmax:
            return None
    if tmax < 0:
        return None
    return max(tmin, 0.0)


def ray_triangles(origin, direction, verts, faces):
    """Moller-Trumbore over world-space triangles. Returns nearest t or None."""
    best = None
    ox, oy, oz = origin
    dx, dy, dz = direction
    for a, b, c in faces:
        ax, ay, az = verts[a]
        bx, by, bz = verts[b]
        cx, cy, cz = verts[c]
        e1x, e1y, e1z = bx - ax, by - ay, bz - az
        e2x, e2y, e2z = cx - ax, cy - ay, cz - az
        px, py, pz = dy * e2z - dz * e2y, dz * e2x - dx * e2z, dx * e2y - dy * e2x
        det = e1x * px + e1y * py + e1z * pz
        if abs(det) < 1e-12:
            continue
        inv = 1.0 / det
        tx, ty, tz = ox - ax, oy - ay, oz - az
        uu = (tx * px + ty * py + tz * pz) * inv
        if uu < 0 or uu > 1:
            continue
        qx, qy, qz = ty * e1z - tz * e1y, tz * e1x - tx * e1z, tx * e1y - ty * e1x
        vv = (dx * qx + dy * qy + dz * qz) * inv
        if vv < 0 or uu + vv > 1:
            continue
        t = (e2x * qx + e2y * qy + e2z * qz) * inv
        if t > 1e-6 and (best is None or t < best):
            best = t
    return best


# ---------------------------------------------------------------- imported scenes


def _studio_name(raw, used, fallback):
    text = "".join(ch if ch in NAME_OK else "_" for ch in (raw or ""))
    if not text or not text[0].isalpha():
        text = fallback + ("_" + text if text else "")
    text = text[:56]
    candidate, n = text, 2
    while candidate in used:
        candidate = f"{text}_{n}"
        n += 1
    used.add(candidate)
    return candidate


def decompose(m):
    """Column-major 4x4 (glTF order) to translation, rotation quaternion, scale."""
    cols = [m[0:3], m[4:7], m[8:11]]
    scale = [math.sqrt(sum(c * c for c in col)) or 1.0 for col in cols]
    rot = [[c / s for c in col] for col, s in zip(cols, scale)]
    det = (
        rot[0][0] * (rot[1][1] * rot[2][2] - rot[2][1] * rot[1][2])
        - rot[1][0] * (rot[0][1] * rot[2][2] - rot[2][1] * rot[0][2])
        + rot[2][0] * (rot[0][1] * rot[1][2] - rot[1][1] * rot[0][2])
    )
    if det < 0:
        scale[0] = -scale[0]
        rot[0] = [-c for c in rot[0]]
    return list(m[12:15]), mat3_to_quat(rot), scale


def load_imported(path):
    """(document, asset, sidecar) of a model file, read by the CLI's importer."""
    asset = imported.load(path)
    materials, openpbr, parts = {}, {}, {}
    for key, look in asset.looks.items():
        *color, metal, rough, ior, _, coat, anisotropy = look.row()
        materials[key] = dict(color=[r5(c) for c in color], metal=r5(metal), rough=r5(rough))
        for name, value, plain in (("ior", ior, 1), ("coat", coat, 0), ("anisotropy", anisotropy, 0)):
            if value != plain:
                materials[key][name] = r5(value)
        openpbr[key] = dict(
            emission_luminance=r5(max(look.emission)),
            specular_ior=r5(ior if ior > 1 else 1.5),
            transmission_weight=1.0 if ior > 1 else 0.0,
        )
    asset.drawn = {}  # part -> what the file says, for parts nobody has moved
    for key, shape, look, pos, axes in asset.instances:
        _, q, scale = decompose([*axes[:3], 0, *axes[3:6], 0, *axes[6:9], 0, *pos, 1])
        part = dict(
            mesh=shape,
            material=look,
            pos=[r5(c) for c in pos],
            rot=[r5(c) for c in quat_to_euler_xyz(q)],
            scale=[r5(c) for c in scale],
        )
        parts[key] = part
        asset.drawn[key] = part, pos, axes
    view = asset.view()
    data = dict(
        version=1,
        camera=dict(
            eye=[r5(c) for c in view["eye"]], target=[r5(c) for c in view["target"]], fov=r5(view["fov"])
        ),
        materials=materials,
        parts=parts,
    )
    size = math.dist(asset.lo, asset.hi) / 2
    openpbr["__import__"] = dict(mm_per_unit=1000.0, source_radius_m=r5(size))
    return data, asset, openpbr


class ImportModel:
    """Duck-typed counterpart of model.Model for a model file.

    Vertices, texture coordinates and images stay in the file: the worker reads
    them from there. A part that was not moved keeps the exact transform the
    file gives it, including shear, which pos, rot and scale cannot express.
    """

    def __init__(self, data, asset):
        self.data = data
        self.imported = asset
        self.notes = asset.report()
        self.camera = [
            *finite_vector(data["camera"]["eye"], label="camera eye"),
            *finite_vector(data["camera"]["target"], label="camera target"),
            *data.get("background", DEFAULT_BG),
            data["camera"]["fov"],
            data.get("light", 0),
        ]
        self.materials = {}
        for key, m in data["materials"].items():
            self.materials[key] = [
                *finite_vector(m["color"], 3, 0, 1, "color"),
                m.get("metal", 0),
                m.get("rough", 0.5),
                m.get("ior", 1),
                m.get("grain", 0),
                m.get("coat", 0),
                m.get("anisotropy", 0),
            ]
            vals = self.materials[key]
            require(
                vals[5] == 1 or (vals[5] >= 1.001 and vals[3] == vals[4] == vals[6] == vals[7] == vals[8] == 0),
                f"{key}: glass needs zero metal, grain, roughness, coat and anisotropy",
            )
        self.objects = []
        self.nodes = {}
        self.world = {}
        self.placed = []
        self.time = 0
        self.holes = 0
        for key, part in data["parts"].items():
            require(part["material"] in self.materials, f"{key}: missing material {part['material']}")
            pos = finite_vector(part["pos"], label=key + " pos")
            rot = finite_vector(part["rot"], low=-3600, high=3600, label=key + " rot")
            scale = finite_vector(part.get("scale", [1, 1, 1]), label=key + " scale")
            q = rotation(rot)
            node = _Node(key, None, pos, q, [], f"imported {part['mesh']}", part["material"])
            self.nodes[key] = node
            self.objects.append(node)
            self.world[key] = (pos, q)
            source, exact, axes = self.imported.drawn[key]
            if part["pos"] == source["pos"]:
                pos = exact
            if part["rot"] != source["rot"] or part["scale"] != source["scale"]:
                axes = [c * scale[i] for i, e in enumerate(([1, 0, 0], [0, 1, 0], [0, 0, 1])) for c in rotate(q, e)]
            self.placed.append((key, part["mesh"], part["material"], pos, axes))

    def names(self):
        return {node.name: node.material for node in self.objects}

    def command(self):
        slot = {key: i for i, key in enumerate(self.materials)}
        return " ".join(
            [
                "update",
                str(len(self.materials)),
                *(tokens(m) for m in self.materials.values()),
                str(len(self.objects)),
                *self.imported.rows(0, slot, self.placed),
                *self.imported.tail(slot),
            ]
        )


class _Node:
    __slots__ = ("name", "parent", "pos", "rot", "keys", "shape", "material")

    def __init__(self, name, parent, pos, rot, keys, shape, material):
        self.name, self.parent, self.pos, self.rot = name, parent, pos, rot
        self.keys, self.shape, self.material = keys, shape, material


# ---------------------------------------------------------------- bridge


def _pdeathsig():
    """Linux: the worker dies with the bridge even on SIGKILL (no orphans)."""
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except Exception:
        pass


class StudioBridge:
    def __init__(self, binary=None):
        self.binary = Path(binary) if binary else ROOT / "build" / "studio"
        require(self.binary.is_file(), f"missing worker binary {self.binary}; run make build/studio", 500)
        self.lock = threading.RLock()
        self.uploads = Path(tempfile.mkdtemp(prefix="prisma-editor-"))
        self.upload_folder = None
        self.proc = subprocess.Popen(
            [str(self.binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            preexec_fn=_pdeathsig if sys.platform.startswith("linux") else None,
        )
        self.session = cli.Session(self.proc)
        self.counts = {"build": 0, "refit": 0, "reuse": 0}
        self.last = {"bvh": None, "native_ms": None, "update_ms": None}
        self.mesh_cache = {}
        self.version = 0
        self.kind = None
        self.scene_id = None
        self.data = None
        self.sidecar = {}
        self.asset = None
        self.undo_stack = []
        self.redo_stack = []
        self.time = 0.0
        self.renders = {"photoreal": 0, "preview": 0}
        # Snapshot taken when a gizmo drag starts; the final commit of the drag
        # becomes one undo step even though the worker saw every intermediate pose.
        self.drag_before = None
        self.transient = False

    # ---------------------------------------------------------- lifecycle
    @property
    def pid(self):
        return self.proc.pid

    def alive(self):
        return self.proc.poll() is None

    def close(self):
        with self.lock:
            if self.proc.poll() is None:
                try:
                    self.proc.stdin.close()
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=3)
            shutil.rmtree(self.uploads, ignore_errors=True)

    # ---------------------------------------------------------- scenes
    def scenes(self):
        items = [
            dict(id="examples/studio/dial.json", label="Dial", kind="studio"),
            dict(id="benchmarks/espresso/espresso.json", label="Espresso", kind="studio"),
        ]
        fixtures = ROOT / "tests" / "fixtures"
        for file in sorted(fixtures.rglob("*")):
            if file.suffix.lower() in (".glb", ".gltf", ".obj") and file.is_file():
                rel = file.relative_to(ROOT).as_posix()
                items.append(dict(id=rel, label=file.name, kind=file.suffix.lower()[1:]))
        available = [i for i in items if (ROOT / i["id"]).is_file()]
        available[2:2] = [
            dict(id="study:" + name, label=name.capitalize(), kind="study")
            for name in author.studies()
        ]
        return available

    def resolve_scene(self, raw):
        require(isinstance(raw, str) and raw, "expected scene path")
        require("\0" not in raw and "\\" not in raw, "invalid scene path")
        require(not raw.startswith("/") and not raw.startswith("~"), "absolute paths are not allowed")
        require(".." not in Path(raw).parts and "/../" not in "/" + raw + "/", "path traversal is not allowed")
        path = (ROOT / raw).resolve()
        require(path == ROOT or ROOT in path.parents, "path escapes the repository")
        require(path.suffix.lower() in SCENE_EXTENSIONS, "choose .json, .glb, .gltf or .obj")
        require(path.is_file(), "scene not found: " + raw, 404)
        return path

    def load(self, raw):
        if isinstance(raw, str) and raw.startswith("study:"):
            require(raw[6:] in author.studies(), "unknown study")
            return self._load_path(None, raw)
        path = self.resolve_scene(raw)
        return self._load_path(path, path.relative_to(ROOT).as_posix())

    def upload(self, filename, source):
        """`source` is base64 text, or a function that writes the file."""
        require(isinstance(filename, str) and filename, "expected filename")
        name = Path(filename).name
        require(name == filename and not name.startswith("."), "invalid filename")
        suffix = Path(name).suffix.lower()
        require(suffix in (".glb", ".gltf", ".obj", ".json"), "choose .glb, .gltf, .obj or .json")
        # The open scene still reads its own file until the new one is accepted.
        folder = Path(tempfile.mkdtemp(dir=self.uploads))
        dest = folder / (_studio_name(Path(name).stem, set(), "upload") + suffix)
        try:
            if callable(source):
                with dest.open("wb") as out:
                    source(out)
            else:
                require(isinstance(source, str), "expected data_base64")
                try:
                    dest.write_bytes(base64.b64decode(source, validate=True))
                except ValueError as exc:
                    raise EditorError("invalid base64 payload") from exc
            with self.lock:
                status = self._load_path(dest, "upload:" + dest.name)
                previous, self.upload_folder = self.upload_folder, folder
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        if previous is not None:
            shutil.rmtree(previous, ignore_errors=True)
        return status

    def _with_document(self, path, data):
        """A document that imports a model: the model with its changes applied."""
        try:
            fields(data, "version import", "materials parts camera background light")
            name = data["import"]
            require(isinstance(name, str) and name and "\0" not in name, "invalid import path")
            file = (path.parent / name).resolve()
            home = ROOT if ROOT in path.parents else path.parent.resolve()
            require(home in file.parents and file.is_file(), "missing file: " + name)
            model, asset, sidecar = load_imported(file)
            for key, change in data.get("materials", {}).items():
                if key in model["materials"]:
                    model["materials"][key] = {**PRESETS.get(change.get("preset"), {}), **change}
                    model["materials"][key].pop("preset", None)
            for key in ("camera", "background", "light"):
                if key in data:
                    model[key] = data[key]
            if data.get("parts"):
                asset.note("parts added next to an imported model are drawn by the CLI, not by the editor")
        except (AttributeError, TypeError) as exc:
            raise EditorError(f"invalid Studio scene: {exc}") from exc
        return model, asset, sidecar

    def _load_path(self, path, scene_id):
        with self.lock:
            if path is None:
                data = author.study(scene_id[6:])
                kind, asset, sidecar = "studio", None, {}
            elif path.suffix.lower() == ".json":
                try:
                    data = read(path)
                except (ValueError, OSError) as exc:
                    raise EditorError(f"invalid Studio scene: {exc}") from exc
                kind, asset, sidecar = "studio", None, {}
                if isinstance(data, dict) and "import" in data:
                    kind = "import"
                    try:
                        data, asset, sidecar = self._with_document(path, data)
                    except EditorError:
                        raise
                    except (ValueError, OSError, KeyError, IndexError, struct.error) as exc:
                        raise EditorError(f"import failed: {exc}") from exc
            else:
                kind = "import"
                try:
                    data, asset, sidecar = load_imported(path)
                except EditorError:
                    raise
                except (ValueError, OSError, KeyError, IndexError, struct.error) as exc:
                    raise EditorError(f"import failed: {exc}") from exc
            previous = (self.kind, self.data, self.asset, getattr(self.session, "model", None), self.time)
            self.kind, self.asset = kind, asset
            self.session.model = None
            try:
                status = self._push(data, 0.0)
            except EditorError:
                self.kind, self.data, self.asset, self.session.model, self.time = previous[0], previous[1], previous[2], previous[3], previous[4]
                raise
            self.scene_id = scene_id
            self.sidecar = {k: dict(v) for k, v in sidecar.items()}
            self.undo_stack.clear()
            self.redo_stack.clear()
            self.drag_before = None
            self.mesh_cache.clear()
            return status

    # ---------------------------------------------------------- worker push
    def _push(self, data, t):
        """Apply a document to the live worker. Raises EditorError, leaves state intact."""
        require(self.alive(), "Studio worker is not running", 503)
        start = time.perf_counter_ns()
        try:
            if self.kind == "studio":
                status = self.session.update(data, t)
            else:
                status = self.session.adopt(ImportModel(data, self.asset), t, start)
        except EditorError:
            raise
        except BrokenPipeError as exc:
            raise EditorError("Studio worker terminated", 503) from exc
        except (ValueError, OverflowError, RecursionError, KeyError, TypeError) as exc:
            raise EditorError(str(exc)) from exc
        except OSError as exc:
            raise EditorError(f"worker error: {exc}", 503) from exc
        self.data, self.time = data, float(t)
        # Procedural mesh keys include the simulation tick. Keep the current
        # shapes (including shared static geometry), not the entire timeline.
        if self.mesh_cache and self.kind == "studio":
            live = {self._shape_id(node) for node in self.session.model.objects}
            for digest in self.mesh_cache.keys() - live:
                del self.mesh_cache[digest]
        self.counts[status["bvh"]] = self.counts.get(status["bvh"], 0) + 1
        self.last = dict(bvh=status["bvh"], native_ms=status["native_ms"], update_ms=status["update_ms"])
        self.version += 1
        return status

    def _snapshot(self):
        return (self.data, copy.deepcopy(self.sidecar), self.time)

    def _apply_snapshot(self, snap):
        data, sidecar, _ = snap
        # The timeline position is a view setting, not an undoable edit.
        status = self._push(data, self.time)
        self.sidecar = copy.deepcopy(sidecar)
        return status

    def _commit(self, label, data, sidecar=None, t=None):
        if self.transient:
            if self.drag_before is None:
                self.drag_before = self._snapshot()
            status = self._push(data, self.time if t is None else t)
            if sidecar is not None:
                self.sidecar = sidecar
            return dict(status, transient=True)
        before = self.drag_before or self._snapshot()
        self.drag_before = None
        status = self._push(data, self.time if t is None else t)
        if sidecar is not None:
            self.sidecar = sidecar
        self.undo_stack.append((label, before, self._snapshot()))
        del self.undo_stack[:-256]
        self.redo_stack.clear()
        return status

    def _cancel_drag(self):
        if self.drag_before is not None:
            before, self.drag_before = self.drag_before, None
            self._apply_snapshot(before)

    def undo(self):
        with self.lock:
            self._cancel_drag()
            require(self.undo_stack, "nothing to undo", 409)
            label, before, after = self.undo_stack[-1]
            status = self._apply_snapshot(before)
            self.undo_stack.pop()
            self.redo_stack.append((label, before, after))
            return dict(status, label=label)

    def redo(self):
        with self.lock:
            self._cancel_drag()
            require(self.redo_stack, "nothing to redo", 409)
            label, before, after = self.redo_stack[-1]
            status = self._apply_snapshot(after)
            self.redo_stack.pop()
            self.undo_stack.append((label, before, after))
            return dict(status, label=label)

    def set_time(self, t):
        with self.lock:
            require(type(t) in (int, float) and math.isfinite(t), "time must be a finite number")
            require(0 <= t <= 3600, "time out of range")
            return self._push(self.data, float(t))

    # ---------------------------------------------------------- edits
    def edit(self, body):
        with self.lock:
            require(isinstance(body, dict), "expected object")
            transient = body.get("transient", False)
            require(type(transient) is bool, "transient must be a boolean")
            target = body.get("target")
            self.transient = transient
            try:
                return self._dispatch_edit(target, body)
            finally:
                self.transient = False

    def _dispatch_edit(self, target, body):
            if target == "part":
                return self._edit_part(body)
            if target == "material":
                return self._edit_material(body)
            if target == "keyframe":
                return self._edit_keyframe(body)
            raise EditorError("target must be part, material or keyframe")

    def _part(self, key):
        require(isinstance(key, str) and key in self.data["parts"], f"unknown part: {key}", 404)
        return self.data["parts"][key]

    def _with_part(self, key, part):
        data = dict(self.data)
        parts = dict(data["parts"])
        parts[key] = part
        data["parts"] = parts
        return data

    def _edit_part(self, body):
        key = body.get("name")
        part = dict(self._part(key))
        transform = body.get("transform")
        require(isinstance(transform, dict) and transform, "expected transform with pos, rot or scale")
        require(set(transform) <= {"pos", "rot", "scale"}, "transform accepts pos, rot and scale")
        if "motion" in part and self.kind == "studio":
            require("scale" not in transform, "animated parts accept pos and rot keys only")
            return self._upsert_key(key, part, transform, self.time, label=f"Key {key} @ {self.time:.2f}s")
        if "pos" in transform:
            part["pos"] = [r5(c) for c in finite_vector(transform["pos"], label="pos")]
        if "rot" in transform:
            part["rot"] = [r5(c) for c in finite_vector(transform["rot"], low=-3600, high=3600, label="rot")]
        if "scale" in transform:
            # Scale factors are relative to the pose at drag start, so live
            # transient updates never compound.
            scale = finite_vector(transform["scale"], low=0.001, high=1000, label="scale")
            source = part
            if self.drag_before is not None and key in self.drag_before[0]["parts"]:
                source = self.drag_before[0]["parts"][key]
            if self.kind == "studio":
                base = dict(part)
                for k in ("size", "radius", "height", "tube"):
                    if k in source:
                        base[k] = source[k]
                self._scale_studio(key, base, scale)
                for k in ("size", "radius", "height", "tube"):
                    if k in base:
                        part[k] = base[k]
            else:
                old = source.get("scale", [1, 1, 1])
                part["scale"] = [r5(o * s) for o, s in zip(old, scale)]
        if self.kind == "studio" and "shape" not in part and "scale" in transform:
            raise EditorError("groups have no geometry to scale")
        changed = ",".join(sorted(transform))
        return self._commit(f"{changed} {key}", self._with_part(key, part))

    def _scale_studio(self, key, part, scale):
        shape = part.get("shape")
        require(shape in SCALABLE, f"scale is supported for {', '.join(sorted(SCALABLE))}; {key} is {shape or 'a group'}")
        sx, sy, sz = scale
        if shape == "box":
            part["size"] = [r5(max(0.01, min(FAR, a * b))) for a, b in zip(part["size"], scale)]
        elif shape == "cylinder":
            part["radius"] = r5(max(0.01, min(FAR, part["radius"] * (sx + sz) / 2)))
            part["height"] = r5(max(0.01, min(FAR, part["height"] * sy)))
        elif shape == "sphere":
            part["radius"] = r5(max(0.01, min(FAR, part["radius"] * (sx + sy + sz) / 3)))
        elif shape == "torus":
            k = (sx + sy + sz) / 3
            part["radius"] = r5(max(0.01, min(FAR, part["radius"] * k)))
            part["tube"] = r5(max(0.01, min(FAR, part["tube"] * k)))

    def _upsert_key(self, key, part, transform, t, label):
        require(self.kind == "studio", "keyframes need a Studio scene")
        t = round(float(t), 3)
        require(0 <= t <= 3600, "keyframe time out of range")
        motion = [dict(k) for k in part.get("motion", [])]
        if motion:
            data_nodes = getattr(self.session.model, "nodes", {})
            node = data_nodes.get(key) or data_nodes.get(key + "[0]")
            pose_pos = list(node.pos) if node else motion[0]["pos"]
            pose_rot = quat_to_euler_xyz(node.rot) if node else motion[0]["rot"]
        else:
            pose_pos = part.get("pos", [0, 0, 0])
            pose_rot = part.get("rot", [0, 0, 0])
        pos = [r5(c) for c in finite_vector(transform.get("pos", pose_pos), label="pos")]
        rot = [r5(c) for c in finite_vector(transform.get("rot", pose_rot), low=-3600, high=3600, label="rot")]
        if not motion:
            require("repeat" not in part, "repeated parts cannot be animated by Studio motion")
            base = dict(time=0, pos=list(part.get("pos", [0, 0, 0])), rot=list(part.get("rot", [0, 0, 0])))
            motion = [base]
            part.pop("pos", None)
            part.pop("rot", None)
            if t < 0.001:
                motion[0] = dict(time=0, pos=pos, rot=rot)
                motion.append(dict(time=DURATION, pos=pos, rot=rot))
        replaced = False
        for k in motion:
            if abs(k["time"] - t) < 0.0005:
                k["pos"], k["rot"] = pos, rot
                replaced = True
        if not replaced:
            motion.append(dict(time=t, pos=pos, rot=rot))
            motion.sort(key=lambda k: k["time"])
        motion = [dict(time=(0 if i == 0 else k["time"]), pos=k["pos"], rot=k["rot"]) for i, k in enumerate(motion)]
        part["motion"] = motion
        return self._commit(label, self._with_part(key, part))

    def _edit_keyframe(self, body):
        key = body.get("name")
        part = dict(self._part(key))
        t = body.get("time", self.time)
        require(type(t) in (int, float) and math.isfinite(t), "keyframe time must be a number")
        return self._upsert_key(key, part, {}, t, label=f"Key {key} @ {float(t):.2f}s")

    def _material_values(self, key):
        return self.session.model.materials[key]

    def _edit_material(self, body):
        key = body.get("name")
        require(isinstance(key, str) and key in self.data["materials"], f"unknown material: {key}", 404)
        if "preset" in body:
            preset = body["preset"]
            require(isinstance(preset, str) and preset in PRESETS, f"unknown preset: {preset}")
            data = dict(self.data)
            mats = dict(data["materials"])
            if self.kind == "studio":
                mats[key] = {"preset": preset}
            else:
                mats[key] = dict(PRESETS[preset])
            data["materials"] = mats
            side = copy.deepcopy(self.sidecar)
            side.pop(key, None)
            status = self._commit(f"preset {preset} on {key}", data, sidecar=side)
            return dict(status, cpu_applied=["preset"], gpu_only=[])
        values = body.get("openpbr")
        require(isinstance(values, dict) and values, "expected openpbr map")
        require(set(values) <= set(OPENPBR_FIELDS), f"unknown OpenPBR field: {sorted(set(values) - set(OPENPBR_FIELDS))}")
        mat = dict(self.data["materials"][key])
        if "preset" in mat:
            # Resolve the preset so later edits compose with explicit values.
            preset = PRESETS[mat.pop("preset")]
            mat = {**preset, **mat}
        side = copy.deepcopy(self.sidecar)
        entry = side.setdefault(key, {})
        cpu_applied, gpu_only = [], []
        for field, value in values.items():
            kind, cpu = OPENPBR_FIELDS[field]
            if kind == "color":
                mat["color"] = [r5(c) for c in finite_vector(value, 3, 0, 1, field)]
                cpu_applied.append(field)
                continue
            lo, hi = OPENPBR_RANGES[field]
            require(type(value) in (int, float) and math.isfinite(value) and lo <= value <= hi, f"{field}: expected number in [{lo}, {hi}]")
            value = r5(value)
            glass = mat.get("ior", 1) > 1
            if field == "transmission_weight":
                entry[field] = value
                if value >= 0.5:
                    if all(mat.get(k, 0) == 0 for k in ("metal", "rough", "coat", "grain", "anisotropy")):
                        mat["ior"] = r5(max(1.001, entry.get("specular_ior", 1.5)))
                        cpu_applied.append(field)
                    else:
                        gpu_only.append(field)
                else:
                    mat.pop("ior", None)
                    cpu_applied.append(field)
            elif field == "specular_ior":
                entry[field] = value
                if glass:
                    mat["ior"] = r5(max(1.001, value))
                    cpu_applied.append(field)
                else:
                    gpu_only.append(field)
            elif cpu:
                if glass and cpu in ("metal", "rough", "coat", "anisotropy") and value != 0:
                    raise EditorError(f"{key} is glass in the CPU worker; set transmission_weight below 0.5 before {field}")
                mat[cpu] = value
                cpu_applied.append(field)
            else:
                entry[field] = value
                gpu_only.append(field)
        data = dict(self.data)
        mats = dict(data["materials"])
        mats[key] = mat
        data["materials"] = mats
        label = "material " + key + " " + ",".join(sorted(values))
        status = self._commit(label, data, sidecar=side)
        return dict(status, cpu_applied=cpu_applied, gpu_only=gpu_only)

    # ---------------------------------------------------------- picking
    def _bounds(self):
        values = [round(float(v), 4) for v in self.session.request("bounds")]
        n = len(self.session.model.objects)
        require(len(values) == 6 * n, "incomplete bounds", 500)
        return [values[i * 6 : i * 6 + 6] for i in range(n)]

    @staticmethod
    def _shape_id(node):
        return hashlib.sha1(node.shape.encode()).hexdigest()[:16]

    def _mesh_blob(self, index):
        node = self.session.model.objects[index]
        digest = self._shape_id(node)
        if digest not in self.mesh_cache:
            blob = bytes(self.session.request(f"mesh {index}"))
            n, f, bounds, body = export.unpack(blob)
            self.mesh_cache[digest] = (n, f, bounds, bytes(body))
        return digest, self.mesh_cache[digest]

    def _world_mesh(self, index):
        _, (n, f, _, body) = self._mesh_blob(index)
        node = self.session.model.objects[index]
        p, q = self.session.model.world[node.name]
        scale = [1.0, 1.0, 1.0]
        if self.kind != "studio":
            scale = self.data["parts"][node.name].get("scale", [1, 1, 1])
        pts = struct.unpack_from(f"<{3 * n}f", body, 0)
        idx = struct.unpack_from(f"<{3 * f}I", body, 24 * n)
        verts = []
        for i in range(n):
            local = [pts[3 * i] * 1000.0 * scale[0], pts[3 * i + 1] * 1000.0 * scale[1], pts[3 * i + 2] * 1000.0 * scale[2]]
            r = rotate(q, local)
            verts.append((r[0] + p[0], r[1] + p[1], r[2] + p[2]))
        faces = [(idx[3 * i], idx[3 * i + 1], idx[3 * i + 2]) for i in range(f)]
        return verts, faces

    def pick(self, body):
        with self.lock:
            require(isinstance(body, dict), "expected object")
            u, v = body.get("u"), body.get("v")
            require(all(type(c) in (int, float) and 0 <= c <= 1 for c in (u, v)), "u and v must be in [0, 1]")
            camera = body.get("camera") or self._camera()
            require(isinstance(camera, dict), "camera must be an object")
            cam = dict(
                eye=finite_vector(camera.get("eye"), label="eye", low=-FAR, high=FAR),
                target=finite_vector(camera.get("target"), label="target", low=-FAR, high=FAR),
                fov=float(camera.get("fov", 30)),
                aspect=float(camera.get("aspect", 1.0)),
            )
            require(1 <= cam["fov"] <= 150 and 0.05 <= cam["aspect"] <= 20, "invalid fov or aspect")
            origin, direction = ray_from_camera(cam, u, v)
            if self.kind == "import":
                return self._pick_native(body, origin, direction)
            boxes = self._bounds()
            candidates = []
            for i, box in enumerate(boxes):
                pad = [box[0] - 0.01, box[1] - 0.01, box[2] - 0.01, box[3] + 0.01, box[4] + 0.01, box[5] + 0.01]
                t = ray_aabb(origin, direction, pad)
                if t is not None:
                    candidates.append((t, i))
            candidates.sort()
            best = None
            tested = 0
            for t_box, i in candidates:
                if best is not None and t_box > best[0]:
                    break
                verts, faces = self._world_mesh(i)
                tested += len(faces)
                t = ray_triangles(origin, direction, verts, faces)
                if t is not None and (best is None or t < best[0]):
                    best = (t, i)
            hint = body.get("instance_id")
            result = dict(
                ok=True,
                hit=best is not None,
                method="ray-aabb+mesh",
                aabb_candidates=len(candidates),
                triangles_tested=tested,
                worker_pid=self.pid,
            )
            if best is not None:
                t, i = best
                node = self.session.model.objects[i]
                result.update(
                    object_index=i,
                    instance_id=i + 1,
                    object=node.name,
                    part=self._part_of(node.name),
                    material=node.material,
                    distance_mm=r5(t),
                    point_mm=[r5(origin[k] + direction[k] * t) for k in range(3)],
                )
            if isinstance(hint, int) and hint >= 0:
                result["mrt_instance_id"] = hint
                result["mrt_agrees"] = (hint == result.get("instance_id", 0))
                result["method"] = "mrt-instance-id+ray-aabb+mesh"
            return result

    def _pick_native(self, body, origin, direction):
        """The worker's own ray, which costs the same for any number of triangles."""
        i, t = self.session.request(tokens(["ray", *origin, *direction]))
        i, t = int(i), float(t)
        result = dict(ok=True, hit=i >= 0, method="worker-ray", worker_pid=self.pid)
        if i >= 0:
            node = self.session.model.objects[i]
            result.update(
                object_index=i,
                instance_id=i + 1,
                object=node.name,
                part=node.name,
                material=node.material,
                distance_mm=r5(t),
                point_mm=[r5(origin[k] + direction[k] * t) for k in range(3)],
            )
        hint = body.get("instance_id")
        if isinstance(hint, int) and hint >= 0:
            result.update(
                mrt_instance_id=hint,
                mrt_agrees=hint == result.get("instance_id", 0),
                method="mrt-instance-id+worker-ray",
            )
        return result

    def _part_of(self, object_name):
        if self.kind != "studio":
            return object_name
        base = object_name.split("[", 1)[0]
        return base if base in self.data["parts"] else object_name

    def download(self, body):
        """Return the current native scene. Never accept an output path."""
        with self.lock:
            require(self.kind == "studio", "only native Studio scenes can be exported", 409)
            require(not (body.keys() - {"format", "camera", "version"}), "unexpected export option")
            require(body.get("version", self.version) == self.version, "scene changed; retry export", 409)
            fmt = body.get("format")
            require(fmt in ("json", "glb"), "choose json or glb")
            if fmt == "glb":
                try:
                    return export.glb(self.session.model, lambda i: self.session.request(f"mesh {i}"))
                except ValueError as exc:
                    raise EditorError(f"GLB export: {exc}") from exc
            data = self.data
            if "camera" in body:
                cam = body["camera"]
                require(isinstance(cam, dict) and type(cam.get("fov")) in (int, float), "invalid camera")
                view, _ = self._render_camera(dict(cam, aspect=1))
                data = dict(data, camera=dict(eye=view[:3], target=view[3:6], fov=view[9]))
            return (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()

    # ---------------------------------------------------------- rendering
    def _camera(self):
        cam = self.data["camera"]
        return dict(eye=list(cam["eye"]), target=list(cam["target"]), fov=cam["fov"], aspect=1.0)

    def _render_camera(self, camera):
        """Studio renders square frames. Cover a non-square viewport by widening fov."""
        base = self.session.model.camera  # eye3 target3 bg3 fov light
        if not camera:
            return list(base), 1.0
        require(isinstance(camera, dict), "expected camera")
        eye = finite_vector(camera.get("eye"), label="eye")
        target = finite_vector(camera.get("target"), label="target")
        try:
            eye = aim(eye, target)
        except ValueError as exc:
            raise EditorError(str(exc)) from exc
        fov = camera.get("fov", base[9])
        aspect = camera.get("aspect", 1.0)
        require(type(fov) in (int, float) and type(aspect) in (int, float)
                and 1 <= fov <= 150 and 0.05 <= aspect <= 20, "invalid fov or aspect")
        if aspect > 1:
            fov = math.degrees(2 * math.atan(math.tan(math.radians(fov) / 2) * aspect))
        fov = min(150.0, fov)
        return [*eye, *target, *base[6:9], fov, base[10]], aspect

    def preview(self, body):
        with self.lock:
            body = body or {}
            width = body.get("width", 512)
            require(type(width) is int and 32 <= width <= 1024, "width must be an integer in [32, 1024]")
            spp = body.get("spp", 1)
            require(type(spp) is int and 1 <= spp <= 16, "spp must be an integer in [1, 16]")
            camera, aspect = self._render_camera(body.get("camera"))
            start = time.perf_counter_ns()
            rgb = self.session.request(tokens(["pixels", width, spp, 0, 1, *camera, 0, 0, 0, 1, 0, 0]))
            render_ms = cli.elapsed(start)
            require(len(rgb) == width * width * 3, "incomplete pixels", 500)
            self.renders["preview"] += 1
            return dict(
                ok=True,
                backend="studio-fast-cpu",
                width=width,
                spp=spp,
                height=width,
                cover_aspect=aspect,
                fov_rendered=r5(camera[9]),
                png_base64=base64.b64encode(export.png(width, rgb)).decode(),
                render_ms=render_ms,
                worker_pid=self.pid,
                bvh=self.last["bvh"],
                scene_rebuilt=False,
                version=self.version,
            )

    def photoreal(self, body):
        with self.lock:
            body = body or {}
            width = body.get("width", 320)
            spp = body.get("spp", 8)
            require(type(width) is int and 64 <= width <= 1024, "width must be an integer in [64, 1024]")
            require(type(spp) is int and 1 <= spp <= 256, "spp must be an integer in [1, 256]")
            camera, aspect = self._render_camera(body.get("camera"))
            use_study = self.scene_id.startswith("study:") and "settings" not in body
            if use_study:
                from examples.create.studies import studio_lights

                bounds = self.session.stats["bounds_mm"]
                span = max(b - a for a, b in zip(bounds, bounds[3:]))
                settings_path = self.scene_id
                # Rotate the automatic softboxes and sweep with the orbit.
                # Explicit settings below stay fixed in world space.
                live = dict(self.data, camera=dict(eye=camera[:3], target=camera[3:6]))
                options = studio_lights(self.scene_id[6:], live, max(2, min(1200, span)))
            elif self.kind == "import" and "settings" not in body:
                # The file's own lights, or a sun and sky at the scale of the model.
                settings_path, options = "daylight", photo.daylight(self.asset)
            else:
                settings_path = body.get("settings", DEFAULT_PHOTO)
                options = read(self.resolve_settings(settings_path))
            if "hdri" in options:
                hdri = (ROOT / options["hdri"]).resolve()
                require(ROOT in hdri.parents and hdri.is_file(), "settings hdri must live in the repository")
                options = dict(options, hdri=str(hdri))
            if not use_study and "textures" in options:
                options = dict(options)
                options.pop("textures")
            bounces = body.get("bounces")
            if bounces is not None:
                require(type(bounces) is int and 1 <= bounces <= 32, "bounces must be in [1, 32]")
                options = dict(options, bounces=bounces)
            counts_before = dict(self.counts)
            try:
                result = self.session.frame(
                    dict(width=width, spp=spp, photo=options, device=body.get("device", "cpu")),
                    view=camera,
                )
            except ValueError as exc:
                raise EditorError(f"photoreal failed: {exc}") from exc
            png = result["png"]
            self.renders["photoreal"] += 1
            return dict(
                ok=True,
                backend="photoreal-" + result["device"],
                **{key: result[key] for key in (
                    "requested_device", "device", "adapter", "device_fallback"
                ) if key in result},
                width=width,
                height=width,
                spp=spp,
                bounces=options.get("bounces", 7),
                settings=settings_path,
                cover_aspect=aspect,
                png_base64=base64.b64encode(png).decode(),
                png_bytes=len(png),
                render_ms=result["render_ms"],
                worker_pid=self.pid,
                bvh=self.last["bvh"],
                scene_rebuilt=self.counts != counts_before,
                update_counts=dict(self.counts),
                version=self.version,
            )

    def resolve_settings(self, raw):
        require(isinstance(raw, str) and raw.endswith(".json"), "settings must be a .json path")
        require(".." not in Path(raw).parts and not raw.startswith("/"), "path traversal is not allowed")
        path = (ROOT / raw).resolve()
        require(ROOT in path.parents and path.is_file(), "settings not found", 404)
        return path

    # ---------------------------------------------------------- state
    def mesh_payload(self, keys):
        with self.lock:
            wanted = set(keys)
            out = {}
            for i, node in enumerate(self.session.model.objects):
                digest = self._shape_id(node)
                if digest in wanted and digest not in out:
                    _, (n, f, bounds, body) = self._mesh_blob(i)
                    out[digest] = dict(
                        vertices=n,
                        triangles=f,
                        unit_mm=1000.0,
                        bounds=[r5(b) for b in bounds],
                        positions=base64.b64encode(body[: 12 * n]).decode(),
                        normals=base64.b64encode(body[12 * n : 24 * n]).decode(),
                        indices=base64.b64encode(body[24 * n :]).decode(),
                    )
            return dict(ok=True, meshes=out)

    def openpbr(self, key):
        vals = self.session.model.materials[key]
        r, g, b, metal, rough, ior, grain, coat, aniso = vals
        side = self.sidecar.get(key, {})
        glass = ior > 1
        record = dict(
            base_color=[r5(r), r5(g), r5(b)],
            metalness=r5(metal),
            specular_roughness=r5(rough),
            specular_ior=r5(ior if glass else side.get("specular_ior", 1.5)),
            specular_anisotropy=r5(aniso),
            coat_weight=r5(coat),
            transmission_weight=r5(1.0 if glass else side.get("transmission_weight", 0.0)),
            legacy_grain=r5(grain),
        )
        for k, default in SIDECAR_DEFAULTS.items():
            record[k] = r5(side.get(k, default))
        source = self.data["materials"].get(key, {})
        record["preset"] = source.get("preset") if isinstance(source, dict) else None
        record["cpu_glass"] = glass
        return record

    def state(self):
        with self.lock:
            model = self.session.model
            boxes = self._bounds()
            objects = []
            part_instances = {}
            for i, node in enumerate(model.objects):
                p, q = model.world[node.name]
                part = self._part_of(node.name)
                part_instances.setdefault(part, []).append(i)
                scale = [1.0, 1.0, 1.0]
                if self.kind != "studio":
                    scale = self.data["parts"][node.name].get("scale", [1, 1, 1])
                objects.append(
                    dict(
                        i=i,
                        id=i + 1,
                        name=node.name,
                        part=part,
                        material=node.material,
                        shape=self._shape_id(node),
                        pos=[r5(c) for c in p],
                        quat=[r5(c) for c in q],
                        scale=scale,
                        aabb=boxes[i],
                    )
                )
            parts = {}
            for key, part in self.data["parts"].items():
                parent = part.get("parent")
                parent_q = [0, 0, 0, 1]
                if parent and parent in model.world:
                    parent_q = [r5(c) for c in model.world[parent][1]]
                insts = part_instances.get(key, [])
                world_pos = None
                if key in model.world:
                    world_pos = [r5(c) for c in model.world[key][0]]
                elif insts:
                    world_pos = objects[insts[0]]["pos"]
                motion = part.get("motion") or []
                if motion and key in model.nodes:
                    node = model.nodes[key]
                    pos_now, rot_now = [r5(c) for c in node.pos], [r5(c) for c in quat_to_euler_xyz(node.rot)]
                else:
                    pos_now, rot_now = part.get("pos", [0, 0, 0]), part.get("rot", [0, 0, 0])
                shape = part.get("shape") if self.kind == "studio" else "mesh"
                parts[key] = dict(
                    parent=parent if self.kind == "studio" else None,
                    shape=shape,
                    material=part.get("material"),
                    pos=pos_now,
                    rot=rot_now,
                    scale=part.get("scale", [1, 1, 1]),
                    scalable=(shape in SCALABLE) if self.kind == "studio" else True,
                    repeat=part.get("repeat", {}).get("count", 1) if isinstance(part.get("repeat"), dict) else 1,
                    mirror=part.get("mirror"),
                    instances=insts,
                    world_pos=world_pos,
                    parent_world_quat=parent_q,
                    keys=[k["time"] for k in motion],
                    animated=bool(motion) or shape in ("cloth", "liquid"),
                )
            cam = self.data["camera"]
            return dict(
                ok=True,
                version=self.version,
                scene=dict(id=self.scene_id, kind=self.kind, **({"import": dict(self.sidecar["__import__"], notes=self.session.stats.get("notes", []))} if self.kind == "import" else {})),
                scenes=self.scenes(),
                worker=dict(pid=self.pid, alive=self.alive(), binary=str(self.binary.relative_to(ROOT)) if ROOT in self.binary.parents else str(self.binary)),
                bvh=dict(mode=self.last["bvh"], native_ms=self.last["native_ms"], update_ms=self.last["update_ms"], counts=dict(self.counts)),
                worker_pid=self.pid,
                stats=dict(model_stats(self.session.stats), cached_meshes=len(self.mesh_cache)),
                time=self.time,
                duration=DURATION,
                undo=dict(count=len(self.undo_stack), label=self.undo_stack[-1][0] if self.undo_stack else None),
                redo=dict(count=len(self.redo_stack), label=self.redo_stack[-1][0] if self.redo_stack else None),
                camera=dict(eye=list(cam["eye"]), target=list(cam["target"]), fov=cam["fov"]),
                background=list(self.data.get("background", DEFAULT_BG)),
                light=self.data.get("light", 0),
                parts=parts,
                objects=objects,
                materials={k: self.openpbr(k) for k in model.materials},
                openpbr_fields={k: dict(kind=v[0], cpu=v[1], range=OPENPBR_RANGES.get(k)) for k, v in OPENPBR_FIELDS.items()},
                presets=sorted(PRESETS),
                renders=dict(self.renders),
            )


def model_stats(stats):
    return dict(
        parts=stats.get("parts"),
        materials=stats.get("materials"),
        triangles=stats.get("triangles"),
        shapes=stats.get("shapes"),
        bounds_mm=stats.get("bounds_mm"),
    )

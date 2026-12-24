"""Scene schema, local transforms and instancing. All user lengths are mm."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

ZERO = [0, 0, 0]
# Room for any document that fits in memory; not a budget for the scene.
LIMIT = 1 << 30
# Ten kilometres either way, in mm. Beyond it, positions lose their accuracy.
FAR = 10_000_000


def require(condition, why):
    if not condition:
        raise ValueError(why)


def parse(text, limit=LIMIT):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"duplicate key: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError("non-finite number: " + value)

    require(len(text) <= limit, f"input exceeds {limit >> 20} MiB")
    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def read(path):
    with Path(path).open("rb") as stream:
        return parse(stream.read(LIMIT + 1))


PRESETS = read(Path(__file__).with_name("presets.json"))


def fields(data, required, optional=""):
    require(isinstance(data, dict), "expected object")
    missing = set(required.split()) - data.keys()
    extra = data.keys() - set((required + " " + optional).split())
    require(not missing, f"missing: {sorted(missing)}")
    require(not extra, f"unknown: {sorted(extra)}")


def number(value, low=-FAR, high=FAR):
    require(
        type(value) in (int, float) and low <= value <= high,
        f"expected number in [{low}, {high}]",
    )
    return value


def count(value, low=1, high=1 << 20):
    require(type(value) is int, "expected integer")
    return number(value, low, high)


def vector(value, n=3, low=-FAR, high=FAR):
    require(
        isinstance(value, list) and len(value) == n, f"expected vector of length {n}"
    )
    return [number(x, low, high) for x in value]


def name(key):
    require(
        isinstance(key, str) and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,63}", key),
        "invalid name",
    )
    return key


def tokens(args):
    return " ".join(map(str, args))


def plus(a, b):
    return [x + y for x, y in zip(a, b)]


def times(a, k):
    return [x * k for x in a]


def mul(a, b):
    x, y, z, w = a
    i, j, k, r = b
    return [
        w * i + x * r + y * k - z * j,
        w * j - x * k + y * r + z * i,
        w * k + x * j - y * i + z * r,
        w * r - x * i - y * j - z * k,
    ]


def rotation(angles):
    result = [0, 0, 0, 1]
    for i, v in enumerate(angles):
        a = math.radians(v) / 2
        q = [0, 0, 0, math.cos(a)]
        q[i] = math.sin(a)
        result = mul(q, result)
    return result


def rotate(q, p):
    return mul(mul(q, [*p, 0]), [-q[0], -q[1], -q[2], q[3]])[:3]


def aim(eye, target):
    """An eye that can see the target with a horizon."""
    require(math.dist(eye, target) > 0.01, "the camera is at its own target")
    if math.hypot(eye[0] - target[0], eye[2] - target[2]) > 0.01:
        return eye
    # Straight up or down has no horizon. Lean a hair, with north on top.
    return [eye[0], eye[1], target[2] + max(0.02, 1e-4 * abs(eye[1] - target[1]))]


def track(data):
    require(
        isinstance(data, list) and len(data) >= 2, "expected two or more keyframes"
    )
    keys = []
    for frame in data:
        fields(frame, "time pos rot")
        t = number(frame["time"], 0, 3600)
        require(
            t == 0 if not keys else t - keys[-1][0] >= 0.001, "invalid keyframe times"
        )
        keys.append((t, vector(frame["pos"]), rotation(vector(frame["rot"]))))
    return keys


def sample(keys, time):
    for (a, p, q), (b, u, v) in zip(keys, keys[1:]):
        if time <= b:
            t = (time - a) / (b - a)
            cosine = sum(x * y for x, y in zip(q, v))
            if cosine < 0:
                v = times(v, -1)
            angle = math.acos(min(1, abs(cosine)))
            if angle < 1e-7:
                rot = q
            else:
                rot = times(
                    plus(
                        times(q, math.sin(angle * (1 - t))),
                        times(v, math.sin(angle * t)),
                    ),
                    1 / math.sin(angle),
                )
            return plus(times(p, 1 - t), times(u, t)), rot
    return keys[-1][1:]


def scene_file(name, folder, previous):
    """The model a document imports, read again only when it changes on disk."""
    import imported

    require(folder is not None, "this session cannot read model files")
    require(isinstance(name, str) and name and "\0" not in name, "invalid import path")
    file = Path(folder) / name
    require(file.suffix.lower() in imported.SUFFIXES, "import needs a .glb, .gltf or .obj file")
    require(file.is_file(), "missing file: " + name)
    state = str(file.resolve()), imported.stamp(file)
    old = getattr(previous, "imported", None)
    if old is not None and old.state == state:
        return old
    scene = imported.load(file)
    scene.state = state
    return scene


# Each record has a fixed field order for the native worker.
SHAPES = {
    "box": ("size", "corner bevel", 6),
    "cylinder": ("radius height", "bevel", 48),
    "sphere": ("radius", "", 32),
    "torus": ("radius tube", "steps", 48),
    "plate": ("columns rows pitch height radius", "", 16),
    "loft": ("profile", "", 48),
    "lathe": ("profile", "closed smooth", 48),
    "sweep": ("radius path", "smooth", 16),
    "extrude": ("height outline", "", 0),
}


def primitive(obj):
    kind = name(obj["shape"])
    require(kind in SHAPES, "unknown primitive: " + kind)
    required, optional, sides = SHAPES[kind]
    fields(
        obj,
        "shape material " + required,
        "parent pos rot repeat motion " + optional + (" sides" if sides else ""),
    )
    if sides and obj.get("smooth") is True:
        sides = 32 if kind == "sweep" else 128
    if sides:
        sides = count(obj.get("sides", sides), 1, 64 if kind == "box" else 4096)
    args = [kind, sides]
    for key in (required + " " + optional).split():
        value = obj.get(key, 12 if key == "steps" else 0)
        if key in ("closed", "smooth"):
            require(type(obj.get(key, False)) is bool, "expected boolean: " + key)
            args.append(int(value))
        elif key in ("columns", "rows", "steps"):
            args.append(count(value))
        elif key == "size":
            args.extend(vector(value, 3, 0.01))
        elif key in ("profile", "path", "outline"):
            require(
                isinstance(value, list) and len(value) >= 2, "invalid " + key
            )
            args.append(len(value))
            for point in value:
                p = vector(point, 5 if kind == "loft" else (3 if key == "path" else 2))
                if key == "outline":
                    p.insert(1, 0)
                args.extend(p)
        else:
            args.append(number(value, 0 if key in ("corner", "bevel") else 0.01))
    return tokens(args)


@dataclass
class Node:
    name: str
    parent: str
    pos: list
    rot: list
    keys: list
    shape: str
    material: str


class Model:
    def __init__(self, data, time, previous, request, folder=None):
        """`folder` resolves "import"; without one, a document names no files."""
        self.imported = None
        if isinstance(data, dict) and "import" in data:
            fields(data, "version import", "materials parts camera background light")
            self.imported = scene_file(data["import"], folder, previous)
            if not {"materials", "parts", "camera"} <= data.keys():
                data = {"materials": {}, "parts": {}, "camera": self.imported.view(), **data}
        fields(data, "version materials parts camera", "background light import")
        count(data["version"], 1, 1)
        self.data = data
        self.serialized = (
            previous.serialized
            if previous and previous.data is data
            else (
                json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"
            ).encode()
        )
        camera = data["camera"]
        fields(camera, "eye target fov")
        eye = vector(camera["eye"])
        target = vector(camera["target"])
        eye = aim(eye, target)
        self.camera = [
            *eye,
            *target,
            *vector(data.get("background", [0.15, 0.16, 0.17]), 3, 0, 1),
            number(camera["fov"], 1, 150),
            number(data.get("light", 0), -360, 360),
        ]
        palette = data["materials"]
        require(
            isinstance(palette, dict) and (palette or self.imported),
            "expected one or more materials",
        )
        self.materials = {}
        for key, m in palette.items():
            if isinstance(m, dict) and "preset" in m:
                preset = name(m["preset"])
                require(preset in PRESETS, "unknown material preset: " + preset)
                m = {**PRESETS[preset], **m}
                del m["preset"]
            fields(m, "color metal rough", "ior grain coat anisotropy")
            color = vector(m["color"], 3, 0, 1)
            metal = number(m["metal"], 0, 1)
            rough = number(m["rough"], 0, 1)
            ior = number(m.get("ior", 1), 1, 2.5)
            grain = number(m.get("grain", 0), 0, 1)
            coat = number(m.get("coat", 0), 0, 1)
            anisotropy = number(m.get("anisotropy", 0), 0, 1)
            require(
                ior == 1
                or (
                    ior >= 1.001 and metal == grain == rough == coat == anisotropy == 0
                ),
                "glass needs zero metal, grain, roughness, coat and anisotropy",
            )
            self.materials[name(key)] = [
                *color,
                metal,
                rough,
                ior,
                grain,
                coat,
                anisotropy,
            ]
        parts = data["parts"]
        require(
            isinstance(parts, dict) and (parts or self.imported),
            "expected one or more nodes",
        )
        # Edits copy only the path being changed. Identity (not equality,
        # where True == 1) permits reuse of validated immutable local nodes.
        self.nodes = {}
        self.objects = []
        self.groups = {}
        self.holes = 0
        self.time = number(time, 0, 3600)
        # Repeated instances share one local shape; moving a parent costs no
        # extra solve. Long simulations run, and say so.
        work = 0
        self.notes = self.imported.report() if self.imported else []
        for key, obj in parts.items():
            name(key)
            try:
                if (
                    previous
                    and previous.data["parts"].get(key) is obj
                    and key in previous.groups
                    and (
                        previous.time == time
                        or ("motion" not in obj and obj.get("shape") not in ("cloth", "liquid"))
                    )
                ):
                    group = previous.groups[key]
                else:
                    group = self.expand(key, obj, time, request)
                if obj.get("shape") in ("sculpt", "hull", "inflate", "cloth", "liquid"):
                    from procedural import workload

                    work += workload(obj, time)
                self.groups[key] = group
                for node in group:
                    self.nodes[node.name] = node
                    if node.shape:
                        require(
                            node.material in self.materials,
                            "missing material " + node.material,
                        )
                        self.objects.append(node)
                    if obj.get("shape") == "plate":
                        self.holes += obj["columns"] * obj["rows"]
            except ValueError as error:
                raise ValueError(f"{key}: {error}") from error
        if work > 200_000_000:
            self.notes.append("long simulation or fine sculpt: this scene takes a while to build")
        require(self.objects or self.imported, "no solids")
        # Imported materials follow the ones of the document, which win by name.
        if self.imported:
            for key, look in self.imported.looks.items():
                self.materials.setdefault(key, look.row())
        self.world = {}
        self.depth = {}
        for key in self.nodes:
            self.resolve(key, 0)
        self.rows = {}
        indexes = {key: i for i, key in enumerate(self.materials)}
        for node in self.objects:
            p, q = self.world[node.name]
            slot = indexes[node.material]
            prior = previous.rows.get(node.name) if previous else None
            if (
                prior
                and prior[0] is node
                and prior[1] == slot
                and previous.world[node.name] == (p, q)
            ):
                self.rows[node.name] = prior
            else:
                axes = [rotate(q, v) for v in ([1, 0, 0], [0, 1, 0], [0, 0, 1])]
                row = tokens([slot, *p, *axes[0], *axes[1], *axes[2]])
                self.rows[node.name] = (node, slot, row)

    def expand(self, key, obj, time, request):
        require(isinstance(obj, dict), "expected part")
        mirror = obj.get("mirror")
        if "mirror" in obj:
            require(
                mirror in ("x", "y", "z") and "shape" in obj and "motion" not in obj,
                "mirror requires a static solid and axis x, y or z",
            )
            obj = obj.copy()
            del obj["mirror"]
        parent = name(obj["parent"]) if "parent" in obj else None
        pos = vector(obj.get("pos", ZERO))
        rot = rotation(vector(obj.get("rot", ZERO)))
        keys = []
        if "motion" in obj:
            require(
                not ({"repeat", "pos", "rot"} & obj.keys()),
                "motion replaces pos, rot and repeat",
            )
            keys = track(obj["motion"])
            pos, rot = sample(keys, time)
        shape = material = None
        if "shape" in obj:
            if obj["shape"] in ("sculpt", "hull", "inflate", "cloth", "liquid"):
                from procedural import record

                shape = record(obj, time)
            elif obj["shape"] == "boolean":
                from csg import construct

                shape = construct(obj, request)
            else:
                shape = primitive(obj)
            material = name(obj["material"])
        else:
            fields(obj, "", "parent pos rot motion")
        repeat = obj.get("repeat", {"count": 1})
        fields(repeat, "count", "step spin")
        n = count(repeat["count"])
        if "repeat" in obj:
            require(n >= 2 and ("step" in repeat or "spin" in repeat), "invalid repeat")
        group = []
        step = vector(repeat.get("step", ZERO))
        spin = vector(repeat.get("spin", ZERO))
        if mirror:
            axis = "xyz".index(mirror)
            reflected = f"mirror {axis} " + shape
        for i in range(n):
            turn = rotation(times(spin, i))
            p = plus(rotate(turn, pos), times(step, i))
            node = Node(
                key if n == 1 else f"{key}[{i}]",
                parent,
                p,
                mul(turn, rot),
                keys,
                shape,
                material,
            )
            group.append(node)
            if mirror:
                # F * R * F is a proper rotation; the mesh contributes the
                # second reflection. No negative scale or reversed GLB faces.
                position = p.copy()
                position[axis] *= -1
                q = [v if j == axis or j == 3 else -v for j, v in enumerate(node.rot)]
                group.append(
                    Node(
                        node.name + "[mirror]",
                        parent,
                        position,
                        q,
                        [],
                        reflected,
                        material,
                    )
                )
        return group

    def names(self):
        """Material of every drawn part, in the order the worker numbers them."""
        names = {node.name: node.material for node in self.objects}
        for key, _, look, *_ in self.imported.instances if self.imported else ():
            # A part of the document may already use the name.
            while key in names:
                key += "_"
            names[key] = look
        return names

    def resolve(self, key, depth):
        require(
            depth <= 64 and key in self.nodes,
            "cycle, excessive depth or unknown parent: " + key,
        )
        if key not in self.world:
            node = self.nodes[key]
            p, q = node.pos, node.rot
            if node.parent:
                origin, basis = self.resolve(node.parent, depth + 1)
                p, q = plus(origin, rotate(basis, p)), mul(basis, q)
            self.depth[key] = 1 + self.depth[node.parent] if node.parent else 0
            require(self.depth[key] <= 64, "excessive depth")
            self.world[key] = p, q
        return self.world[key]

    def command(self):
        # Send each shape once; later parts refer to it by order of appearance.
        shapes, rows = {}, []
        for node, _, row in self.rows.values():
            index = shapes.get(node.shape)
            if index is None:
                shapes[node.shape] = len(shapes)
                rows.append(f"{row} {node.shape};")
            else:
                rows.append(f"{row} @{index};")
        tail = []
        if self.imported:
            slot = {key: i for i, key in enumerate(self.materials)}
            rows.extend(self.imported.rows(len(shapes), slot))
            own = self.data["materials"]
            tail = self.imported.tail({k: i for k, i in slot.items() if k not in own})
        return " ".join(
            [
                "update",
                str(len(self.materials)),
                *(tokens(m) for m in self.materials.values()),
                str(len(rows)),
                *rows,
                *tail,
            ]
        )

"""Whole scenes from glTF, GLB and OBJ files, rendered as they are.

The front end reads structure only: nodes, materials and where each buffer and
image sits in the file. The native worker reads vertices and texels itself, so
a model with millions of triangles loads in about the time its file is read.
Anything a file contains that Prisma cannot draw is left out and reported in
`notes`; it never stops the rest of the scene.
"""

import base64
import json
import math
import os
import re
import struct
import tempfile
from array import array
from pathlib import Path
from urllib.parse import unquote

from model import require

COMPONENTS = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1)), (0, 0, 0)  # columns, translation
SUFFIXES = (".glb", ".gltf", ".obj")


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def unit(a, fallback=(0, 0, -1)):
    n = math.sqrt(dot(a, a))
    return tuple(x / n for x in a) if n > 1e-12 else fallback


def apply(m, p):
    (x, y, z), t = m
    return tuple(x[k] * p[0] + y[k] * p[1] + z[k] * p[2] + t[k] for k in range(3))


def compose(a, b):
    """The transform that applies b first and then a."""
    axes = a[0], (0, 0, 0)
    return tuple(apply(axes, column) for column in b[0]), apply(a, b[1])


def placement(t, q, s):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1
    x, y, z, w = x / n, y / n, z / n, w / n
    columns = (
        (1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)),
        (2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)),
        (2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)),
    )
    return tuple(tuple(c * k for c in column) for column, k in zip(columns, s)), tuple(t)


def determinant(axes):
    return dot(axes[0], cross(axes[1], axes[2]))


class Look:
    """One material: the Ink row of the worker and what textures add to it."""

    def __init__(self, color=(0.8, 0.8, 0.8), metal=0.0, rough=0.5):
        self.color, self.metal, self.rough = list(color), metal, rough
        self.ior, self.coat, self.anisotropy = 1, 0, 0
        self.emission = [0, 0, 0]
        self.alpha, self.cutoff, self.opacity, self.bump = 0, 0.5, 1, 1
        self.maps = [None, None, None, None]  # colour, roughness + metal, normal, glow

    def row(self):
        def unit_range(x):
            return min(1, max(0, float(x)))

        glass = self.ior > 1
        return [
            *map(unit_range, self.color),
            0 if glass else unit_range(self.metal),
            0 if glass else unit_range(self.rough),
            min(2.5, max(1.001, self.ior)) if glass else 1,
            0,
            0 if glass else unit_range(self.coat),
            0 if glass else unit_range(self.anisotropy),
        ]

    def skin(self):
        yield from (*self.emission, self.alpha, self.cutoff, self.opacity, self.bump)
        for entry in self.maps:
            if entry is None:
                yield -1
            else:
                image, wrap, matrix = entry
                yield from (image, *wrap, *matrix)


class Imported:
    def __init__(self, path):
        self.path = Path(path)
        self.looks = {}  # name -> Look
        self.known = {}  # worker text of a shape -> its number
        self.instances = []  # (name, shape index, material name, position mm, axes)
        self.images = []  # (path hex, offset, size, stamp)
        self.lamps = []
        self.notes = {}
        self.camera = None
        self.lo, self.hi = [math.inf] * 3, [-math.inf] * 3
        self.scratch = None
        self.names = {}

    def note(self, text):
        self.notes[text] = self.notes.get(text, 0) + 1

    def report(self):
        return [text if n == 1 else f"{text} (x{n})" for text, n in self.notes.items()]

    def unique(self, name, fallback, kind="part"):
        """Valid in a scene document, so a recipe can refer to it."""
        base = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name or "")).strip("_")[:52] or fallback
        if not base[0].isalpha():
            base = "m_" + base
        n = self.names.get((kind, base), 0)
        self.names[kind, base] = n + 1
        if not n:
            return base
        return self.unique(f"{base}_{n}", fallback, kind)

    def store(self, data):
        """Bytes the file has in another form, kept while the scene is in use."""
        if self.scratch is None:
            self.scratch = tempfile.TemporaryDirectory(prefix="prisma-import-")
        file = Path(self.scratch.name) / f"{len(os.listdir(self.scratch.name))}.bin"
        with file.open("wb") as out:
            out.write(data)
        return file

    def shape(self, text):
        """Number of a shape. Meshes that share their buffers are one shape."""
        return self.known.setdefault(text, len(self.known))

    def cover(self, lo, hi, m):
        """Grow the bounds by a transformed box. Metres in, metres out."""
        (x, y, z), t = m
        a, b, c = [(p + q) / 2 for p, q in zip(lo, hi)]
        u, v, w = [(q - p) / 2 for p, q in zip(lo, hi)]
        for k in range(3):
            middle = x[k] * a + y[k] * b + z[k] * c + t[k]
            reach = abs(x[k] * u) + abs(y[k] * v) + abs(z[k] * w)
            if math.isfinite(middle) and math.isfinite(reach):
                self.lo[k] = min(self.lo[k], middle - reach)
                self.hi[k] = max(self.hi[k], middle + reach)

    def place(self, name, shape, look, m, scale):
        """`scale` is what the worker already applied to the vertices."""
        axes = [c * 1000 / scale for column in m[0] for c in column]
        self.instances.append((name, shape, look, [x * 1000 for x in m[1]], axes))

    def frame(self):
        """A three-quarter view of everything, used when the file has no camera."""
        center = [(a + b) / 2 for a, b in zip(self.lo, self.hi)]
        radius = max(0.001, math.dist(self.lo, self.hi) / 2)
        away = unit((0.55, 0.36, 0.76))
        distance = radius / math.sin(math.radians(16)) * 0.98
        return dict(
            eye=[(c + a * distance) * 1000 for c, a in zip(center, away)],
            target=[c * 1000 for c in center],
            fov=32,
        )

    def view(self):
        return self.camera or self.frame()

    def finish(self):
        if not self.instances:
            raise ValueError(f"nothing to draw in {self.path.name}: " + "; ".join(self.report()))
        return self

    def rows(self, first_shape, slot, instances=None):
        """Worker rows. A shape is sent once and then referred to by number."""
        texts, sent, drawn = list(self.known), {}, 0
        for _, shape, look, pos, axes in self.instances if instances is None else instances:
            # The worker numbers shapes as they arrive.
            text = f"@{first_shape + sent.setdefault(shape, len(sent))}"
            if len(sent) > drawn:
                drawn, text = len(sent), texts[shape]
            yield " ".join(map(repr, [slot[look], *pos, *axes])) + f" {text};"

    def tail(self, slot):
        """Images, texture use and lamps, after the rows."""
        yield f"skins {len(self.images)}"
        for image in self.images:
            yield " ".join(map(str, image))
        used = [(slot[name], look) for name, look in self.looks.items() if name in slot]
        yield str(len(used))
        for index, look in used:
            yield " ".join(map(repr, [index, *look.skin()]))
        yield str(len(self.lamps))
        for lamp in self.lamps:
            yield " ".join(map(repr, lamp))


def stamp(path):
    info = os.stat(path)
    return info.st_mtime_ns


def hexed(path):
    return os.fsencode(os.path.abspath(path)).hex()


def sibling(base, uri):
    """A file the model refers to, next to it or in a folder below."""
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]+:", uri):
        raise ValueError("only local files can be used: " + uri[:80])
    name = unquote(uri).replace("\\", "/")
    root = base.resolve()
    file = (root / name).resolve()
    if not file.is_relative_to(root) or not file.is_file():
        # Exports often keep the author's absolute path. Try the bare name.
        file = (root / Path(name).name).resolve()
    if not file.is_relative_to(root) or not file.is_file():
        raise ValueError("missing file: " + uri[:120])
    return file


class Gltf:
    def __init__(self, path):
        self.out = Imported(path)
        self.path = Path(path)
        with self.path.open("rb") as stream:
            head = stream.read(12)
            if head[:4] == b"glTF":
                version, size = struct.unpack("<II", head[4:])
                require(version == 2, "expected glTF 2.0")
                n, kind = struct.unpack("<II", stream.read(8))
                require(kind == 0x4E4F534A, "damaged GLB")
                text = stream.read(n)
                self.binary = None
                tail = stream.read(8)
                if len(tail) == 8:
                    n, kind = struct.unpack("<II", tail)
                    if kind == 0x004E4942:
                        self.binary = stream.tell(), n
            else:
                stream.seek(0)
                text, self.binary = stream.read(), None
        try:
            self.doc = json.loads(text)
        except ValueError as error:
            raise ValueError(f"damaged glTF: {error}") from error
        require(isinstance(self.doc, dict), "damaged glTF")
        self.buffers = {}
        self.views = {}
        self.primitives = {}
        self.images = {}
        self.looks = {}
        self.payloads = {}

    def list(self, key):
        value = self.doc.get(key, [])
        return value if isinstance(value, list) else []

    # Buffers -------------------------------------------------------------

    def buffer(self, i):
        if i not in self.buffers:
            uri = self.list("buffers")[i].get("uri")
            if uri is None:
                require(i == 0 and self.binary, "missing binary data")
                self.buffers[i] = self.path, *self.binary
            elif uri.startswith("data:"):
                file = self.out.store(base64.b64decode(uri.partition(",")[2] + "=="))
                self.buffers[i] = file, 0, file.stat().st_size
            else:
                file = sibling(self.path.parent, uri)
                self.buffers[i] = file, 0, file.stat().st_size
        return self.buffers[i]

    def view(self, i):
        """(file, offset, length, stride) of a buffer view."""
        if i not in self.views:
            v = self.list("bufferViews")[i]
            packed = v.get("extensions", {}).get("EXT_meshopt_compression")
            require(not packed, "meshopt-compressed geometry")
            file, start, size = self.buffer(v["buffer"])
            offset, length = v.get("byteOffset", 0), v["byteLength"]
            require(0 <= offset and 0 <= length and offset + length <= size, "damaged buffer view")
            self.views[i] = file, start + offset, length, v.get("byteStride", 0)
        return self.views[i]

    def layout(self, i):
        """(file, offset, stride, type, normalized, count, width), or None."""
        a = self.list("accessors")[i]
        if "sparse" in a or "bufferView" not in a:
            return None
        file, offset, length, stride = self.view(a["bufferView"])
        kind, width, n = a["componentType"], WIDTHS[a["type"]], a["count"]
        row = width * struct.calcsize(COMPONENTS[kind])
        stride = stride or row
        start = a.get("byteOffset", 0)
        require(n > 0 and start + stride * (n - 1) + row <= length, "damaged accessor")
        return file, offset + start, stride, kind, bool(a.get("normalized")), n, width

    def numbers(self, i, raw=False):
        """Accessor values in Python, for the few that need arithmetic here."""
        a = self.list("accessors")[i]
        kind, width, n = a["componentType"], WIDTHS[a["type"]], a["count"]
        code = COMPONENTS[kind]
        if "bufferView" in a:
            layout = self.layout(i) if "sparse" not in a else None
            if layout is None:
                plain = dict(a)
                plain.pop("sparse")
                self.doc["accessors"].append(plain)
                layout = self.layout(len(self.doc["accessors"]) - 1)
                self.doc["accessors"].pop()
            values = self.unpack(layout[0], layout[1], layout[2], code, n, width)
        else:
            values = array(code, bytes(n * width * struct.calcsize(code)))
        if "sparse" in a:
            sparse = a["sparse"]
            where, what = sparse["indices"], sparse["values"]
            file, offset, _, _ = self.view(where["bufferView"])
            rows = self.unpack(
                file, offset + where.get("byteOffset", 0), 0,
                COMPONENTS[where["componentType"]], sparse["count"], 1,
            )
            file, offset, _, _ = self.view(what["bufferView"])
            fresh = self.unpack(
                file, offset + what.get("byteOffset", 0), 0, code, sparse["count"], width
            )
            for j, row in enumerate(rows):
                require(row < n, "damaged sparse accessor")
                values[row * width : (row + 1) * width] = fresh[j * width : (j + 1) * width]
        if a.get("normalized") and code != "f" and not raw:
            top = {"b": 127, "B": 255, "h": 32767, "H": 65535, "I": 4294967295}[code]
            values = array("f", (max(-1, v / top) for v in values))
        return values

    @staticmethod
    def unpack(file, offset, stride, code, n, width):
        size = struct.calcsize(code)
        row = size * width
        stride = stride or row
        with open(file, "rb") as stream:
            stream.seek(offset)
            data = stream.read(stride * (n - 1) + row)
        require(len(data) == stride * (n - 1) + row, "truncated file")
        if stride != row:
            data = b"".join(data[i : i + row] for i in range(0, len(data), stride))
        values = array(code)
        values.frombytes(data)
        return values

    def column(self, i, expect=None, values=None):
        """Worker fields for an accessor: file, offset, stride, type, normalized."""
        if i is None and values is None:
            return "-"
        if values is None:
            spot = self.layout(i)
            if spot is None:
                values = self.numbers(i)
            else:
                file, offset, stride, kind, normalized, n, width = spot
                if expect is not None and n != expect:
                    self.out.note("a vertex attribute with the wrong length was left out")
                    return "-"
                return f"{hexed(file)} {offset} {stride} {kind} {int(normalized)}"
        else:
            width = 1 if values.typecode == "I" else 3
        if i is not None:
            width = WIDTHS[self.list("accessors")[i]["type"]]
        kind = {v: k for k, v in COMPONENTS.items()}[values.typecode]
        file = self.out.store(values.tobytes())
        return f"{hexed(file)} 0 {width * values.itemsize} {kind} 0"

    # Materials -----------------------------------------------------------

    def picture(self, i):
        """Index of an image in the worker table, or None with a note."""
        if i in self.images:
            return self.images[i]
        slot = None
        try:
            texture = self.list("textures")[i]
            source = texture.get("source")
            extra = texture.get("extensions", {})
            if source is None:
                for key in ("EXT_texture_webp", "KHR_texture_basisu", "MSFT_texture_dds"):
                    source = extra.get(key, {}).get("source", source)
            image = self.list("images")[source]
            if "bufferView" in image:
                file, offset, size, _ = self.view(image["bufferView"])
            elif image["uri"].startswith("data:"):
                file = self.out.store(base64.b64decode(image["uri"].partition(",")[2] + "=="))
                offset, size = 0, file.stat().st_size
            else:
                file = sibling(self.path.parent, image["uri"])
                offset, size = 0, file.stat().st_size
            with open(file, "rb") as stream:
                stream.seek(offset)
                head = stream.read(12)
            if head[:4] == b"RIFF" or head[1:4] == b"KTX":
                self.out.note("WebP and KTX2 textures are not decoded; plain colours were used")
            else:
                entry = hexed(file), offset, size, stamp(file)
                if entry not in self.out.images:
                    self.out.images.append(entry)
                slot = self.out.images.index(entry)
        except (ValueError, KeyError, IndexError, TypeError, OSError) as error:
            self.out.note(f"texture left out: {error}")
        self.images[i] = slot
        return slot

    def map(self, info):
        if not isinstance(info, dict) or "index" not in info:
            return None
        image = self.picture(info["index"])
        if image is None:
            return None
        texture = self.list("textures")[info["index"]]
        sampler = {}
        if isinstance(texture.get("sampler"), int):
            sampler = self.list("samplers")[texture["sampler"]]
        modes = {33071: 1, 33648: 2}
        wrap = [modes.get(sampler.get(key), 0) for key in ("wrapS", "wrapT")]
        move = info.get("extensions", {}).get("KHR_texture_transform", {})
        (x, y), (u, v) = move.get("offset", (0, 0)), move.get("scale", (1, 1))
        c, s = math.cos(move.get("rotation", 0)), math.sin(move.get("rotation", 0))
        return image, wrap, [u * c, v * s, x, -u * s, v * c, y]

    def look(self, i):
        """(name, texture coordinate set) of a material."""
        if i in self.looks:
            return self.looks[i]
        data = self.list("materials")[i] if i is not None else {"name": "default"}
        pbr = data.get("pbrMetallicRoughness", {})
        extra = data.get("extensions", {})
        base = pbr.get("baseColorFactor", (1, 1, 1, 1))
        look = Look(base[:3], pbr.get("metallicFactor", 1), pbr.get("roughnessFactor", 1))
        color, surface = pbr.get("baseColorTexture"), pbr.get("metallicRoughnessTexture")
        if i is None:
            look = Look()
        if "KHR_materials_pbrSpecularGlossiness" in extra and not pbr:
            old = extra["KHR_materials_pbrSpecularGlossiness"]
            base = old.get("diffuseFactor", (1, 1, 1, 1))
            look = Look(base[:3], 0, 1 - old.get("glossinessFactor", 1))
            color, surface = old.get("diffuseTexture"), None
        glow = data.get("emissiveTexture")
        look.maps = [self.map(color), self.map(surface), self.map(data.get("normalTexture")),
                     self.map(glow)]
        look.bump = (data.get("normalTexture") or {}).get("scale", 1)
        strength = extra.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1)
        look.emission = [x * strength for x in data.get("emissiveFactor", (0, 0, 0))]
        if "KHR_materials_unlit" in extra:
            # Unlit colours are finished: scans and stylised art. Show them as
            # light, with nothing left to reflect.
            look.emission, look.maps[3] = list(base[:3]), look.maps[0]
            look.color, look.metal, look.rough, look.maps[1] = [0, 0, 0], 0, 1, None
        mode = data.get("alphaMode", "OPAQUE")
        if mode in ("MASK", "BLEND"):
            look.alpha = 1 if mode == "MASK" else 2
            look.cutoff = data.get("alphaCutoff", 0.5)
            look.opacity = base[3] if len(base) > 3 else 1
            if look.maps[0] is None and look.opacity >= 1:
                look.alpha = 0
        clear = extra.get("KHR_materials_transmission", {}).get("transmissionFactor", 0)
        if clear >= 0.5:
            look.ior = max(1.001, extra.get("KHR_materials_ior", {}).get("ior", 1.5))
            look.maps = [None] * 4
            look.alpha = 0
        look.coat = extra.get("KHR_materials_clearcoat", {}).get("clearcoatFactor", 0)
        look.anisotropy = extra.get("KHR_materials_anisotropy", {}).get("anisotropyStrength", 0)
        key = self.out.unique(data.get("name"), f"mat{0 if i is None else i}", "material")
        self.out.looks[key] = look
        self.looks[i] = key, (color or data.get("normalTexture") or glow or {}).get("texCoord", 0)
        return self.looks[i]

    # Geometry ------------------------------------------------------------

    def primitive(self, mesh, j, size, bones=None):
        """[(shape index, look, scale, bounds)] of a primitive, or None."""
        data = self.list("meshes")[mesh]["primitives"][j]
        look, uv_set = self.look(data.get("material"))
        cutout = self.out.looks[look].alpha > 0
        key = mesh, j, bones
        if bones is None and key in self.primitives:
            return self.primitives[key]
        mode = data.get("mode", 4)
        if mode < 4:
            self.out.note("points and lines have no surface and were left out")
            self.primitives[key] = None
            return None
        attributes = data.get("attributes", {})
        accessors = self.list("accessors")
        position = accessors[attributes["POSITION"]]
        if "bufferView" not in position and "KHR_draco_mesh_compression" in data.get("extensions", {}):
            raise ValueError(
                "Draco-compressed geometry was left out; export again with compression off"
            )
        n = position["count"]
        normals = attributes.get("NORMAL")
        weights = self.list("meshes")[mesh].get("weights") or []
        moved = turned = None
        if bones is not None or any(weights):
            moved = self.numbers(attributes["POSITION"])
            turned = self.numbers(normals) if normals is not None else None
            for weight, target in zip(weights, data.get("targets", [])):
                for values, name in ((moved, "POSITION"), (turned, "NORMAL")):
                    if weight and values is not None and name in target:
                        for k, x in enumerate(self.numbers(target[name])):
                            values[k] += weight * x
            if bones is not None:
                self.skin(attributes, bones, moved, turned)
        indices = data.get("indices")
        count = accessors[indices]["count"] if indices is not None else n
        index = self.column(indices)
        if indices is not None and accessors[indices]["componentType"] not in (5121, 5123, 5125):
            raise ValueError("damaged index type")
        if mode > 4:
            source = self.numbers(indices, raw=True) if indices is not None else range(n)
            order = array("I")
            for k in range(count - 2):
                if mode == 6:
                    order.extend((source[0], source[k + 1], source[k + 2]))
                else:
                    a, b = (k + 1, k) if k & 1 else (k, k + 1)
                    order.extend((source[a], source[b], source[k + 2]))
            index, count = self.column(None, values=order), len(order)
        if count < 3:
            self.primitives[key] = None
            return None
        lo, hi = position.get("min"), position.get("max")
        if moved is not None or not lo or not hi or len(lo) != 3 or len(hi) != 3:
            values = moved if moved is not None else self.numbers(attributes["POSITION"])
            lo, hi = ([f(values[k::3]) for k in range(3)] for f in (min, max))
        elif position["componentType"] != 5126 and position.get("normalized"):
            top = {5120: 127, 5121: 255, 5122: 32767, 5123: 65535}[position["componentType"]]
            lo, hi = [x / top for x in lo], [x / top for x in hi]
        # Vertices close to millimetres keep the ray arithmetic well scaled,
        # whatever units the author chose for the mesh.
        scale = 1000 * size if 1e-9 < size < 1e9 else 1000
        text = " ".join([
            f"buffer 0 {int(cutout)} {n} {count // 3} {scale!r}",
            self.column(attributes["POSITION"], values=moved),
            self.column(normals, n, values=turned),
            self.column(attributes.get(f"TEXCOORD_{uv_set}", attributes.get("TEXCOORD_0")), n),
            self.column(attributes.get("COLOR_0"), n),
            index,
            str(stamp(self.path)),
        ])
        result = self.out.shape(text), look, scale, (lo, hi)
        self.primitives[key] = result
        return result

    def skin(self, attributes, bones, points, normals):
        """Pose vertices with the bones of the file's default pose."""
        n = len(points) // 3
        sets = []
        for k in range(8):
            if f"JOINTS_{k}" not in attributes:
                break
            sets.append((
                self.numbers(attributes[f"JOINTS_{k}"], raw=True),
                self.numbers(attributes[f"WEIGHTS_{k}"]),
            ))
        for i in range(n):
            p = points[3 * i : 3 * i + 3]
            v = normals[3 * i : 3 * i + 3] if normals is not None else (0, 0, 0)
            q, w, total = [0, 0, 0], [0, 0, 0], 0
            for joints, weights in sets:
                for k in range(4 * i, 4 * i + 4):
                    weight = weights[k]
                    if weight:
                        axes, origin = bones[joints[k]]
                        a, b = apply((axes, origin), p), apply((axes, (0, 0, 0)), v)
                        total += weight
                        for c in range(3):
                            q[c] += weight * a[c]
                            w[c] += weight * b[c]
            if total:
                points[3 * i : 3 * i + 3] = array("f", (x / total for x in q))
                if normals is not None:
                    normals[3 * i : 3 * i + 3] = array("f", unit(w))

    # Nodes ---------------------------------------------------------------

    def local(self, node):
        if "matrix" in node:
            m = node["matrix"]
            return (tuple(m[0:3]), tuple(m[4:7]), tuple(m[8:11])), tuple(m[12:15])
        return placement(
            node.get("translation", (0, 0, 0)),
            node.get("rotation", (0, 0, 0, 1)),
            node.get("scale", (1, 1, 1)),
        )

    def copies(self, node, m):
        """EXT_mesh_gpu_instancing: many placements stored in accessors."""
        many = node.get("extensions", {}).get("EXT_mesh_gpu_instancing", {}).get("attributes")
        if not many:
            return [m]
        t, q, s = (
            self.numbers(many[key]) if key in many else None
            for key in ("TRANSLATION", "ROTATION", "SCALE")
        )
        n = next(len(v) // w for v, w in ((t, 3), (q, 4), (s, 3)) if v is not None)
        return [
            compose(m, placement(
                t[3 * i : 3 * i + 3] if t else (0, 0, 0),
                q[4 * i : 4 * i + 4] if q else (0, 0, 0, 1),
                s[3 * i : 3 * i + 3] if s else (1, 1, 1),
            ))
            for i in range(n)
        ]

    def load(self):
        nodes = self.list("nodes")
        scenes = self.list("scenes")
        if scenes:
            roots = scenes[self.doc.get("scene", 0)].get("nodes", [])
        else:
            inner = {c for node in nodes for c in node.get("children", [])}
            roots = [i for i in range(len(nodes)) if i not in inner]
        world = {}
        order = []
        stack = [(i, IDENTITY) for i in reversed(roots)]
        while stack:
            i, parent = stack.pop()
            if i in world or not 0 <= i < len(nodes):
                continue
            world[i] = compose(parent, self.local(nodes[i]))
            order.append(i)
            stack.extend((c, world[i]) for c in reversed(nodes[i].get("children", [])))
        needed = set(self.doc.get("extensionsRequired", []))
        for i in order:
            node = nodes[i]
            if "mesh" in node:
                try:
                    self.mesh(node, world, i)
                except (ValueError, KeyError, IndexError, TypeError, OSError) as error:
                    self.out.note(f"mesh left out: {error}")
            if "camera" in node and self.out.camera is None:
                self.camera(node["camera"], world[i])
            light = node.get("extensions", {}).get("KHR_lights_punctual", {}).get("light")
            if light is not None:
                self.lamp(light, world[i])
        if self.doc.get("animations"):
            self.out.note("animation is not played; the default pose was used")
        if needed & {"KHR_draco_mesh_compression", "EXT_meshopt_compression"}:
            self.out.note("the file needs compressed geometry, which is not decoded")
        self.exposure()
        return self.out.finish()

    def mesh(self, node, world, i):
        primitives = self.list("meshes")[node["mesh"]]["primitives"]
        name = node.get("name") or self.list("meshes")[node["mesh"]].get("name") or f"node{i}"
        placed, bones = [world[i]], None
        if "skin" in node:
            skin = self.list("skins")[node["skin"]]
            joints = [world.get(j, IDENTITY) for j in skin["joints"]]
            if "inverseBindMatrices" in skin:
                m = self.numbers(skin["inverseBindMatrices"])
                binds = [
                    ((m[k : k + 3], m[k + 4 : k + 7], m[k + 8 : k + 11]), m[k + 12 : k + 15])
                    for k in range(0, len(m), 16)
                ]
                joints = [compose(a, b) for a, b in zip(joints, binds)]
            placed, bones = [IDENTITY], tuple(joints)
        else:
            placed = self.copies(node, world[i])
        size = abs(determinant(placed[0][0])) ** (1 / 3)
        for j in range(len(primitives)):
            try:
                found = self.primitive(node["mesh"], j, size, bones)
            except (ValueError, KeyError, IndexError, TypeError, OSError) as error:
                self.out.note(f"part of a mesh left out: {error}")
                continue
            if found is None:
                continue
            shape, look, scale, (lo, hi) = found
            for m in placed:
                key = self.out.unique(name, f"part_{i}")
                self.out.place(key, shape, look, m, scale)
                self.out.cover(lo, hi, m)

    def camera(self, i, m):
        data = self.list("cameras")[i]
        eye, forward = m[1], unit(tuple(-c for c in m[0][2]))
        if abs(forward[1]) > 0.99999:  # straight up or down has no horizon
            forward = unit((0.001, forward[1], 0.004))
        if data.get("type") == "perspective":
            lens = data["perspective"]
            # The frame is square: show the shorter side of the original.
            fov = lens.get("yfov", 0.8)
            aspect = lens.get("aspectRatio") or 1
            if aspect < 1:
                fov = 2 * math.atan(math.tan(fov / 2) * aspect)
        else:
            self.out.note("an orthographic camera was replaced by a long lens")
            half = max(1e-6, data.get("orthographic", {}).get("ymag", 1))
            fov, distance = math.radians(4), half / math.tan(math.radians(2))
            eye = tuple(e - f * distance for e, f in zip(eye, forward))
        self.out.camera = dict(
            eye=[x * 1000 for x in eye],
            target=[(e + f) * 1000 for e, f in zip(eye, forward)],
            fov=min(150, max(1, math.degrees(fov))),
        )

    def lamp(self, i, m):
        try:
            light = self.doc["extensions"]["KHR_lights_punctual"]["lights"][i]
            kind = {"directional": 0, "point": 1, "spot": 2}[light["type"]]
        except (KeyError, IndexError, TypeError):
            self.out.note("a damaged light was left out")
            return
        cone = light.get("spot", {})
        inner, outer = cone.get("innerConeAngle", 0), cone.get("outerConeAngle", math.pi / 4)
        color = [c * light.get("intensity", 1) for c in light.get("color", (1, 1, 1))]
        direction = unit(tuple(-c for c in m[0][2]))
        self.out.lamps.append([
            kind, *(x * 1000 for x in m[1]), *direction, *color,
            math.cos(min(inner, outer - 1e-3)), math.cos(outer),
        ])

    def exposure(self):
        """Lumens to watts when the file is photometric, as Blender writes it."""
        lamps = self.out.lamps
        if any(max(lamp[7:10]) > 50 for lamp in lamps):
            for lamp in lamps:
                lamp[7:10] = [x / 683 for x in lamp[7:10]]


class Obj:
    """Wavefront OBJ and MTL. One pass over the text into typed arrays."""

    def __init__(self, path):
        self.path = Path(path)
        self.out = Imported(path)
        self.images = {}

    def picture(self, words):
        # Options such as -bm 0.4 precede the file name, which may have spaces.
        k, bump = 0, 1.0
        sizes = {"-bm": 1, "-blendu": 1, "-blendv": 1, "-boost": 1, "-cc": 1, "-clamp": 1,
                 "-imfchan": 1, "-texres": 1, "-type": 1, "-mm": 2, "-o": 3, "-s": 3, "-t": 3}
        while k < len(words) and words[k] in sizes:
            if words[k] == "-bm":
                bump = float(words[k + 1])
            k += 1 + sizes[words[k]]
        name = " ".join(words[k:])
        if name not in self.images:
            try:
                file = sibling(self.path.parent, name)
                self.out.images.append((hexed(file), 0, file.stat().st_size, stamp(file)))
                self.images[name] = len(self.out.images) - 1
            except (ValueError, OSError) as error:
                self.out.note(f"texture left out: {error}")
                self.images[name] = None
        slot = self.images[name]
        # OBJ measures v upwards from the bottom row.
        return (None if slot is None else (slot, [0, 0], [1, 0, 0, 0, -1, 1])), bump

    def materials(self, file, table):
        look = None
        with file.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                words = line.split()
                if not words or words[0].startswith("#"):
                    continue
                key, rest = words[0], words[1:]
                try:
                    if key == "newmtl":
                        look = Look()
                        name = self.out.unique(" ".join(rest), "material", "material")
                        self.out.looks[name] = look
                        table[" ".join(rest)] = name
                    elif look is None:
                        continue
                    elif key == "Kd":
                        look.color = [float(x) for x in rest[:3]]
                    elif key == "Ke":
                        look.emission = [float(x) for x in rest[:3]]
                    elif key == "Ns":
                        look.rough = min(1, max(0.04, math.sqrt(2 / (max(0, float(rest[0])) + 2))))
                    elif key == "Pr":
                        look.rough = float(rest[0])
                    elif key == "Pm":
                        look.metal = float(rest[0])
                    elif key == "Pc":
                        look.coat = float(rest[0])
                    elif key == "Ni":
                        look.index = float(rest[0])
                    elif key in ("d", "Tr"):
                        look.opacity = float(rest[-1]) if key == "d" else 1 - float(rest[-1])
                    elif key in ("map_Kd", "map_Ke"):
                        look.maps[0 if key == "map_Kd" else 3], _ = self.picture(rest)
                    elif key == "map_d":
                        look.alpha = 1
                    elif key in ("norm", "map_Kn"):
                        look.maps[2], look.bump = self.picture(rest)
                    elif key.lower() in ("map_bump", "bump"):
                        self.out.note("bump maps in MTL are heights and were left out")
                except (ValueError, IndexError):
                    self.out.note(f"unreadable material line: {line.strip()[:60]}")
        for look in self.out.looks.values():
            if look.opacity < 0.999:
                if getattr(look, "index", 1) > 1.01:
                    look.ior, look.maps, look.alpha = look.index, [None] * 4, 0
                else:
                    look.alpha = 2
            if max(look.emission) > 0 and look.maps[3] is None and look.maps[0]:
                look.maps[3] = look.maps[0]

    def load(self):
        points, coords, normals = array("f"), array("f"), array("f")
        table, groups = {}, {}
        group = None
        key = ("", "")
        with self.path.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                kind = line[:2]
                if kind == "v ":
                    points.extend(map(float, line.split()[1:4]))
                elif kind == "f ":
                    if group is None:
                        group = groups.setdefault(key, ({}, array("I")))
                    corners, index = group
                    face = []
                    for word in line.split()[1:]:
                        if "-" in word:  # relative to this line of the file
                            word = self.absolute(word, points, coords, normals)
                        slot = corners.get(word)
                        if slot is None:
                            slot = corners[word] = len(corners)
                        face.append(slot)
                    for k in range(1, len(face) - 1):
                        index.extend((face[0], face[k], face[k + 1]))
                elif kind == "vt":
                    words = line.split()
                    coords.extend((float(words[1]), float(words[2]) if len(words) > 2 else 0))
                elif kind == "vn":
                    normals.extend(map(float, line.split()[1:4]))
                elif kind in ("o ", "g "):
                    key, group = (line[2:].strip(), key[1]), None
                elif line.startswith("usemtl"):
                    key, group = (key[0], line[6:].strip()), None
                elif line.startswith("mtllib"):
                    try:
                        self.materials(sibling(self.path.parent, line[6:].strip()), table)
                    except (ValueError, OSError) as error:
                        self.out.note(f"materials left out: {error}")
        for (name, material), (corners, index) in groups.items():
            self.group(name, table.get(material), corners, index, points, coords, normals)
        return self.out.finish()

    @staticmethod
    def absolute(word, points, coords, normals):
        sizes = len(points) // 3, len(coords) // 2, len(normals) // 3
        return "/".join(
            str(int(x) + 1 + n) if x.startswith("-") else x
            for x, n in zip(word.split("/"), sizes)
        )

    def group(self, name, look, corners, index, points, coords, normals):
        if look is None:
            look = "default"
            self.out.looks.setdefault(look, Look())
        p, t, v = array("f"), array("f"), array("f")
        limit = len(points) // 3
        for word in corners:
            a, _, rest = word.partition("/")
            b, _, c = rest.partition("/")
            i = int(a) - 1
            p.extend(points[3 * i : 3 * i + 3] if 0 <= i < limit else (math.nan,) * 3)
            if b:
                k = 2 * int(b) - 2
                pair = coords[k : k + 2]
                t.extend(pair if len(pair) == 2 else (0, 0))
            if c:
                k = 3 * int(c) - 3
                normal = normals[k : k + 3]
                v.extend(normal if len(normal) == 3 else (0, 0, 0))
        n = len(corners)
        if not index:
            return
        files = []
        for values, width in ((p, 3), (v, 3), (t, 2)):
            if len(values) != n * width:
                files.append("-")
                continue
            files.append(f"{hexed(self.out.store(values.tobytes()))} 0 {4 * width} 5126 0")
        files += ["-", f"{hexed(self.out.store(index.tobytes()))} 0 4 5125 0"]
        cutout = int(self.out.looks[look].alpha > 0)
        shape = self.out.shape(
            f"buffer 0 {cutout} {n} {len(index) // 3} 1000 " + " ".join(files) + f" {stamp(self.path)}"
        )
        finite = [[x for x in p[k::3] if math.isfinite(x)] or [0] for k in range(3)]
        key = self.out.unique(name or "object", "part")
        self.out.place(key, shape, look, IDENTITY, 1000)
        self.out.cover([min(c) for c in finite], [max(c) for c in finite], IDENTITY)


def load(path):
    path = Path(path)
    require(path.is_file(), "missing file: " + str(path))
    reader = Obj if path.suffix.lower() == ".obj" else Gltf
    try:
        return reader(path).load()
    except (KeyError, IndexError, TypeError, struct.error, MemoryError) as error:
        raise ValueError(f"cannot read {path.name}: {type(error).__name__} {error}") from error

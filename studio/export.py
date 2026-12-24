"""Binary glTF, Wavefront and PNG without third-party dependencies."""

from hashlib import sha256
import json
import math
import struct
import zlib

from model import fields, rotate, times, plus, require, parse, LIMIT


def png(size, rgb, height=None):
    def chunk(tag, body):
        return (
            struct.pack(">I", len(body))
            + tag
            + body
            + struct.pack(">I", zlib.crc32(tag + body))
        )

    rows = b"".join(
        b"\x00" + rgb[j : j + 3 * size] for j in range(0, len(rgb), 3 * size)
    )
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, height or size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows, 3))
        + chunk(b"IEND", b"")
    )


def exr(width, rgb):
    """Uncompressed scanline OpenEXR v2, FLOAT channels in B, G, R order."""

    def attr(key, kind, data):
        return key + b"\0" + kind + b"\0" + struct.pack("<I", len(data)) + data

    channels = (
        b"".join(c + b"\0" + struct.pack("<i4xii", 2, 1, 1) for c in (b"B", b"G", b"R"))
        + b"\0"
    )
    window = struct.pack("<4i", 0, 0, width - 1, width - 1)
    header = b"".join(
        (
            struct.pack("<II", 20000630, 2),
            attr(b"channels", b"chlist", channels),
            attr(b"compression", b"compression", b"\0"),
            attr(b"dataWindow", b"box2i", window),
            attr(b"displayWindow", b"box2i", window),
            attr(b"lineOrder", b"lineOrder", b"\0"),
            attr(b"pixelAspectRatio", b"float", struct.pack("<f", 1)),
            attr(b"screenWindowCenter", b"v2f", bytes(8)),
            attr(b"screenWindowWidth", b"float", struct.pack("<f", 1)),
            b"\0",
        )
    )
    stride = 12 * width
    start = len(header) + 8 * width
    data = bytearray(header)
    for y in range(width):
        data.extend(struct.pack("<Q", start + y * (stride + 8)))
    for y in range(width):
        data.extend(struct.pack("<ii", y, stride))
        row = memoryview(rgb)[y * stride : (y + 1) * stride].cast("f")
        for channel in (2, 1, 0):
            data.extend(row[channel::3].tobytes())
    return data


def compact(doc):
    return json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()


def editable(path):
    """Whether a GLB carries the Studio document it was exported from."""
    with open(path, "rb") as f:
        header = f.read(20)
        if len(header) < 20 or header[:4] != b"glTF":
            return True  # let recipe() say what is wrong
        return b'"prismaStudio"' in f.read(struct.unpack_from("<I", header, 12)[0])


def recipe(path):
    """Recover parametric source, never execute scripts or follow GLB URIs."""
    with open(path, "rb") as f:
        header = f.read(20)
        require(len(header) == 20, "truncated GLB header")
        tag, version, size, n, kind = struct.unpack("<4s4I", header)
        require(
            (tag, version, kind) == (b"glTF", 2, 0x4E4F534A)
            and n % 4 == 0
            and 0 < n
            and n + 28 < size,
            "invalid or unsupported GLB",
        )
        doc = parse(f.read(n))
        require(
            isinstance(doc, dict)
            and isinstance(doc.get("extras"), dict)
            and "prismaStudio" in doc["extras"],
            "expected an editable Prisma Studio GLB",
        )
        info = doc["extras"]["prismaStudio"]
        fields(info, "source pose checksum")
        checksum = info.pop("checksum")
        require(
            f.read(8) == struct.pack("<I4s", size - n - 28, b"BIN\0"),
            "invalid GLB binary chunk",
        )
        digest = sha256(compact(doc))
        remaining = size - n - 28
        while remaining:
            chunk = f.read(min(remaining, LIMIT))
            require(chunk, "truncated GLB")
            digest.update(chunk)
            remaining -= len(chunk)
        require(
            not f.read(1) and digest.hexdigest() == checksum,
            "GLB changed since export; cannot restore editable source",
        )
        return info["source"], info["pose"]


def unpack(blob):
    n, f, *bounds = struct.unpack_from("<II6f", blob)
    require(len(blob) == 32 + 24 * n + 12 * f, "incomplete mesh")
    return n, f, bounds, memoryview(blob)[32:]


def glb(model, mesh, bake=None, *, poses=None, times_s=None):
    poses = poses or {}
    buf = bytearray()
    views = []
    accessors = []
    materials = []
    meshes = []
    nodes = []
    tracks = []
    samplers = []
    roots = []
    extensions = set()

    def accessor(data, shape, count, target=0, dtype=5126, **options):
        idx = len(views)
        view = dict(buffer=0, byteOffset=len(buf), byteLength=len(data))
        if target:
            view["target"] = target
        views.append(view)
        buf.extend(data)
        accessors.append(
            dict(
                bufferView=idx, componentType=dtype, type=shape, count=count, **options
            )
        )
        return idx

    def floats(values, kind, **kw):
        flat = [v for item in values for v in item]
        return accessor(struct.pack(f"<{len(flat)}f", *flat), kind, len(values), **kw)

    for key, (
        r,
        g,
        b,
        metal,
        rough,
        ior,
        _,
        coat,
        anisotropy,
    ) in model.materials.items():
        mat = dict(
            name=key,
            pbrMetallicRoughness=dict(
                baseColorFactor=[r, g, b, 1],
                metallicFactor=metal,
                roughnessFactor=rough,
            ),
        )
        if ior > 1:
            mat["extensions"] = {
                "KHR_materials_transmission": {"transmissionFactor": 1},
                "KHR_materials_ior": {"ior": ior},
            }
        if coat:
            mat.setdefault("extensions", {})["KHR_materials_clearcoat"] = {
                "clearcoatFactor": coat,
                "clearcoatRoughnessFactor": 0.08,
            }
        if anisotropy:
            mat.setdefault("extensions", {})["KHR_materials_anisotropy"] = {
                "anisotropyStrength": anisotropy
            }
        extensions.update(mat.get("extensions", {}))
        materials.append(mat)
    slots = {key: i for i, key in enumerate(model.materials)}
    if bake:
        bake.prepare(materials)
    shapes = {}
    variants = {}
    brushed = {p.shape for p in model.objects if model.materials[p.material][-1]}

    def tangent(normal):
        axis = 1 if abs(normal[1]) < 0.999 else 0
        v = [(i == axis) - normal[axis] * normal[i] for i in range(3)]
        length = math.hypot(*v)
        return [*(c / length for c in v), 1]

    def variant(node):
        # Two sheets may have the same starting mesh but different start
        # times or forces. A baked animation must not alias their morphs.
        return node.shape, node.material, node.name if node.name in poses else None

    def morphs(part, data, n):
        targets = []
        for body in poses[part.name]:
            attrs = {}
            for i, label in enumerate(("POSITION", "NORMAL")):
                section = slice(12 * n * i, 12 * n * (i + 1))
                a = struct.iter_unpack("<3f", data[section])
                b = struct.iter_unpack("<3f", body[section])
                delta = [[x-y for x,y in zip(p,q)] for p,q in zip(b,a)]
                limits = {}
                if not i:
                    limits = dict(min=list(map(min, zip(*delta))), max=list(map(max, zip(*delta))))
                attrs[label] = floats(delta, "VEC3", target=34962, **limits)
            targets.append(attrs)
        return targets

    for i, part in enumerate(model.objects):
        if bake and part.material in bake.parts:
            key = variant(part)
            if key not in variants:
                variants[key] = len(meshes)
                prim = bake.primitive(part, mesh(i), accessor)
                prim["material"] = slots[part.material]
                meshes.append(dict(name=part.name, primitives=[prim]))
            continue
        if part.shape not in shapes:
            n, f, bounds, data = unpack(mesh(i))
            pos = accessor(
                data[: 12 * n], "VEC3", n, 34962, min=bounds[:3], max=bounds[3:]
            )
            normal = accessor(data[12 * n : 24 * n], "VEC3", n, 34962)
            idx = accessor(data[24 * n :], "SCALAR", 3 * f, 34963, 5125)
            attrs = dict(POSITION=pos, NORMAL=normal)
            if part.shape in brushed:
                directions = struct.iter_unpack("<3f", data[12 * n : 24 * n])
                attrs["TANGENT"] = floats(
                    [tangent(unit) for unit in directions], "VEC4", target=34962
                )
            shapes[part.shape] = dict(attributes=attrs, indices=idx)
        key = variant(part)
        if key not in variants:
            variants[key] = len(meshes)
            primitive = dict(**shapes[part.shape], material=slots[part.material])
            options = {}
            if part.name in poses:
                n, _, _, base = unpack(mesh(i))
                primitive["targets"] = morphs(part, base, n)
                options["weights"] = [0] * len(poses[part.name])
            meshes.append(
                dict(
                    name=part.name,
                    primitives=[primitive],
                    **options,
                )
            )
    if poses:
        # Morph targets store absolute deltas from t=0. One hot target per
        # key, at most two active targets between keys. Root transforms
        # continue to use their independent, native glTF tracks below.
        nt = len(times_s) - 1
        weights = [[float(i == j)] for i in range(nt+1) for j in range(1,nt+1)]
        samplers.append(dict(
            input=floats([[t] for t in times_s], "SCALAR", min=[0], max=[times_s[-1]]),
            output=floats(weights,"SCALAR"), interpolation="LINEAR",
        ))
    indexes = {key: i for i, key in enumerate(model.nodes)}
    for i, node in enumerate(model.nodes.values()):
        item = dict(
            name=node.name, translation=times(node.pos, 0.001), rotation=node.rot
        )
        if node.shape:
            item["mesh"] = variants[variant(node)]
            if node.name in poses:
                tracks.append(dict(sampler=0, target=dict(node=i, path="weights")))
        nodes.append(item)
        if not node.parent:
            roots.append(i)
        if node.keys:
            timeslot = floats(
                [[a] for a, _, _ in node.keys],
                "SCALAR",
                min=[0],
                max=[node.keys[-1][0]],
            )
            for path, values, fmt in (
                ("translation", [times(p, 0.001) for _, p, _ in node.keys], "VEC3"),
                ("rotation", [q for _, _, q in node.keys], "VEC4"),
            ):
                tracks.append(
                    dict(sampler=len(samplers), target=dict(node=i, path=path))
                )
                samplers.append(
                    dict(
                        input=timeslot,
                        output=floats(values, fmt),
                        interpolation="LINEAR",
                    )
                )
    for i, node in enumerate(model.nodes.values()):
        if node.parent:
            nodes[indexes[node.parent]].setdefault("children", []).append(i)
    doc = dict(
        asset=dict(version="2.0", generator="Prisma Studio"),
        scene=0,
        scenes=[dict(nodes=roots)],
        nodes=nodes,
        materials=materials,
        meshes=meshes,
        buffers=[dict(byteLength=len(buf))],
        bufferViews=views,
        accessors=accessors,
    )
    if bake:
        bake.embed(doc, buf)
    if tracks:
        doc["animations"] = [dict(name="Motion", channels=tracks, samplers=samplers)]
    if extensions:
        doc["extensionsUsed"] = sorted(extensions)
    # Standard glTF readers ignore extras. Source lets Studio recover the
    # actual editable primitives, including dimensions, rather than triangles.
    # CLI flags arrive as floats; live JSONL can use either 0 or 0.0.
    # A matching pose must not change the recipe digest just because of that.
    pose = int(model.time) if model.time == int(model.time) else model.time
    info = dict(source=model.data, pose=pose)
    doc["extras"] = {"prismaStudio": info}
    digest = sha256(compact(doc))
    digest.update(buf)
    info["checksum"] = digest.hexdigest()
    header = compact(doc)
    require(
        32 + len(header) + len(buf) < 1 << 32,
        "GLB files end at 4 GB: export .obj or split the scene",
    )
    header += b" " * (-len(header) % 4)
    return (
        struct.pack(
            "<4sIIII", b"glTF", 2, 28 + len(header) + len(buf), len(header), 0x4E4F534A
        )
        + header
        + struct.pack("<I4s", len(buf), b"BIN\0")
        + buf
    )


def obj(model, mesh):
    lines = ["# Prisma Studio | metres, Y up"]
    offset = 1
    for i, node in enumerate(model.objects):
        p, q = model.world[node.name]
        n, _, _, data = unpack(mesh(i))
        lines.append("o " + node.name)
        for v in struct.iter_unpack("<3f", data[: 12 * n]):
            lines.append(
                "v %.9g %.9g %.9g" % tuple(plus(times(p, 0.001), rotate(q, v)))
            )
        for normal in struct.iter_unpack("<3f", data[12 * n : 24 * n]):
            lines.append("vn %.9g %.9g %.9g" % tuple(rotate(q, normal)))
        for triangle in struct.iter_unpack("<3I", data[24 * n :]):
            lines.append("f " + " ".join(f"{offset+j}//{offset+j}" for j in triangle))
        offset += n
    return ("\n".join(lines) + "\n").encode()

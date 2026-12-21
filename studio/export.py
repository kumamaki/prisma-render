"""Binary glTF, Wavefront and PNG without third-party dependencies."""

from hashlib import sha256
import json
import math
import struct
import zlib

from model import fields, rotate, times, plus, require, parse, LIMIT


def png(width, rgb, height=None):
    height = width if height is None else height

    def chunk(tag, body):
        return (
            struct.pack(">I", len(body))
            + tag
            + body
            + struct.pack(">I", zlib.crc32(tag + body))
        )

    rows = b"".join(
        b"\x00" + rgb[j : j + 3 * width] for j in range(0, len(rgb), 3 * width)
    )
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows, 3))
        + chunk(b"IEND", b"")
    )


def png_rgba(width, height, rgba):
    def chunk(tag, body):
        return (
            struct.pack(">I", len(body))
            + tag
            + body
            + struct.pack(">I", zlib.crc32(tag + body))
        )

    rows = b"".join(
        b"\x00" + rgba[j : j + 4 * width] for j in range(0, len(rgba), 4 * width)
    )
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows, 3))
        + chunk(b"IEND", b"")
    )


def exr(width, rgb, height=None):
    """Uncompressed scanline OpenEXR v2, FLOAT channels in B, G, R order."""
    height = width if height is None else height

    def attr(key, kind, data):
        return key + b"\0" + kind + b"\0" + struct.pack("<I", len(data)) + data

    channels = (
        b"".join(c + b"\0" + struct.pack("<i4xii", 2, 1, 1) for c in (b"B", b"G", b"R"))
        + b"\0"
    )
    window = struct.pack("<4i", 0, 0, width - 1, height - 1)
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
    start = len(header) + 8 * height
    data = bytearray(header)
    for y in range(height):
        data.extend(struct.pack("<Q", start + y * (stride + 8)))
    for y in range(height):
        data.extend(struct.pack("<ii", y, stride))
        row = memoryview(rgb)[y * stride : (y + 1) * stride].cast("f")
        for channel in (2, 1, 0):
            data.extend(row[channel::3].tobytes())
    return data


def compact(doc):
    return json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()


def recipe(path):
    """Recover parametric source, never execute scripts or follow GLB URIs."""
    with open(path, "rb") as f:
        header = f.read(20)
        require(len(header) == 20, "truncated GLB header")
        tag, version, size, n, kind = struct.unpack("<4s4I", header)
        require(
            (tag, version, kind) == (b"glTF", 2, 0x4E4F534A)
            and n % 4 == 0
            and 0 < n <= 8 * LIMIT
            and n + 28 < size <= 96 * LIMIT,
            "invalid or unsupported GLB",
        )
        doc = parse(f.read(n), limit=8 * LIMIT)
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


def glb(model, mesh):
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
        er,
        eg,
        eb,
    ) in model.materials.items():
        mat = dict(
            name=key,
            pbrMetallicRoughness=dict(
                baseColorFactor=[r, g, b, 1],
                metallicFactor=metal,
                roughnessFactor=rough,
            ),
        )
        if er or eg or eb:
            peak = max(er, eg, eb, 1.0)
            mat["emissiveFactor"] = [er / peak, eg / peak, eb / peak]
            if peak > 1.0:
                mat.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {
                    "emissiveStrength": peak
                }
        if ior > 1:
            mat.setdefault("extensions", {}).update(
                {
                    "KHR_materials_transmission": {"transmissionFactor": 1},
                    "KHR_materials_ior": {"ior": ior},
                }
            )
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
    shapes = {}
    variants = {}
    brushed = {p.shape for p in model.objects if model.materials[p.material][8]}

    def tangent(normal):
        axis = 1 if abs(normal[1]) < 0.999 else 0
        v = [(i == axis) - normal[axis] * normal[i] for i in range(3)]
        length = math.hypot(*v)
        return [*(c / length for c in v), 1]

    for i, part in enumerate(model.objects):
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
        key = (part.shape, part.material)
        if key not in variants:
            variants[key] = len(meshes)
            meshes.append(
                dict(
                    name=part.name,
                    primitives=[
                        dict(**shapes[part.shape], material=slots[part.material])
                    ],
                )
            )
    indexes = {key: i for i, key in enumerate(model.nodes)}
    for i, node in enumerate(model.nodes.values()):
        item = dict(
            name=node.name, translation=times(node.pos, 0.001), rotation=node.rot
        )
        if node.shape:
            item["mesh"] = variants[node.shape, node.material]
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
        len(header) <= 8 * LIMIT and 28 + len(header) + len(buf) <= 96 * LIMIT,
        "GLB exceeds size limit",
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

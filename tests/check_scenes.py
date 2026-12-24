"""Whole model files: textures, instances, damaged parts, sun, sky and haze.

Every file is written here, so each expected colour is known exactly. Stdlib only.
"""

import base64
import json
import math
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "prisma"
QUAD = [-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]
COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)]  # rows from the top


def png(width, pixels, channels=3):
    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    step = width * channels
    rows = b"".join(b"\0" + pixels[i : i + step] for i in range(0, len(pixels), step))
    head = struct.pack(">IIBBBBB", width, len(pixels) // step, 8, 6 if channels == 4 else 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def uri(data, kind="application/octet-stream"):
    return f"data:{kind};base64," + base64.b64encode(data).decode()


def quad(**extra):
    """One 2 m square facing +Z with the image upright on it."""
    data = struct.pack("<12f", *QUAD) + struct.pack("<8f", 0, 1, 1, 1, 1, 0, 0, 0)
    data += struct.pack("<6H", 0, 1, 2, 0, 2, 3)
    return {
        "asset": {"version": "2.0"},
        "buffers": [{"uri": uri(data), "byteLength": len(data)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 48},
            {"buffer": 0, "byteOffset": 48, "byteLength": 32},
            {"buffer": 0, "byteOffset": 80, "byteLength": 12},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
        "materials": [{"name": "plain"}],
        "nodes": [{"mesh": 0, "name": "board"}],
        "scenes": [{"nodes": [0]}],
        **extra,
    }


def board(size=8):
    """The four colours as quarters of an image, flat well past the filter."""
    half = size // 2
    rows = [COLORS[2 * (y >= half) + (x >= half)] for y in range(size) for x in range(size)]
    return png(size, bytes(sum(rows, ())))


def glowing(**move):
    """The four colours as light, so shading and shadows do not touch them."""
    texture = {"index": 0, **({"extensions": {"KHR_texture_transform": move}} if move else {})}
    return dict(
        images=[{"uri": uri(board(), "image/png")}],
        samplers=[{"wrapS": 10497, "wrapT": 10497}],
        textures=[{"source": 0, "sampler": 0}],
        materials=[{
            "name": "sign",
            "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1], "metallicFactor": 0},
            "emissiveFactor": [1, 1, 1],
            "emissiveTexture": texture,
        }],
    )


FRONT = {"eye": [0, 0, 4000], "target": [0, 0, 0], "fov": 28}


class Shop:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.n = 0

    def file(self, name, body):
        path = self.folder / name
        path.write_bytes(body if isinstance(body, bytes) else json.dumps(body).encode())
        return path

    def render(self, model, photo, width=64, spp=16, ok=True, **document):
        """(status, linear pixels) of a model file under a recipe."""
        self.n += 1
        scene = self.file(f"scene{self.n}.json", {"version": 1, "import": model.name, "camera": FRONT, **document})
        recipe = self.file(f"photo{self.n}.json", photo)
        out = self.folder / f"out{self.n}.exr"
        run = subprocess.run(
            [CLI, "render", scene, "--out", out, "--width", str(width), "--spp", str(spp), "--photo", recipe],
            cwd=ROOT, capture_output=True, text=True, timeout=300,
        )
        assert (run.returncode == 0) == ok, run.stdout[-600:] + run.stderr[-600:]
        if not ok:
            return run.stdout + run.stderr, None
        return json.loads(run.stdout.splitlines()[-1]), exr(out)

    def dark(self, bounces=2):
        return dict(hdri=str(self.sky(1)), gain=0, bounces=bounces, floor_radius=0)

    def sky(self, level):
        """The same light from everywhere."""
        path = self.folder / f"sky{level}.hdr"
        if not path.exists():
            mantissa, exponent = math.frexp(level)
            pixel = bytes([int(mantissa * 256)] * 3 + [exponent + 128])
            path.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n" + pixel * 32)
        return path


def exr(path):
    """{(x, y): (r, g, b)} accessor for an uncompressed scanline EXR."""
    data = path.read_bytes()
    assert data[:4] == b"\x76\x2f\x31\x01", path
    at, header = 8, {}
    while data[at]:
        name, kind, rest = data[at:].split(b"\0", 2)
        at += len(name) + len(kind) + 2
        size = struct.unpack_from("<I", data, at)[0]
        header[name.decode()] = data[at + 4 : at + 4 + size]
        at += 4 + size
    at += 1
    assert header["compression"] == b"\0", "compressed EXR"
    x0, y0, x1, y1 = struct.unpack("<4i", header["dataWindow"])
    width, height = x1 - x0 + 1, y1 - y0 + 1
    channels, k = [], 0
    raw = header["channels"]
    while raw[k]:
        end = raw.index(b"\0", k)
        channels.append((raw[k:end].decode(), struct.unpack_from("<i", raw, end + 1)[0]))
        k = end + 17
    code = {1: "e", 2: "f"}
    offsets = struct.unpack_from(f"<{height}Q", data, at)
    rows = []
    for offset in offsets:
        p, row = offset + 8, {}
        for name, kind in channels:
            row[name] = struct.unpack_from(f"<{width}{code[kind]}", data, p)
            p += struct.calcsize(code[kind]) * width
        rows.append(row)
    return lambda x, y: tuple(rows[y][c][x] for c in "RGB")


def near(a, b, tolerance, label):
    assert all(abs(x - y) <= tolerance for x, y in zip(a, b)), (label, a, b)


def corners(at, width=64):
    """Middle of each quarter of the image, from the top left."""
    a, b = width // 4, width * 3 // 4
    return [at(a, a), at(b, a), at(a, b), at(b, b)]


def textures(shop):
    pure = [tuple(c / 255 for c in color) for color in COLORS]
    model = shop.file("sign.gltf", quad(**glowing()))
    _, at = shop.render(model, shop.dark())
    got = corners(at)
    for seen, want in zip(got, pure):
        near(seen, want, 0.02, "image")
    # Moving the image by half its size swaps left and right.
    model = shop.file("moved.gltf", quad(**glowing(offset=[0.5, 0])))
    _, at = shop.render(model, shop.dark())
    for seen, want in zip(corners(at), (got[1], got[0], got[3], got[2])):
        near(seen, want, 0.02, "offset")
    # KHR_texture_transform turns counter-clockwise: half a turn, one tile back.
    model = shop.file("turned.gltf", quad(**glowing(rotation=math.pi, offset=[1, 1])))
    _, at = shop.render(model, shop.dark())
    for seen, want in zip(corners(at), got[::-1]):
        near(seen, want, 0.02, "rotation")
    print("PASS image orientation and texture transforms")


def tint(shop):
    """sRGB decoding, factors and albedo, in a uniform white room."""
    grey = quad(
        images=[{"uri": uri(png(1, bytes([188, 128, 64])), "image/png")}],
        textures=[{"source": 0}],
        materials=[{"pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0}, "baseColorFactor": [1, 0.5, 1, 1],
            "metallicFactor": 0, "roughnessFactor": 1}}],
    )
    room = dict(hdri=str(shop.sky(1)), bounces=2, floor_radius=0)
    _, at = shop.render(shop.file("paint.gltf", grey), room, spp=64)
    linear = [((c / 255 + 0.055) / 1.055) ** 2.4 for c in (188, 128, 64)]
    linear[1] *= 0.5
    # The dielectric layer adds a few percent of white over the paint.
    seen = at(32, 32)
    for got, want in zip(seen, linear):
        assert want - 0.03 < got < want + 0.08, (seen, linear)
    print("PASS colour space and factors", [round(c, 3) for c in seen])


def instances(shop):
    """A shape used 90,000 times is stored once and looks the same as copies."""
    side = 300
    nodes = [{"mesh": 0, "translation": [(i % side - side / 2) * 2.5, (i // side - side / 2) * 2.5, 0]}
             for i in range(side * side)]
    data = struct.pack(f"<{3 * side * side}f", *(x for node in nodes for x in node["translation"]))
    model = quad(nodes=[{
        "mesh": 0, "name": "field",
        "extensions": {"EXT_mesh_gpu_instancing": {"attributes": {"TRANSLATION": 3}}},
    }])
    model["buffers"].append({"uri": uri(data), "byteLength": len(data)})
    model["bufferViews"].append({"buffer": 1, "byteLength": len(data)})
    model["accessors"].append({"bufferView": 3, "componentType": 5126, "count": side * side, "type": "VEC3"})
    room = dict(hdri=str(shop.sky(1)), bounces=2, floor_radius=0)
    many, a = shop.render(shop.file("field.gltf", model), room, spp=4)
    assert many["shapes"] == 1 and many["triangles"] == 2 * side * side, many
    few = quad(nodes=nodes[side * side // 2 + side // 2 - 1 : side * side // 2 + side // 2 + 2])
    few["scenes"] = [{"nodes": [0, 1, 2]}]
    _, b = shop.render(shop.file("few.gltf", few), room, spp=4)
    for x, y in ((32, 32), (32, 40), (20, 32)):
        near(a(x, y), b(x, y), 0.05, "instance")
    print(f"PASS {side * side} instances of one shape, update {many['update_ms']:.0f} ms")


def tolerant(shop):
    """What cannot be drawn is named. The rest of the scene still renders."""
    model = quad(**glowing())
    model["images"] = [{"uri": uri(b"not an image", "image/png")}]
    model["meshes"] += [
        {"primitives": [{"attributes": {"POSITION": 0}, "mode": 0}]},
        {"primitives": [{"attributes": {"POSITION": 9}}]},
        {"primitives": [{"attributes": {"POSITION": 0}, "indices": 3}]},
    ]
    # Indices that point past the vertices.
    data = struct.pack("<3H", 0, 1, 900)
    model["buffers"].append({"uri": uri(data), "byteLength": len(data)})
    model["bufferViews"].append({"buffer": 1, "byteLength": len(data)})
    model["accessors"].append({"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"})
    model["nodes"] += [{"mesh": 1}, {"mesh": 2}, {"mesh": 3}, {"mesh": 77}]
    model["scenes"] = [{"nodes": [0, 1, 2, 3, 4]}]
    status, at = shop.render(shop.file("damaged.gltf", model), dict(hdri=str(shop.sky(1)), floor_radius=0))
    assert len(status["notes"]) >= 3, status["notes"]
    assert max(at(32, 32)) > 0, at(32, 32)
    # Nothing at all to draw is the one thing that has no picture.
    text, _ = shop.render(shop.file("empty.gltf", quad(nodes=[{}])), shop.dark(), ok=False)
    assert "nothing to draw" in text, text
    # Straight down is a valid view, and so is a scene ten times past the old volume.
    big = quad(nodes=[{"mesh": 0, "scale": [40, 40, 40], "rotation": [-math.sqrt(0.5), 0, 0, math.sqrt(0.5)]}])
    _, at = shop.render(shop.file("ground.gltf", big), dict(hdri=str(shop.sky(1)), floor_radius=0),
                        camera={"eye": [0, 90000, 0], "target": [0, 0, 0], "fov": 28}, width=16, spp=256)
    near(at(8, 8), (1, 1, 1), 0.04, "white metal in a white room")
    print("PASS damaged parts are named and skipped:", *status["notes"], sep="\n  ")


def daylight(shop):
    """The sun comes from where the recipe says, and the default needs none."""
    ground = quad(
        nodes=[
            {"mesh": 0, "scale": [4, 4, 4], "rotation": [-math.sqrt(0.5), 0, 0, math.sqrt(0.5)]},
            {"mesh": 0, "scale": [0.4, 0.4, 0.4], "translation": [0, 0.4, 0]},
        ],
        scenes=[{"nodes": [0, 1]}],
    )
    model = shop.file("dial.gltf", ground)
    down = {"eye": [0, 9000, 0], "target": [0, 0, 0], "fov": 28}
    # From above, +Z is towards the bottom of the picture. The board spans X.
    # A sun from +Z throws its shadow towards -Z, the top.
    for azimuth, dark, lit in ((0, (32, 25), (32, 39)), (180, (32, 39), (32, 25))):
        sky = dict(azimuth=azimuth, elevation=35)
        _, at = shop.render(model, dict(sky=sky, bounces=3), spp=32, camera=down)
        shadow, sun = at(*dark), at(*lit)
        assert sum(shadow) < 0.5 * sum(sun), (azimuth, shadow, sun)
        assert shadow[2] / shadow[0] > 1.3 * sun[2] / sun[0], ("sky light is blue", shadow, sun)
    print("PASS sun direction and blue shadows")


def furnace(shop):
    """Dust that absorbs nothing cannot change a uniformly lit room."""
    # Haze fills the bounds of the scene. A second square behind the camera
    # puts all the air between them in the picture.
    deep = dict(nodes=[{"mesh": 0}, {"mesh": 0, "translation": [0, 0, 6]}], scenes=[{"nodes": [0, 1]}])
    white = quad(materials=[{"pbrMetallicRoughness": {
        "baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 1}}],
        **deep)
    model = shop.file("room.gltf", white)
    for forward in (0, 0.7):
        haze = dict(density=0.15, forward=forward)
        _, at = shop.render(model, dict(hdri=str(shop.sky(1)), haze=haze, bounces=32, floor_radius=0), width=48, spp=128)
        total = [sum(at(x, y)[k] for x in range(48) for y in range(48)) / 48**2 for k in range(3)]
        near(total, (1, 1, 1), 0.02, f"furnace {forward}")
    # Dust that absorbs everything leaves exp(-density * distance) of a light.
    sign = shop.file("beacon.gltf", quad(**{**glowing(), **deep, "images": [{"uri": uri(png(1, b"\xff" * 3), "image/png")}]}))
    black = dict(density=0.25, color=[0, 0.5, 1])
    _, clear = shop.render(sign, shop.dark(8), spp=64)
    _, dusty = shop.render(sign, dict(shop.dark(8), haze=black), spp=256)
    ratio = [d / c for d, c in zip(dusty(32, 32), clear(32, 32))]
    assert abs(ratio[0] - math.exp(-0.25 * 4)) < 0.03, ratio
    assert ratio[0] < ratio[1] < ratio[2] < 1, ratio
    print("PASS haze furnace and extinction", [round(x, 3) for x in ratio])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        shop = Shop(folder)
        for test in (textures, tint, instances, tolerant, daylight, furnace):
            test(shop)
    print("PASS model files, daylight and haze")

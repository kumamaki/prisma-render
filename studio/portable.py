"""Build one texture set per material and preserve instancing across shapes."""

import math
import re
import struct
from pathlib import Path

import export
import photo
from model import require, tokens, LIMIT


def texture(m):
    """Encode a single worker Texture without sending a full lighting setup."""
    yield from photo.texture_parameters(m)
    for key in ("color", "roughness", "normal", "height"):
        yield photo.asset(m[key]) if key in m else "-"


class Bake:
    def __init__(self, session, settings, tile):
        self.tile = tile
        self.requests = session.request
        self.parts = {}
        self.charts = {}
        self.images = []
        self.maps = settings.get("textures", {})
        list(photo.settings(settings, session.model.materials))
        for i, p in enumerate(session.model.objects):
            if self.maps.get(p.material):
                self.parts.setdefault(p.material, {}).setdefault(p.shape, i)

    def image(self, data):
        require(
            len(data) + sum(map(len, self.images)) < 96 * LIMIT,
            "maps exceed GLB budget",
        )
        self.images.append(data)
        return dict(index=len(self.images) - 1)

    def prepare(self, materials):
        for mat in materials:
            key = mat["name"]
            if key not in self.parts:
                continue
            source = self.maps[key]
            pbr = mat["pbrMetallicRoughness"]
            if (
                source.get("pattern", "plain") == "plain"
                and "color" in source
                and not {"roughness", "normal", "height"} & source.keys()
            ):
                raw = Path(source["color"]).read_bytes()
                header = re.match(rb"P6\s+(\d+)\s+(\d+)\s+255\n", raw)
                require(header, "expected P6 RGB8 color map")
                w, h = map(int, header.groups())
                pixels = raw[header.end() :]
                require(
                    0 < w <= 4096 and 0 < h <= 4096 and len(pixels) == w * h * 3,
                    "bad PPM dimensions",
                )
                pbr["baseColorTexture"] = self.image(export.png(w, pixels, h))
                continue
            indices = list(self.parts[key].values())
            faces = [
                struct.unpack_from("<I", self.requests(f"mesh {i}"), 4)[0]
                for i in indices
            ]
            side = math.ceil(math.sqrt(sum(faces))) * self.tile
            require(0 < side <= 4096, "atlas exceeds 4096, lower --tile")
            opts = list(texture(source))
            raw = self.requests(
                tokens(["bake", self.tile, side, *opts, len(indices), *indices])
            )
            plane = side * side * 3
            require(len(raw) == 3 * plane + 48 * sum(faces), "incomplete atlas")
            color, mr, norm = [
                self.image(export.png(side, raw[i * plane : (i + 1) * plane]))
                for i in range(3)
            ]
            pbr.update(
                baseColorFactor=[1, 1, 1, 1],
                baseColorTexture=color,
                metallicRoughnessTexture=mr,
                roughnessFactor=1,
            )
            mat["normalTexture"] = norm
            offset = 0
            for shape, count in zip(self.parts[key], faces):
                self.charts[shape, key] = (
                    side,
                    offset,
                    raw[3 * plane + 48 * offset : 3 * plane + 48 * (offset + count)],
                )
                offset += count

    def primitive(self, part, mesh, accessor):
        key = part.material
        shape = part.shape
        if "height" in self.maps[key]:
            mesh = self.requests(
                tokens(
                    ["relief", self.parts[key][shape], *texture(self.maps[key])]
                )
            )
        n, f, bounds, data = export.unpack(mesh)
        pos = data[: 12 * n]
        normals = data[12 * n : 24 * n]
        indices = data[24 * n :]
        attrs = {}
        result = dict(attributes=attrs)
        if (shape, key) in self.charts:
            side, start, tan = self.charts[shape, key]
            tile = self.tile
            uv = bytearray()
            for i in range(start, start + f):
                x = i % (side // tile) * tile + 1.5
                y = i // (side // tile) * tile + 1.5
                uv.extend(
                    struct.pack(
                        "<6f",
                        x / side,
                        y / side,
                        (x + tile - 3) / side,
                        y / side,
                        x / side,
                        (y + tile - 3) / side,
                    )
                )
            offsets = [i * 12 for (i,) in struct.iter_unpack("<I", indices)]
            pos, normals = [
                b"".join(a[i : i + 12] for i in offsets) for a in (pos, normals)
            ]
            n = 3 * f
            attrs["TANGENT"] = accessor(tan, "VEC4", n, 34962)
        else:
            src = self.maps[key]
            a, b = ["xyz".index(c) for c in src.get("plane", "xz")]
            scale = 1000 / src.get("scale_mm", 50)
            uv = b"".join(
                struct.pack("<ff", 0.5 + p[a] * scale, 0.5 - p[b] * scale)
                for p in struct.iter_unpack("<fff", pos)
            )
            result["indices"] = accessor(indices, "SCALAR", 3 * f, 34963, 5125)
        attrs.update(
            POSITION=accessor(pos, "VEC3", n, 34962, min=bounds[:3], max=bounds[3:]),
            NORMAL=accessor(normals, "VEC3", n, 34962),
            TEXCOORD_0=accessor(uv, "VEC2", n, 34962),
        )
        return result

    def embed(self, doc, buf):
        if not self.images:
            return
        doc.update(images=[], textures=[])
        for i, data in enumerate(self.images):
            doc["textures"].append(dict(source=i))
            doc["images"].append(
                dict(bufferView=len(doc["bufferViews"]), mimeType="image/png")
            )
            doc["bufferViews"].append(
                dict(buffer=0, byteOffset=len(buf), byteLength=len(data))
            )
            buf.extend(data)
            buf.extend(bytes(-len(buf) % 4))
        doc["buffers"][0]["byteLength"] = len(buf)

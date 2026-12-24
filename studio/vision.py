"""First-hit review and silhouette-based modelling. No generated pixels in the mesh."""

from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
import re
import struct
from statistics import median
import zlib

from model import require, tokens, number


def coverage(session, width=192, side=False, fov=None):
    c = session.model.camera
    if side:
        x, y, z, a, b, d = c[:6]
        c = [a + z - d, y, d - x + a, *c[3:]]
    raw = session.request(tokens(["coverage", width, *c[:6], c[9] if fov is None else fov]))
    names = session.model.names()
    size = 2 if len(names) < 65536 else 4
    require(isinstance(raw, bytes) and len(raw) == width * width * size, "invalid coverage buffer")
    ids = memoryview(raw).cast("H" if size == 2 else "I")
    counts = Counter(ids)
    by_name = {key: counts[i + 1] for i, key in enumerate(names)}
    mask = bytearray(int(x != 0) for x in ids)
    edges = (
        sum(mask[:width])
        + sum(mask[-width:])
        + sum(mask[width:-width:width])
        + sum(mask[2 * width - 1 : -width : width])
    )
    return mask, dict(
        width=width,
        visible_pixels=sum(mask),
        border_pixels=edges,
        first_hits=by_name,
        hidden=[k for k, v in by_name.items() if not v],
        mask_sha256=sha256(mask).hexdigest(),
    )


def bounds(mask, w, h):
    rows = [i for i in range(h) if any(mask[i * w : i * w + w])]
    if not rows:
        return None
    left = min(mask.index(1, y * w, y * w + w) % w for y in rows)
    right = max(mask.rindex(1, y * w, y * w + w) % w for y in rows)
    return left, rows[0], right, rows[-1]


def normalize(mask, w, h, side=160):
    box = bounds(mask, w, h)
    out = bytearray(side * side)
    if box is None:
        return out
    x0, y0, x1, y1 = box
    scale = max(x1 - x0 + 1, y1 - y0 + 1) / side
    xs = [math.floor((x + 0.5 - side / 2) * scale + (x0 + x1 + 1) / 2) for x in range(side)]
    for y in range(side):
        yy = math.floor((y + 0.5 - side / 2) * scale + (y0 + y1 + 1) / 2)
        if y0 <= yy <= y1:
            for x, xx in enumerate(xs):
                if x0 <= xx <= x1:
                    out[y * side + x] = mask[yy * w + xx]
    return out


def iou(a, b):
    require(len(a) == len(b), "mask sizes differ")
    common = sum(x & y for x, y in zip(a, b))
    return common / max(1, sum(a) + sum(b) - common)


def pixels(path, limit=32 << 20):
    if isinstance(path, bytes):
        data = path
    else:
        with Path(path).open("rb") as f:
            data = f.read(limit + 1)
    require(len(data) <= limit, "image exceeds byte budget")
    match = re.match(rb"P6\s+(\d+)\s+(\d+)\s+255(?:\r\n|\s)", data)
    if match:
        w, h = map(int, match.groups())
        ch, raw = 3, data[match.end() :]
    elif data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 33:
        from gltf_import import decode_image_bytes

        pos = 8
        header = False
        while pos < len(data):
            require(pos + 12 <= len(data), "short PNG chunk")
            length, tag = struct.unpack_from(">I4s", data, pos)
            end = pos + 8 + length
            require(end + 4 <= len(data), "truncated PNG chunk")
            require(
                zlib.crc32(data[pos + 4 : end]) == struct.unpack_from(">I", data, end)[0],
                "PNG checksum mismatch",
            )
            if tag == b"IHDR":
                require(not header and pos == 8 and length == 13, "invalid PNG header")
                header = True
            pos = end + 4
            if tag == b"IEND":
                break
        require(header and tag == b"IEND" and pos == len(data), "incomplete PNG")
        w, h = struct.unpack_from(">II", data, 16)
        require(1 <= w * h <= 4096**2, "PNG exceeds pixel budget")
        try:
            w, h, ch, _, raw, encoded = decode_image_bytes(data)
        except (zlib.error, struct.error, IndexError) as e:
            raise ValueError("invalid PNG") from e
        require(not encoded, "use non-interlaced PNG")
    elif data.startswith(b"\xff\xd8"):
        try:
            from PIL import Image, ImageOps
        except ImportError as e:
            raise ValueError("JPEG needs optional Pillow; use RGB PNG or P6 instead") from e
        from io import BytesIO

        with Image.open(BytesIO(data), formats=["JPEG"]) as image:
            require(image.width * image.height <= 4096**2, "JPEG exceeds pixel budget")
            x = ImageOps.exif_transpose(image).convert("RGB")
            w, h = x.size
            ch, raw = 3, x.tobytes()
    else:
        raise ValueError("use PNG, P6, or JPEG with optional Pillow")
    require(
        1 <= w * h <= 4096**2 and ch in (3, 4) and len(raw) == w * h * ch, "invalid reference size"
    )
    return w, h, ch, raw, sha256(data).hexdigest()


class Reference:
    def __init__(self, path, threshold=32):
        number(threshold, 1, 255)
        w, h, ch, raw, self.digest = pixels(path)
        self.w, self.h = w, h
        require(w >= 8 and h >= 8, "reference too small")
        # Subsample very large inputs before Python per-pixel operations.
        step = math.ceil(max(w, h) / 1024)
        coords = range(0, w, step)
        self.w, self.h = len(coords), len(range(0, h, step))
        corners = [0, ch * (w - 1), ch * w * (h - 1), ch * (h * w - 1)]
        bg = [median(raw[i + c] for i in corners) for c in range(3)]
        self.alpha = ch == 4 and any(raw[i + 3] < 128 for i in corners)
        self.mask = bytearray()
        rgb = [0, 0, 0]
        for y in range(0, h, step):
            for x in coords:
                i = (y * w + x) * ch
                fg = (
                    raw[i + 3] >= 128
                    if self.alpha
                    else max(abs(raw[i + c] - bg[c]) for c in range(3)) > threshold
                )
                self.mask.append(int(fg))
                if fg:
                    for c in range(3):
                        rgb[c] += raw[i + c]
        area = sum(self.mask)
        require(8 <= area < 0.99 * len(self.mask), "provide a contrasting background or alpha mask")
        self.srgb = [x / area for x in rgb]

        def linear(x):
            return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

        self.color = [round(linear(x / 255), 6) for x in self.srgb]
        self.box = bounds(self.mask, self.w, self.h)
        self.mask_sha256 = sha256(self.mask).hexdigest()
        self.normalized = normalize(self.mask, self.w, self.h)

    def rows(self):
        w = self.w
        for y in range(self.box[3], self.box[1] - 1, -1):
            row = self.mask[y * w : y * w + w]
            require(1 in row, "disconnected silhouette: crop to one subject")
            yield row.index(1), row.rindex(1)

    def bitmap(self):
        x0, y0, x1, y1 = self.box
        w, h = x1 - x0 + 1, y1 - y0 + 1
        factor = min(1, 192 / max(w, h))
        nx, ny = round(w * factor), round(h * factor)
        require(min(nx, ny) >= 2, "silhouette too narrow")
        xs = [x0 + int((i + 0.5) * w / nx) for i in range(nx)]
        return [
            "".join(str(self.mask[(y0 + int((j + 0.5) * h / ny)) * self.w + x]) for x in xs)
            for j in range(ny)
        ]

    def aspect(self):
        x0, y0, x1, y1 = self.box
        return (x1 - x0 + 1) / (y1 - y0 + 1)

    def model(self, height=150, mode="lathe", depth=None, side=None):
        number(height, 1, 2000)
        require(mode in ("lathe", "loft", "hull", "inflate"), "choose lathe, loft, hull or inflate")
        require(not side or mode == "hull", "use --mode hull with a side image")
        require(
            depth is None or (not side and mode != "lathe"),
            "depth ratio requires a single-view loft, inflate or hull",
        )
        depth = number(0.65 if depth is None else depth, 0.05, 4)
        width = self.aspect() * height
        span = max(height, width)
        if mode in ("hull", "inflate"):
            z = side.aspect() * height if side else width * depth
            part = dict(
                shape=mode,
                material="finish",
                size=[width, height, z],
                front=self.bitmap(),
                resolution=96,
            )
            if side:
                part["side"] = side.bitmap()
            span = max(span, z)
        else:
            part = self.profile(height, mode, depth)
        distance = min(4800, span * 9)
        fov = math.degrees(2 * math.atan(0.6 * span / distance))
        return dict(
            version=1,
            parts={"subject": part},
            materials={"finish": dict(color=self.color, metal=0, rough=0.42)},
            camera=dict(eye=[0, height / 2, distance], target=[0, height / 2, 0], fov=fov),
        )

    def profile(self, height, mode, depth):
        rows = list(self.rows())
        require(len(rows) >= 5, "subject is too short")
        mm = height / len(rows)
        center = (self.box[0] + self.box[2]) / 2
        levels = min(96, len(rows))
        profile = []
        for i in range(levels):
            span = rows[i * len(rows) // levels : (i + 1) * len(rows) // levels]
            left = median(v[0] for v in span)
            right = median(v[1] for v in span)
            radius = (right - left + 1) * mm / 2
            y = i * height / (levels - 1)
            if mode == "lathe":
                profile.append([radius, y])
            else:
                profile.append([y, ((left + right) / 2 - center) * mm, 0, radius, radius * depth])
        part = dict(shape=mode, material="finish", profile=profile, sides=64)
        if mode == "lathe":
            part["smooth"] = True
        return part


def topology(session):
    """Weld equal positions across seams and count oriented edge incidence once per shape."""
    import export

    cache = {}
    defects = {}
    for i, obj in enumerate(session.model.objects):
        if obj.shape not in cache:
            n, f, _, body = export.unpack(session.request(f"mesh {i}"))
            ids = {}
            welded = [
                ids.setdefault(v, len(ids)) for v in struct.iter_unpack("<3f", body[: 12 * n])
            ]
            edges = Counter()
            for a, b, c in struct.iter_unpack("<3I", body[24 * n :]):
                a, b, c = welded[a], welded[b], welded[c]
                edges[a, b] += 1
                edges[b, c] += 1
                edges[c, a] += 1
            boundary = sum(v for (a, b), v in edges.items() if (b, a) not in edges)
            repeated = sum(v > 1 for v in edges.values())
            cache[obj.shape] = dict(boundary_edges=boundary, repeated_directed_edges=repeated)
        d = cache[obj.shape]
        if any(d.values()):
            defects[obj.name] = d
    return defects


def review(session, reference=None, width=192, deep=False, side=None, fov=None):
    mask, result = coverage(session, width, fov=fov)
    info = session.inspection()
    floor = info["bounds_mm"][1]
    result.update(
        bounds_mm=info["bounds_mm"],
        isolated=info["isolated_aabbs"],
        floor_offset_mm=floor,
        triangles=info["triangles"],
    )
    issues = []
    if not result["visible_pixels"]:
        issues.append("empty_view")
    if result["border_pixels"]:
        issues.append("touches_frame")
    if abs(floor) > 0.05:
        issues.append("below_ground" if floor < 0 else "above_ground")
    if deep:
        result["edge_warnings"] = topology(session)
    if reference:
        result.update(
            reference_sha256=reference.digest,
            reference_mask_sha256=reference.mask_sha256,
            reference_mask="alpha" if reference.alpha else "corner_median",
            silhouette_iou=iou(reference.normalized, normalize(mask, width, width)),
        )
    if side:
        side_mask, stats = coverage(session, width, side=True, fov=fov)
        if not stats["visible_pixels"] or stats["border_pixels"]:
            issues.append("check_side_framing")
        result.update(
            side_reference_sha256=side.digest,
            side_reference_mask_sha256=side.mask_sha256,
            side_mask_sha256=stats["mask_sha256"],
            side_silhouette_iou=iou(side.normalized, normalize(side_mask, width, width)),
        )
    result["warnings"] = issues
    return result


def frame(session, ground=False):
    """Fit the bounds and then refine occupancy by actual first-hit rays."""
    from cli import edit

    current = session.model.data
    lo = session.stats["bounds_mm"][:3]
    hi = session.stats["bounds_mm"][3:]
    if ground:
        changes = {}
        for k, node in current["parts"].items():
            if "parent" not in node:
                require(
                    not ({"motion", "mirror"} & node.keys() or "spin" in node.get("repeat", {})),
                    "ground the animated/mirrored root manually",
                )
                x, y, z = node.get("pos", [0, 0, 0])
                changes["parts." + k] = dict(node, pos=[x, y - lo[1], z])
        current = edit(current, changes)
        session.update(current, session.time)
        lo, hi = session.stats["bounds_mm"][:3], session.stats["bounds_mm"][3:]
    target = [(a + b) / 2 for a, b in zip(lo, hi)]
    cam = current["camera"]
    direction = [a - b for a, b in zip(cam["eye"], cam["target"])]
    radius = math.dist(lo, hi) / 2
    d = 1.08 * radius / math.sin(math.radians(cam["fov"]) * 0.5)
    best = None
    for _ in range(5):
        eye = [a + v * d / math.hypot(*direction) for a, v in zip(target, direction)]
        data = edit(current, {"camera": dict(cam, eye=eye, target=target)})
        session.update(data, session.time)
        mask, r = coverage(session, 128)
        box = bounds(mask, 128, 128)
        if not box or r["border_pixels"]:
            d *= 1.2
            continue
        size = max(box[2] - box[0] + 1, box[3] - box[1] + 1) / 128
        error = abs(size - 0.82)
        if best is None or error < best[0]:
            best = error, data
        if error < 0.02:
            break
        d *= max(0.6, size / 0.82)
    require(best is not None, "could not frame subject")
    session.update(best[1], session.time)
    return best[1]

"""Python authoring API. Only the standard library; output is ordinary Studio JSON."""

import json
import math
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def brush(center, radii, carve=False):
    return dict(center=center, radii=radii, carve=carve)


def key(time, pos, rot):
    return dict(time=time, pos=pos, rot=rot)


class Scene:
    def __init__(self, eye=(138, 120, 350), target=(0, 75, 0), fov=33):
        self.parts = {}
        self.materials = {}
        self.data = dict(
            version=1,
            parts=self.parts,
            materials=self.materials,
            camera=dict(eye=eye, target=target, fov=fov),
        )

    def material(self, name, preset=None, **options):
        if name in self.materials:
            raise ValueError("duplicate material: " + name)
        if preset is not None:
            options["preset"] = preset
        self.materials[name] = options
        return name

    def group(self, name, **pose):
        if name in self.parts:
            raise ValueError("duplicate node: " + name)
        self.parts[name] = pose
        return name

    def part(self, name, shape, material, **options):
        return self.group(name, shape=shape, material=material, **options)

    def sculpt(self, name, material, brushes, blend=0, resolution=36, **pose):
        return self.part(
            name, "sculpt", material, brushes=brushes, blend=blend, resolution=resolution, **pose
        )

    def bottle(
        self,
        name,
        glass,
        cap,
        height=150,
        diameter=70,
        thickness=3,
        liquid=None,
        fill=0.68,
        drops=0,
        seed=9,
        **pose,
    ):
        """Hollow lathed vessel, sealed liquid insert and seeded surface droplets."""
        r, h, t = diameter / 2, height, thickness
        if not (
            0 < t < min(0.13 * r, 0.08 * h)
            and 0 < fill <= 1
            and type(drops) is int
            and 0 <= drops <= 1500
        ):
            raise ValueError("invalid wall, fill or droplet count")
        self.group(name, **pose)
        profile = [
            [0.86 * r, 0],
            [0.96 * r, t * 0.33],
            [r, 1.5 * t],
            [r, 0.68 * h],
            [0.985 * r, 0.715 * h],
            [0.92 * r, 0.745 * h],
            [0.46 * r, 0.80 * h],
            [0.38 * r, 0.825 * h],
            [0.38 * r, 0.9 * h],
            [0.38 * r - t, 0.9 * h],
            [0.38 * r - t, 0.82 * h],
            [0.46 * r - t, 0.80 * h - t],
            [0.92 * r - t, 0.745 * h - t],
            [r - t, 0.68 * h],
            [r - t, 2 * t],
            [0.86 * r - t, 1.6 * t],
        ]
        self.part(name + "_shell", "lathe", glass, profile=profile, smooth=True, parent=name)
        self.part(
            name + "_cap",
            "cylinder",
            cap,
            radius=0.43 * r,
            height=0.135 * h,
            bevel=min(t / 2, 0.04 * h),
            pos=[0, 0.9325 * h, 0],
            sides=72,
            parent=name,
        )
        self.part(
            name + "_ring",
            "torus",
            cap,
            radius=0.417 * r,
            tube=t * 0.38,
            pos=[0, 0.865 * h, 0],
            sides=72,
            parent=name,
        )
        if liquid is not None:
            level = 2 * t + (0.68 * h - 2 * t) * fill
            self.part(
                name + "_fill",
                "lathe",
                liquid,
                parent=name,
                smooth=True,
                profile=[
                    [0.83 * r - t, 1.65 * t],
                    [r - 1.04 * t, 2 * t],
                    [r - 1.04 * t, level],
                    [0.94 * r - t, level - min(0.2 * t, 0.2 * (level - 2 * t))],
                ],
            )
        rng = random.Random(seed)
        for i in range(drops):
            a = rng.uniform(-math.pi, math.pi)
            size = r * rng.uniform(0.012, 0.055)
            rad = r + 0.36 * size
            self.part(
                f"{name}_dew{i}",
                "sphere",
                glass,
                radius=size,
                sides=10,
                pos=[rad * math.sin(a), rng.uniform(0.15 * h, 0.66 * h), rad * math.cos(a)],
                parent=name,
            )
        return name

    def character(
        self,
        name,
        skin,
        fabric,
        hair,
        eyes,
        shoes,
        smile=0.65,
        wave=True,
        skirt=True,
        strands=18,
        **pose,
    ):
        """A stylized articulated studio figurine, local height about 170 mm."""
        if not (-1 <= smile <= 1 and type(strands) is int and 0 <= strands <= 120):
            raise ValueError("invalid expression or strand count")
        self.group(name, **pose)

        def node(s):
            return name + "_" + s

        def oval(s, parent, m, center, radii):
            return self.sculpt(node(s), m, [brush(center, radii)], parent=parent, resolution=22)

        pelvis = self.group(node("hips"), parent=name, pos=[0, 79, 0])
        spine = self.group(node("spine"), parent=pelvis, pos=[0, 7, 0])
        self.sculpt(
            node("jacket"),
            fabric,
            [brush([0, 11, 0], [17, 21, 12]), brush([0, 26, 0], [22, 13, 12])],
            blend=5,
            parent=spine,
        )
        self.part(node("neck"), "cylinder", skin, radius=7, height=11, parent=spine, pos=[0, 40, 0])
        head = self.group(node("head"), parent=spine, pos=[0, 61, 0], rot=[0, -6, -3])
        self.sculpt(
            node("face"),
            skin,
            [
                brush([0, 0, 0], [20, 22, 19]),
                brush([0, -7, 4], [16, 15, 16]),
                brush([0, -4, 19], [2.3, 3, 2.6]),
            ],
            blend=1.9,
            resolution=44,
            parent=head,
        )
        self.sculpt(
            node("hair"),
            hair,
            [
                brush([0, 6, -4], [21.8, 20, 20]),
                brush([-8, 14, 8], [14, 8, 10]),
                brush([11, 12, 8], [11, 8, 9]),
                brush([0, 21, -12], [12, 12, 12]),
            ],
            blend=3,
            parent=head,
        )
        for i in range(strands):
            side = 1 if i % 2 else -1
            u = i / max(1, strands)
            path = [
                [side * (7 + u * 4), 21, 3 - u * 8],
                [side * (17 + u * 2), 14, 8 - u * 12],
                [side * (20 + u * 2), 3, 6 - u * 15],
                [side * (18 + u * 2), -9 - 6 * u, 4 - u * 16],
            ]
            self.part(
                node("lock" + str(i)), "sweep", hair, path=path, smooth=True, radius=0.68, sides=7, parent=head
            )
        self.part(
            node("mouth"),
            "sweep",
            eyes,
            radius=0.66,
            parent=head,
            sides=10,
            path=[[i, -10 + smile * 2 * (i / 5) ** 2, 19.74 - 0.036 * i * i] for i in range(-5, 6)],
        )
        for side, tag in [(-1, "L"), (1, "R")]:
            oval("eye" + tag, head, eyes, [side * 7.6, -0.9, 17.96], [1.85, 3.15, 1.65])
            oval("ear" + tag, head, skin, [side * 19, -4, 0], [3.2, 5, 3.8])
            self.part(
                node("brow" + tag),
                "sweep",
                hair,
                parent=head,
                radius=0.83,
                smooth=True,
                path=[[side * 5, 5.6, 17.9], [side * 8, 6.7, 16.9], [side * 11, 6, 15.2]],
            )
            upper = self.group(
                node("arm" + tag),
                parent=spine,
                pos=[side * 18, 27, 0],
                rot=[0, 0, side * (66 if side == 1 and wave else 14)],
            )
            oval("sleeve" + tag, upper, fabric, [0, -12, 0], [7.2, 18, 7.2])
            opts = dict(pos=[0, -26, 0], rot=[-13, 0, side * 3])
            if wave and side == 1:
                opts = dict(
                    motion=[
                        key(t, [0, -26, 0], [-13, 0, angle])
                        for t, angle in [(0, 88), (0.4, 122), (0.8, 88), (1.2, 122), (1.6, 88)]
                    ]
                )
            arm = self.group(node("elbow" + tag), parent=upper, **opts)
            oval("forearm" + tag, arm, skin, [0, -10, 0], [5.2, 15, 5.2])
            oval("hand" + tag, arm, skin, [0, -25, 0], [6.3, 8, 5.8])
            oval("thumb" + tag, arm, skin, [-side * 5, -23, 2.3], [2.75, 4.6, 2.45])
            thigh = self.group(node("leg" + tag), parent=pelvis, pos=[side * 9, 0, 0])
            oval("thigh" + tag, thigh, fabric, [0, -15, 0], [8.5, 21, 9])
            shin = self.group(node("knee" + tag), parent=thigh, pos=[0, -33, 0])
            oval("calf" + tag, shin, skin, [0, -16, 0], [6.7, 22, 7])
            oval("boot" + tag, shin, shoes, [0, -38, 4], [8.7, 8, 14.5])
            self.part(
                node("sole" + tag),
                "box",
                shoes,
                parent=shin,
                pos=[0, -44.3, 4],
                size=[17.6, 3.4, 28],
                corner=7,
                bevel=1,
            )
        if skirt:
            self.part(
                node("skirt"),
                "cloth",
                fabric,
                parent=pelvis,
                pattern="skirt",
                pos=[0, 13, 0],
                width=37,
                drop=35,
                flare=1.8,
                columns=38,
                rows=12,
                floor=-90,
                acceleration=[380, -3000, 440],
                obstacles=[[0, -8, 0, 18]],
            )
        return name

    def save(self, path):
        payload = json.dumps(self.data, allow_nan=False, separators=(",", ":")).encode()
        if len(payload) > 1024 * 1024:
            raise ValueError("scene exceeds 1 MiB")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("xb") as f:
            f.write(payload)

    def render(self, path, width=512, spp=8, photo=None, time=0, *, device="cpu"):
        """Render the current in-memory scene without writing a source file."""
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "scene.json"
            self.save(src)
            cmd = [
                ROOT / "prisma",
                "render",
                src,
                "--out",
                path,
                "--width",
                str(width),
                "--spp",
                str(spp),
                "--time",
                str(time),
                "--device",
                device,
            ]
            if photo is not None:
                cmd.extend(["--photo", photo])
            result = subprocess.run(cmd, stdout=subprocess.PIPE, check=False)
            data = json.loads(result.stdout)
            if not data.get("ok") or result.returncode:
                raise ValueError(data.get("error", "render failed"))
            return data


def orbit(camera, seconds=4, degrees=360, keys=17):
    """Generate a Studio --camera path, preserving elevation and target."""
    if (
        not 0 < seconds <= 3600
        or type(keys) is not int
        or not 2 <= keys <= 128
        or not math.isfinite(degrees)
    ):
        raise ValueError("invalid orbit")
    target = camera["target"]
    x, y, z = [a - b for a, b in zip(camera["eye"], target)]
    frames = []
    for i in range(keys):
        u = i / (keys - 1)
        a = math.radians(u * degrees)
        delta = [x * math.cos(a) + z * math.sin(a), y, z * math.cos(a) - x * math.sin(a)]
        frames.append(
            dict(
                time=u * seconds,
                eye=[a + b for a, b in zip(target, delta)],
                target=list(target),
                fov=camera["fov"],
            )
        )
    return frames


def bounce(scene, bodies, seconds=1, fps=30, restitution=0.64, floor=0):
    """Bake local, equal-density sphere collisions to editable rigid motion tracks.

    bodies maps unparented sphere names to initial velocities in mm/s.
    """
    frames = round(seconds * fps)
    if not (
        1 <= frames <= 127 and 1 <= fps <= 120 and 0 <= restitution <= 1 and 1 <= len(bodies) <= 64
    ):
        raise ValueError("invalid motion budget")
    names = list(bodies)
    nodes = [scene.parts[k] for k in names]
    if any(
        p.get("shape") != "sphere" or {"parent", "motion", "repeat", "mirror"} & p.keys()
        for p in nodes
    ):
        raise ValueError("use single unparented spheres")
    points = [list(p.get("pos", [0, 0, 0])) for p in nodes]
    velocities = [list(bodies[k]) for k in names]
    radii = [p["radius"] for p in nodes]
    if any(r <= 0 for r in radii) or any(len(v) != 3 for v in velocities):
        raise ValueError("invalid sphere or velocity")
    tracks = [[] for _ in nodes]
    # Ensure a fast centre cannot cross a diameter between contacts.
    fastest = max(math.hypot(*v) for v in velocities) + 9810 * seconds
    substeps = max(4, math.ceil(fastest * 2 / (fps * min(radii))))
    if substeps * frames * len(nodes) ** 2 > 12000000:
        raise ValueError("motion budget exceeded")
    dt = 1 / (fps * substeps)
    for f in range(frames + 1):
        for i, p in enumerate(points):
            tracks[i].append(key(f / fps, p.copy(), nodes[i].get("rot", [0, 0, 0])))
        if f == frames:
            break
        for _ in range(substeps):
            for i, p in enumerate(points):
                v = velocities[i]
                v[1] -= 9810 * dt
                for k in range(3):
                    p[k] += v[k] * dt
            for i, p in enumerate(points):
                for j in range(i):
                    q = points[j]
                    dist = math.dist(p, q)
                    overlap = radii[i] + radii[j] - dist
                    if overlap <= 0:
                        continue
                    normal = [(a - b) / dist for a, b in zip(p, q)] if dist > 0 else [1, 0, 0]
                    vi, vj = velocities[i], velocities[j]
                    speed = sum((a - b) * n for a, b, n in zip(vi, vj, normal))
                    impulse = -(1 + restitution) * min(0, speed)
                    share = radii[j] ** 3 / (radii[i] ** 3 + radii[j] ** 3)
                    for k, n in enumerate(normal):
                        p[k] += overlap * n * share
                        q[k] -= overlap * n * (1 - share)
                        vi[k] += impulse * n * share
                        vj[k] -= impulse * n * (1 - share)
            for i, p in enumerate(points):
                if p[1] < floor + radii[i]:
                    p[1] = floor + radii[i]
                    velocities[i][1] = abs(velocities[i][1]) * restitution
    for node, track in zip(nodes, tracks):
        node.pop("pos", None)
        node.pop("rot", None)
        node["motion"] = track


def lighting(camera, span, floor=(0.36, 0.395, 0.44)):
    """Three camera-relative area lights and a seamless cyclorama, in mm."""
    if not 2 <= span <= 1200:
        raise ValueError("tabletop light span must be 2..1200 mm")
    target = camera["target"]
    dx, _, dz = [a - b for a, b in zip(camera["eye"], target)]
    yaw = math.atan2(dx, dz)
    cfg = json.loads((ROOT / "examples/create/softbox.json").read_text())
    cfg["floor"] = list(floor)
    cfg["sweep"] = dict(angle=math.degrees(yaw), start=span * 1.5, radius=span * 0.8)
    cfg["lights"] = []
    for x, y, z, w, h, power in [
        (-1.32, 1.12, 0.81, 0.94, 1.6, [9.1, 8.4, 7.5]),
        (1.58, 0.74, -0.76, 0.62, 1.46, [9.8, 10.6, 11.9]),
        (0.76, 0.85, 1.74, 0.95, 1.32, [2.4, 2.25, 2.0]),
    ]:
        offset = [x * math.cos(yaw) + z * math.sin(yaw), y, z * math.cos(yaw) - x * math.sin(yaw)]
        cfg["lights"].append(
            dict(
                pos=[a + b * span for a, b in zip(target, offset)],
                target=list(target),
                size=[w * span, h * span],
                radiance=power,
            )
        )
    return cfg

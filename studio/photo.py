"""Photographic render options. Only a render request may name local assets."""

import os
from pathlib import Path

from model import count, fields, number, require, vector


def asset(path):
    require(isinstance(path, str) and path and "\0" not in path, "invalid asset path")
    file = Path(path)
    require(
        file.is_file() and file.stat().st_size <= 128 << 20,
        "missing or oversized asset: " + path,
    )
    return os.fsencode(file).hex()


def settings(options, materials):
    fields(
        options,
        "",
        "hdri rotation gain lights floor floor_radius floor_rough sweep marble focal_mm f_stop focus_mm ev bounces textures denoise shadow_catcher",
    )
    env = asset(options["hdri"]) if "hdri" in options else "-"
    lights = options.get("lights", [])
    require(isinstance(lights, list) and len(lights) <= 16, "expected up to 16 lights")
    yield env
    yield number(options.get("rotation", 0), -360, 360)
    yield number(options.get("gain", 1), 0, 100)
    yield from vector(options.get("floor", [0.4, 0.4, 0.4]), 3, 0, 1)
    yield number(options.get("floor_radius", 10000), 0, 100000)
    yield number(options.get("floor_rough", 0.55), 0, 1)
    if "sweep" in options:
        sweep = options["sweep"]
        fields(sweep, "angle start radius")
        yield number(sweep["angle"], -360, 360)
        yield number(sweep["start"], 1, 5000)
        yield number(sweep["radius"], 1, 5000)
    else:
        yield from (0, 0, 0)
    for key in ("marble", "denoise", "shadow_catcher"):
        flag = options.get(key, False)
        require(type(flag) is bool, "expected boolean " + key)
        yield int(flag)
    yield number(options["focal_mm"], 8, 500) if "focal_mm" in options else 0
    yield number(options["f_stop"], 0.7, 128) if "f_stop" in options else 0
    yield number(options["focus_mm"], 1, 100000) if "focus_mm" in options else 0
    yield number(options.get("ev", 0), -12, 12)
    yield count(options.get("bounces", 7), 1, 32)
    yield len(lights)
    for light in lights:
        fields(light, "pos target size radiance")
        yield from vector(light["pos"])
        yield from vector(light["target"])
        yield from vector(light["size"], 2, 0.1, 10000)
        yield from vector(light["radiance"], 3, 0, 1000)
    maps = options.get("textures", {})
    require(
        isinstance(maps, dict) and maps.keys() <= materials.keys(),
        "invalid texture slot",
    )
    for name in materials:
        m = maps.get(name, {})
        fields(
            m,
            "",
            "pattern color roughness normal height scale_mm displacement_mm plane",
        )
        pattern = m.get("pattern", "plain")
        patterns = ("plain", "wood", "brushed", "glaze", "foam", "liquid", "concrete")
        require(pattern in patterns, "unknown texture pattern")
        yield patterns.index(pattern)
        plane = m.get("plane", "xz")
        require(plane in ("xy", "xz", "yz"), "invalid texture plane")
        yield ("xy", "xz", "yz").index(plane)
        yield number(m.get("scale_mm", 50), 0.01, 5000)
        yield number(m.get("displacement_mm", 0), -100, 100)
        require(
            ("height" in m) == ("displacement_mm" in m),
            "height and displacement_mm must be paired",
        )
        for key in ("color", "roughness", "normal", "height"):
            yield asset(m[key]) if key in m else "-"

"""Validated shape parameters. Native dynamics use the node's local frame."""

from model import count, fields, number, require, tokens, vector

COMMON = "parent pos rot repeat motion"
FORCES = " acceleration obstacles start duration"


def tick(obj, time):
    start = number(obj.get("start", 0), -4, 3600)
    duration = number(obj.get("duration", 4), 0, 600)
    return round(min(duration, max(0, time - start)) * 120)


def workload(obj, time):
    kind = obj.get("shape")
    if kind == "sculpt":
        return len(obj["brushes"]) * obj.get("resolution", 36) ** 3
    if kind in ("hull", "inflate"):
        return 4 * obj.get("resolution", 80) ** 3
    if kind == "cloth":
        return (1 + tick(obj, time)) * obj.get("columns", 24) * obj.get("rows", 16) * 30
    if kind == "liquid":
        return (1 + tick(obj, time)) * obj.get("lattice", 5) ** 3 * 180 + obj.get(
            "resolution", 48
        ) ** 3
    return 0


def record(obj, time):
    kind = obj["shape"]
    if kind in ("hull", "inflate"):
        fields(
            obj,
            "shape material size front",
            COMMON + (" side resolution" if kind == "hull" else " resolution"),
        )
        args = [kind, count(obj.get("resolution", 80), 8, 512), *vector(obj["size"], 3, 0.1)]
        for view in ("front", "side"):
            if view not in obj:
                args.append(0)
                continue
            rows = obj[view]
            require(isinstance(rows, list) and 2 <= len(rows) <= 4096, "invalid hull height")
            require(
                all(
                    isinstance(row, str)
                    and 2 <= len(row) <= 4096
                    and len(row) == len(rows[0])
                    and set(row) <= {"0", "1"}
                    for row in rows
                ),
                "invalid hull mask",
            )
            args.extend([len(rows), *rows])
        return tokens(args)
    if kind == "sculpt":
        fields(obj, "shape material brushes", COMMON + " blend resolution")
        brushes = obj["brushes"]
        require(isinstance(brushes, list) and brushes, "expected one or more brushes")
        args = [
            kind,
            count(obj.get("resolution", 36), 8, 512),
            number(obj.get("blend", 0), 0),
            len(brushes),
        ]
        for b in brushes:
            fields(b, "center radii", "carve")
            carve = b.get("carve", False)
            require(type(carve) is bool, "expected boolean carve")
            args.extend([*vector(b["center"]), *vector(b["radii"], 3, 0.01), int(carve)])
        return tokens(args)
    if kind == "cloth":
        fields(
            obj, "shape material floor width drop", COMMON + FORCES + " columns rows pattern flare"
        )
        size = count(obj.get("columns", 24), 6, 512)
    else:
        fields(
            obj,
            "shape material floor width pitch",
            COMMON + FORCES + " lattice velocity resolution",
        )
        size = count(obj.get("resolution", 48), 8, 512)
    ticks = tick(obj, time)
    balls = obj.get("obstacles", [])
    require(isinstance(balls, list), "expected a list of spheres")
    args = [
        kind,
        size,
        ticks,
        number(obj["floor"]),
        *vector(obj.get("acceleration", [0, -9810, 0]), 3, -20000, 20000),
        len(balls),
    ]
    for ball in balls:
        require(isinstance(ball, list) and len(ball) == 4, "expected obstacle [x,y,z,radius]")
        args.extend([*vector(ball[:3]), number(ball[3], 0.01)])
    width = number(obj["width"], 1)
    if kind == "cloth":
        patterns = ("sheet", "flag", "skirt")
        require(obj.get("pattern", "sheet") in patterns, "choose sheet, flag or skirt")
        pattern = patterns.index(obj.get("pattern", "sheet"))
        args.extend(
            [
                count(obj.get("rows", 16), 3, 512),
                pattern,
                width,
                number(obj["drop"], 1),
                number(obj.get("flare", 1), 0.2, 4),
            ]
        )
    else:
        args.extend(
            [
                count(obj.get("lattice", 5), 2, 48),
                number(obj["pitch"], 1, 1000),
                width,
                *vector(obj.get("velocity", [0, 0, 0])),
            ]
        )
    return tokens(args)

"""Sample fixed-topology cloth as GLB morph targets, retaining the source recipe."""

from model import count, number, require
from export import glb, unpack


def bake(session, seconds, keys):
    number(seconds, 1 / 120, 4)
    count(keys, 2, 33)
    require(session.time == 0, "bake cloth from --time 0")
    require(keys - 1 <= seconds * 120, "more keys than simulation steps")
    model = session.model
    data = model.data
    parts = data["parts"]
    require(
        not any(p.get("shape") == "liquid" for p in parts.values()),
        "liquid topology changes; render frames or export a single pose",
    )
    cloth = {
        obj.name: i
        for i, obj in enumerate(model.objects)
        if parts[obj.name.split("[", 1)[0]].get("shape") == "cloth"
    }
    require(cloth, "no cloth in the scene")
    times = [i * seconds / (keys - 1) for i in range(keys)]
    base = {}
    poses = {name: [] for name in cloth}
    budget = 0
    for name, i in cloth.items():
        raw = session.request(f"mesh {i}")
        n, _, _, v = unpack(raw)
        budget += 24 * n * keys
        require(budget < 1 << 32, "reduce the number of cloth keys or vertices")
        base[name] = (n, v)
    try:
        for t in times[1:]:
            session.update(data, t, skip_unchanged=True)
            for name, i in cloth.items():
                n, v = base[name]
                other, _, _, body = unpack(session.request(f"mesh {i}"))
                require(
                    n == other and v[n * 24 :] == body[n * 24 :],
                    "cloth topology changed; cannot bake this motion",
                )
                poses[name].append(body[: n * 24].tobytes())
    finally:
        session.update(data, 0)
    return glb(model, lambda i: session.request(f"mesh {i}"), poses=poses, times_s=times)

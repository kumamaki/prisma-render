"""Exercise active-scene KHR_lights_punctual interchange with public fixtures."""

import json
import math
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_assets_gltf import FIXTURES, find_khronos_validator_runner, validate_glb_structural
from gltf_export_ir import export_scene_glb
from gltf_import import GltfError, load_gltf

KEY = "KHR_lights_punctual"


def lamp(index, **transform):
    return dict(extensions={KEY: {"light": index}}, **transform)


def roundtrip(tmp, name, doc):
    source = tmp / (name + ".gltf")
    source.write_text(json.dumps(doc))
    scene = load_gltf(source)
    data = export_scene_glb(scene)
    target = tmp / (name + ".glb")
    target.write_bytes(data)
    runner = find_khronos_validator_runner()
    if runner:
        report = json.loads(subprocess.check_output([*runner, str(target)]))
        assert report["errors"] == 0 and report["warnings"] == 0, report
    assert load_gltf(target).summary()["lights"] == scene.summary()["lights"]
    return scene, validate_glb_structural(data, name)


def check_static(tmp):
    lights = [
        dict(type="point", color=[0.8, 0.2, 0.4], intensity=42, range=3.5),
        dict(type="directional", name="Sun"),
        dict(type="spot", spot={"innerConeAngle": 0.2, "outerConeAngle": 0.5}),
    ]
    rotation = [0, math.sin(math.pi / 8), 0, math.cos(math.pi / 8)]
    matrix = [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 2, 1]
    doc = dict(
        asset={"version": "2.0"}, scene=0, scenes=[{"nodes": [2, 3]}, {"nodes": [1]}],
        extensionsUsed=[KEY], extensionsRequired=[KEY],
        extensions={KEY: {"lights": [dict(type="point"), *lights]}},
        nodes=[
            lamp(3, name="Key", rotation=rotation, translation=[1, 2, 3]),
            lamp(0, name="Inactive"),
            dict(name="Rig", scale=[2, 1, 1], children=[0, 4]),
            lamp(2, name="Sun", matrix=matrix),
            lamp(1, name="Fill", children=[5]),
            lamp(1, name="Rim", translation=[-1, 0, 0]),
        ],
    )
    scene, output = roundtrip(tmp, "rig", doc)
    assert not scene.warnings and scene.summary()["lights"] == 4
    assert output["extensions"][KEY]["lights"] == lights
    assert output["extensionsUsed"] == output["extensionsRequired"] == [KEY]
    nodes = output["nodes"]
    by_name = {n["name"]: n for n in nodes}
    assert {nodes[i]["name"] for i in output["scenes"][0]["nodes"]} == {"Sun", "Rig"}
    assert "Inactive" not in by_name
    assert [nodes[i]["name"] for i in by_name["Rig"]["children"]] == ["Key", "Fill"]
    assert by_name["Sun"] == lamp(1, name="Sun", matrix=matrix)
    assert by_name["Rig"]["scale"] == [2, 1, 1]
    assert by_name["Key"] == lamp(2, name="Key", rotation=rotation, translation=[1, 2, 3])
    assert nodes[by_name["Fill"]["children"][0]] == by_name["Rim"]
    assert by_name["Fill"]["extensions"] == by_name["Rim"]["extensions"] == {KEY: {"light": 0}}


def check_invalid(tmp):
    point = dict(type="point")
    for index, light in [
        (-1, point), (False, point), (7, point), (0, dict(type="area")),
        (0, dict(type="point", range=0)), (0, dict(type="directional", intensity=-1)),
        (0, dict(type="point", color=[2, 0, 1])), (0, dict(type="spot")),
        (0, dict(type="spot", spot={"innerConeAngle": 0.6, "outerConeAngle": 0.4})),
    ]:
        doc = dict(
            asset={"version": "2.0"}, scenes=[{"nodes": [0]}], nodes=[lamp(index)],
            extensionsUsed=[KEY], extensions={KEY: {"lights": [light]}},
        )
        path = tmp / "bad.gltf"
        path.write_text(json.dumps(doc))
        try:
            load_gltf(path)
        except GltfError:
            continue
        raise AssertionError((index, light))


def check_animation(tmp):
    # A mesh and a light share the animated translation of the root.
    data = (FIXTURES / "BoxAnimated.glb").read_bytes()
    end = 20 + struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:end])
    (tmp / "box.bin").write_bytes(data[end + 8:])
    doc["buffers"][0]["uri"] = "box.bin"
    doc["extensionsUsed"] = [KEY]
    doc["extensions"] = {KEY: {"lights": [dict(type="point")]}}
    doc["nodes"][0]["children"].append(len(doc["nodes"]))
    doc["nodes"].append(lamp(0, translation=[0, 1, 0]))
    scene, output = roundtrip(tmp, "animated", doc)
    assert "extensionsRequired" not in output and output["animations"]
    assert scene.summary()["lights"] == 1
    assert any(KEY in w and "node[0].translation" in w and "static" in w for w in scene.warnings)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check_static(Path(directory))
        check_animation(Path(directory))
        check_invalid(Path(directory))
    print("PASS punctual lights, shared instances, local transforms and animation warning")

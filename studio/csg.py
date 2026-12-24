"""Optional constructive geometry. Only boolean nodes load the native wheel."""

from model import fields, primitive, require, rotation, rotate, tokens, vector, ZERO
from export import unpack


def construct(obj, request):
    fields(obj, "shape material op left right", "parent pos rot motion repeat")
    try:
        import manifold3d as md
        import numpy as np
    except ImportError as error:
        raise ValueError("boolean nodes require studio/requirements-csg.txt") from error

    def operand(node, depth):
        require(depth <= 64, "CSG operations nested deeper than 64")
        require(isinstance(node, dict) and "shape" in node, "expected operand")
        if node["shape"] == "boolean":
            fields(node, "shape op left right", "pos rot")
            result = combine(node, depth)
        else:
            require(
                not ({"parent", "repeat", "motion", "material"} & node.keys()),
                "operand must be local",
            )
            record = primitive(dict(node, material="operand"))
            n, f, _, data = unpack(request("primitive " + record))
            require(f <= 1 << 22, "operand too large")
            # Export positions in metres; weld coincident hard-edge vertices
            # exactly, then map original indices to the compacted vertices.
            xyz = np.frombuffer(data, dtype="<f4", count=n * 3).reshape(-1, 3)
            faces = np.frombuffer(data, dtype="<u4", offset=n * 24).reshape(-1, 3)
            unique, ids = np.unique(xyz, axis=0, return_inverse=True)
            mesh = md.Mesh(
                np.ascontiguousarray(unique * 1000, dtype=np.float32),
                np.ascontiguousarray(ids.reshape(-1)[faces], dtype=np.uint32),
            )
            result = md.Manifold(mesh)
            require(
                result.status() == md.Error.NoError and not result.is_empty(),
                "non-manifold operand",
            )
        q = rotation(vector(node.get("rot", ZERO)))
        p = vector(node.get("pos", ZERO))
        cols = [rotate(q, axis) for axis in ([1, 0, 0], [0, 1, 0], [0, 0, 1])]
        return result.transform([list(row) for row in zip(*cols, p)])

    def combine(node, depth):
        op = node["op"]
        require(
            op in ("union", "difference", "intersection"), "unknown boolean operation"
        )
        a = operand(node["left"], depth + 1)
        b = operand(node["right"], depth + 1)
        result = a + b if op == "union" else a - b if op == "difference" else a ^ b
        require(
            result.status() == md.Error.NoError and not result.is_empty(),
            "empty or invalid boolean",
        )
        require(result.num_tri() <= 1 << 22, "CSG result too large")
        return result

    mesh = combine(obj, 0).to_mesh()
    xyz = mesh.vert_properties[:, :3]
    faces = mesh.tri_verts
    return tokens(
        [
            "indexed",
            0,
            len(xyz),
            len(faces),
            *xyz.ravel().tolist(),
            *faces.ravel().tolist(),
        ]
    )

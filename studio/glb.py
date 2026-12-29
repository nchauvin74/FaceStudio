"""Self-contained glTF 2.0 export of the neutral GNM avatar in meters (Y up)."""

import json
import struct
from pathlib import Path

import cv2
import numpy as np

from .assets import ROOT
from .avatar import Basis
from .hair_mesh import ribbons
from .lids import Lids
from .portrait import export_texture, hair_tone, shapes, strand_colors, strand_phase
from .renderer import material
from .texture import normals, render_layout


class Container:
    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []

    def blob(self, data, target=None):
        self.data.extend(bytes(-len(self.data) % 4))
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(data)}
        if target:
            view["target"] = target
        self.views.append(view)
        self.data.extend(data)
        return len(self.views) - 1

    def array(self, values, kind, component=5126, bounds=False):
        dtype = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[component]
        a = np.ascontiguousarray(values, dtype=dtype)
        target = None if kind == "MAT4" else (34963 if kind == "SCALAR" else 34962)
        accessor = {
            "bufferView": self.blob(a.tobytes(), target),
            "componentType": component,
            "type": kind,
            "count": len(a),
        }
        if bounds:
            accessor.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        self.accessors.append(accessor)
        return len(self.accessors) - 1

    def write(self, path, doc):
        self.data.extend(bytes(-len(self.data) % 4))
        doc.update(
            buffers=[{"byteLength": len(self.data)}],
            bufferViews=self.views,
            accessors=self.accessors,
        )
        raw = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
        raw += b" " * (-len(raw) % 4)
        with Path(path).open("wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(raw) + len(self.data)))
            f.write(struct.pack("<I4s", len(raw), b"JSON"))
            f.write(raw)
            f.write(struct.pack("<I4s", len(self.data), b"BIN\0"))
            f.write(self.data)


def export_strands(doc, glb, hair, head_center):
    """Approximate the directional strand layer with tapered double-sided strips."""
    geometry = ribbons(hair)
    if geometry is None:
        return
    position, n, tint, index = geometry
    color = np.clip(tint, 0, 1) ** 2.2
    attr = {
        "POSITION": glb.array(position.reshape(-1, 3) - head_center, "VEC3", bounds=True),
        "NORMAL": glb.array(n, "VEC3"),
        "COLOR_0": glb.array(color, "VEC3"),
    }
    prim = {"attributes": attr, "indices": glb.array(index.ravel(), "SCALAR", 5125), "material": 1}
    doc["materials"].append(
        {
            "name": "Hair",
            "doubleSided": True,
            "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.67},
        }
    )
    doc["meshes"].append({"name": "Hair strands", "primitives": [prim]})
    # GNM joint 1 is the skull. The node follows its rigid transform while
    # expressions continue to act only on the independent facial skin.
    doc["nodes"][2].setdefault("children", []).append(len(doc["nodes"]))
    doc["nodes"].append({"name": "Hair strands", "mesh": 1})


def export_lashes(doc, glb, lids, positions, offsets, age):
    """Keep the lashes on the head skin and drive them with the same shape keys."""
    _, curves, rotation = lids.pose(positions, age)
    xyz, indices = lids.ribbons(curves, rotation)
    color = np.repeat(lids.color, 2 * (lids.segments + 1), axis=0)
    primitive = {
        "attributes": {
            "POSITION": glb.array(xyz, "VEC3", bounds=True),
            "COLOR_0": glb.array(color**2.2, "VEC3"),
            "JOINTS_0": glb.array(np.tile([1, 0, 0, 0], (len(xyz), 1)), "VEC4", 5121),
            "WEIGHTS_0": glb.array(np.tile([1, 0, 0, 0], (len(xyz), 1)), "VEC4"),
        },
        "indices": glb.array(indices, "SCALAR", 5125),
        "material": len(doc["materials"]),
        "targets": [],
    }
    for delta in offsets:
        _, curves, rotation = lids.pose(positions + delta, age)
        moved, _ = lids.ribbons(curves, rotation)
        primitive["targets"].append({"POSITION": glb.array(moved - xyz, "VEC3", bounds=True)})
    doc["materials"].append(
        {
            "name": "Eyelashes",
            "doubleSided": True,
            "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.68},
        }
    )
    doc["meshes"][0]["primitives"].append(primitive)


def export(avatar, path):
    rig = Basis()
    positions, centers = rig.neutral(avatar.identity)
    hair = strand_colors(avatar.hair)
    if avatar.age:
        positions += shapes()[avatar.age > 0] * (abs(avatar.age) / 100)
        hair = hair.copy()
        hair[:, 3:6] = hair_tone(hair[:, 3:6], hair[:, :3], avatar.age, strand_phase(hair))
    ids, uv, faces = render_layout(rig.faces, rig.uv, rig.groups)
    lids = Lids(positions, subtle=avatar.lighting is not None) if avatar.refined else None
    rest = lids.pose(positions, avatar.age)[0] if lids is not None else positions
    n = normals(rest, rig.faces)[ids]
    colors = material(rig.groups, len(positions))
    colors[rig.groups["skin"] > 0] = 1
    colors[rig.groups["irises"] > 0] = avatar.iris
    colors[rig.groups["pupils"] > 0] = 0.025
    weights = rig.weights[ids].clip(0, 1)
    weights /= weights.sum(1, keepdims=True)
    joints = np.tile(np.arange(4), (len(ids), 1))
    joints[weights == 0] = 0
    glb = Container()
    attr = {
        "POSITION": glb.array(rest[ids], "VEC3", bounds=True),
        "NORMAL": glb.array(n, "VEC3"),
        "TEXCOORD_0": glb.array(uv, "VEC2"),
        "COLOR_0": glb.array(colors[ids] ** 2.2, "VEC3"),
        "JOINTS_0": glb.array(joints, "VEC4", 5121),
        "WEIGHTS_0": glb.array(weights, "VEC4"),
    }
    with np.load(ROOT / "assets" / "expressions.npz") as presets:
        names = presets.files
        coeff = np.stack([presets[k] for k in names])
    offsets = cv2.gemm(coeff, rig.expr.reshape(len(rig.expr), -1), 1, None, 0).reshape(
        len(names), -1, 3
    )
    targets = []
    for delta in offsets:
        if lids is not None:
            delta = lids.pose(positions + delta, avatar.age)[0] - rest
        targets.append({"POSITION": glb.array(delta[ids], "VEC3", bounds=True)})
    primitive = {
        "attributes": attr,
        "indices": glb.array(faces.ravel(), "SCALAR", 5123),
        "material": 0,
        "targets": targets,
    }
    mesh = {
        "name": "GNM Head",
        "primitives": [primitive],
        "weights": [0] * len(names),
        "extras": {"targetNames": names},
    }
    nodes = [{"name": "Face Studio", "mesh": 0, "skin": 0}]
    for i, parent in enumerate(rig.parents):
        t = centers[i] if parent < 0 else centers[i] - centers[parent]
        node = {"name": str(rig.names[i]), "translation": t.tolist()}
        children = (np.flatnonzero(rig.parents == i) + 1).tolist()
        if children:
            node["children"] = children
        nodes.append(node)
    inv = np.tile(np.eye(4, dtype="f"), (4, 1, 1))
    inv[:, 3, :3] = -centers  # column-major translation
    skin = {
        "name": "Head rig",
        "inverseBindMatrices": glb.array(inv, "MAT4"),
        "joints": [1, 2, 3, 4],
        "skeleton": 1,
    }
    ok, png = cv2.imencode(".png", export_texture(avatar)[:, :, ::-1])
    if not ok:
        raise ValueError("Could not encode the skin texture")
    image = {
        "name": "Captured skin",
        "mimeType": "image/png",
        "bufferView": glb.blob(png.tobytes()),
    }
    pbr = {"baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 0.76}
    doc = {
        "asset": {"version": "2.0", "generator": "Face Studio / GNM Head v4"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": nodes,
        "meshes": [mesh],
        "skins": [skin],
        "materials": [{"name": "Face", "pbrMetallicRoughness": pbr, "doubleSided": True}],
        "images": [image],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"wrapS": 33071, "wrapT": 33071}],
    }
    export_strands(doc, glb, hair, centers[1])
    if lids is not None:
        export_lashes(doc, glb, lids, positions, offsets, avatar.age)
    glb.write(path, doc)

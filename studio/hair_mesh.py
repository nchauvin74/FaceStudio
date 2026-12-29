"""Shared tapered strand geometry for the standard viewer and glTF export."""

import moderngl as gl
import numpy as np

from .appearance import align
from .groom import unit
from .portrait import HAIR_TONE
from .strand_field import ORIGIN, STEPS


def strand_mesh(hair, guide, phase=None):
    """Build continuous, indexed ribbons with two rails per control point."""
    strands = hair[guide].reshape(-1, STEPS, 11)
    center = strands[:, :, :3].reshape(-1, 3)
    n = unit(center - ORIGIN)
    t = unit(strands[:, :, 8:].reshape(-1, 3))
    across = unit(np.cross(n, t)).reshape(-1, STEPS, 3)
    # Parallel transport the root orientation through nearly radial bends.
    for j in range(1, STEPS):
        prev = across[:, j - 1]
        along = t[j::STEPS]
        transport = prev - (prev * along).sum(1, keepdims=True) * along
        across[:, j] = unit(transport + 0.28 * across[:, j])
    taper = np.float32([0.78, 1, 0.97, 0.89, 0.73, 0.50, 0.055])
    width = taper * np.sqrt(strands[:, :, 7]) * 0.00027
    offset = (across * width[:, :, None]).reshape(-1, 3)
    points = np.stack((center - offset, center + offset), axis=1).reshape(-1, 3)
    colors = strands[:, :, 3:6].reshape(-1, 3)
    if phase is not None:
        colors = np.column_stack((colors, phase[guide]))
    base = 2 * np.arange(len(center)).reshape(-1, STEPS)[:, :-1].reshape(-1, 1)
    faces = (base + [0, 2, 1, 1, 2, 3]).astype("u4").ravel()
    fibers = points, n.repeat(2, 0), colors.repeat(2, 0), faces
    coat = ribbons(hair[~guide], None if phase is None else phase[~guide])
    if coat is None:
        return fibers
    return (
        *[np.vstack((a, b)) for a, b in zip(coat[:3], fibers[:3])],
        np.concatenate((coat[3], faces + len(coat[0]))),
    )


def ribbons(hair, phase=None):
    # Shorter, wider strokes under the locks bridge the scalp to the
    # outer strands, particularly in a grazing view of the crown.
    stretch = np.linalg.norm(hair[:, 8:], axis=1)
    guide = stretch > 1.73
    if guide.any() and guide.sum() % STEPS == 0:
        return strand_mesh(hair, guide, phase)
    x, y, z = hair[:, :3].T
    temple = (abs(x) > 0.045) & (z > 0.065) & (y < 0.34)
    keep = (hair[:, 7] > 0.10) & ((stretch > 1.40) | ((hair[:, 7] > 0.49) & ~temple))
    parts = hair[keep]
    if not len(parts):
        return None
    center = parts[:, :3]
    normal = unit(center - np.float32([0, 0.312, 0.021]))
    tangent = unit(parts[:, 8:])
    side = unit(np.cross(normal, tangent))
    radius = parts[:, 6:7]
    fiber = stretch[keep, None] > 1.40
    extent = tangent * radius * np.where(fiber, 2.7, 2.35)
    width = side * radius * np.where(fiber, 0.35, 0.87) * np.sqrt(parts[:, 7:8])
    a = center - extent - normal * np.where(fiber, 0, np.minimum(0.004, 3 * radius))
    b = center + extent
    points = np.stack((a - width, a + width, b - width * 0.47, b + width * 0.47), axis=1).astype(
        "f"
    )
    # Sew consecutive samples of a curved lock. Require matching direction,
    # spacing and width so neighboring locks and tapered ends stay separate.
    delta = center[1:] - center[:-1]
    dist = np.linalg.norm(delta, axis=1)
    along = unit(delta)
    join = fiber[1:, 0] & fiber[:-1, 0] & (dist < 6.5 * radius[:-1, 0]) & (dist > radius[:-1, 0])
    join &= (np.sum(along * tangent[1:], 1) > 0.91) & (np.sum(along * tangent[:-1], 1) > 0.91)
    join &= np.sum(side[1:] * side[:-1], axis=1) > 0.75
    ids = np.flatnonzero(join)
    mid = 0.5 * (center[ids] + center[ids + 1])
    span = 0.5 * (width[ids] + width[ids + 1])
    seam = np.stack((mid - span, mid + span), axis=1)
    points[ids, 2:] = seam
    points[ids + 1, :2] = seam
    color = parts[:, 3:6].repeat(4, axis=0)
    color.reshape(-1, 4, 3)[~fiber[:, 0], :2] *= 0.72
    if phase is not None:
        color = np.column_stack((color, phase[keep].repeat(4)))
    indices = (4 * np.arange(len(parts))[:, None] + [0, 2, 1, 1, 2, 3]).astype("u4")
    return points.reshape(-1, 3), normal.repeat(4, 0), color, indices.ravel()


VERTEX = (
    """
#version 330
"""
    + HAIR_TONE
    + """
in vec3 vertex, normal, tint, strand;
uniform bool measuredHair;
uniform mat3 rotation, view;
uniform vec3 shift, center;
uniform vec2 scale;
out vec3 hairColor;
void main(){
    vec3 p=view*(rotation*vertex+shift-center);
    vec3 n=normalize(view*rotation*normal);
    float key=max(0.,dot(n,normalize(vec3(-.42,.74,.51))));
    float rim=pow(1.-abs(n.z),3.)*max(0.,n.y+.15);
    vec3 t = normalize(view*rotation*strand);
    vec3 halfDir = normalize(vec3(-.42,.62,1.));
    float along = dot(t,halfDir);
    float shine = .077*exp(-48.*pow(abs(along-.10),2.))
                + .042*exp(-18.*pow(abs(along+.18),2.));
    hairColor=tint*(.84+.27*key)+vec3(.94,.92,.9)*shine*(.27+.73*key)
             +vec3(.064,.057,.052)*rim;
    if(measuredHair){
        // The fitted colors already carry most of the broad light.
        hairColor=tint*(.89+.15*key)+vec3(.92,.83,.80)*shine*(.16+.26*key)
                 +vec3(.026,.023,.021)*rim;
    }
    hairColor=hairTone(hairColor,vertex);
    gl_Position=vec4(p.xy*scale,-p.z*1.7,1.-p.z*1.05);
}
"""
)
FRAGMENT = """
#version 330
in vec3 hairColor;
out vec4 frag;
void main(){frag=vec4(hairColor,1.);}
"""


class HairMesh:
    def __init__(self, ctx, geometry):
        positions, normals, colors, indices = geometry
        self.program = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        # Each triangle strip starts with a root-to-tip edge. Average the
        # tangents at shared rail vertices for continuous highlights.
        tangent = np.zeros_like(positions)
        strips = indices.reshape(-1, 6)[:, [0, 2, 1, 5]]
        d = unit(positions[strips[:, 2]] - positions[strips[:, 0]])
        for col in strips.T:
            np.add.at(tangent, col, d)
        self.vertices = ctx.buffer(
            np.column_stack((positions, normals, colors, unit(tangent))).astype("f")
        )
        self.indices = ctx.buffer(indices)
        self.vao = ctx.vertex_array(
            self.program,
            [(self.vertices, "3f 3f 3f 1f 3f", "vertex", "normal", "tint", "phase", "strand")],
            self.indices,
        )

    def render(self, scene):
        self.program["age"].value = scene.age / 100
        self.program["measuredHair"].value = scene.avatar.lighting is not None
        rotation, shift = align(scene.cranium_rest, scene.vertices[scene.cranium])
        self.program["rotation"].write(rotation.T.astype("f").tobytes())
        self.program["view"].write(scene.matrix.T.astype("f").tobytes())
        self.program["scale"].value = scene.scale
        self.program["shift"].value = tuple(shift)
        self.program["center"].value = tuple(scene.center)
        self.vao.render(gl.TRIANGLES)

    def release(self):
        for resource in (self.vao, self.indices, self.vertices, self.program):
            resource.release()

"""Live eyelash ribbons, with separate Gaussian segments for portrait output."""

import moderngl as gl
import numpy as np

from .motion import bind_history
from .splats import COMMON, FRAG

LASH_GAUSSIAN = (
    COMMON
    + """
in vec3 startPoint,endPoint,oldStart,oldEnd,tint;
in float radius;
void main(){
    vec3 p=.5*(startPoint+endPoint);
    vec2 d=screen(endPoint)-screen(startPoint);
    float extent=max(.00004,length(d)*.52*(1.-p.z*1.05)/pixels);
    projectSplat(p,d+vec2(.00001),vec2(extent,radius),.00016);
    rgb=tint;
    float width=radius*pixels/(1.-p.z*1.05);
    opacity=.64*min(1.,width/sqrt(width*width+.14));
    if(hasPrevious) {
        vec2 a=previousScreen(oldStart);
        vec2 b=previousScreen(oldEnd);
        centerDelta=.5*(a+b)-screen(p);
        localDelta=outerProduct((b-a)-d,d)*gl_PointSize/max(dot(d,d),.1);
    }
}
"""
)

MESH_VERT = """
#version 330
uniform vec2 scale;
in vec3 position,tint;
in float edge, density;
out float weight;
out vec3 rgb;
out float across;
void main(){
    gl_Position=vec4(position.xy*scale,-position.z*1.7-.00018,1.-position.z*1.05);
    rgb=tint;
    across=edge;
    weight=density;
}
"""
MESH_FRAG = """
#version 330
in vec3 rgb;
in float across;
in float weight;
out vec4 frag;
void main(){
    frag=vec4(rgb,weight*exp(-2.7*across*across));
}
"""


class LashPass:
    def __init__(self, ctx, lids):
        self.ctx = ctx
        self.lids = lids
        self.program = ctx.program(vertex_shader=MESH_VERT, fragment_shader=MESH_FRAG)
        n = lids.width.size * 2
        self.data = ctx.buffer(reserve=n * 8 * 4, dynamic=True)
        start = 2 * np.arange(lids.width.size).reshape(lids.width.shape)[:, :-1]
        self.ibo = ctx.buffer((start.reshape(-1, 1) + [0, 2, 1, 1, 2, 3]).astype("u4"))
        self.vao = ctx.vertex_array(
            self.program,
            [(self.data, "3f 3f 1f 1f", "position", "tint", "edge", "density")],
            self.ibo,
        )
        self.tint = np.repeat(lids.color, 2 * (lids.segments + 1), axis=0)
        self.edge = np.tile(np.float32([-1, 1]), n // 2)
        self.gaussian = ctx.program(vertex_shader=LASH_GAUSSIAN, fragment_shader=FRAG)
        self.samples = ctx.buffer(reserve=len(lids.color) * lids.segments * 16 * 4, dynamic=True)
        self.cloud = ctx.vertex_array(
            self.gaussian,
            [
                (
                    self.samples,
                    "3f 3f 3f 3f 3f 1f",
                    "startPoint",
                    "endPoint",
                    "oldStart",
                    "oldEnd",
                    "tint",
                    "radius",
                )
            ],
        )
        self.shading = np.column_stack(
            (
                np.repeat(lids.color, lids.segments, axis=0),
                (lids.width[:, :-1] * (0.87 - 0.36 * lids.lower[:, None])).ravel(),
            )
        )

    def splat(self, scene, fb, motion, p):
        self.ctx.enable(gl.PROGRAM_POINT_SIZE)
        self.gaussian["scale"].value = scene.scale
        self.gaussian["pixels"].value = scene.scale[0] * fb.size[0] * 0.5
        past = motion.lashes if motion is not None and motion.valid else None
        bind_history(self.gaussian, motion if past is not None else None)
        old = past if past is not None else p
        points = np.column_stack(
            (
                p[:, :-1].reshape(-1, 3),
                p[:, 1:].reshape(-1, 3),
                old[:, :-1].reshape(-1, 3),
                old[:, 1:].reshape(-1, 3),
                self.shading,
            )
        )
        self.samples.write(points.astype("f"))
        self.cloud.render(gl.POINTS)
        self.ctx.disable(gl.PROGRAM_POINT_SIZE)

    def render(self, scene, fb, motion):
        ctx = self.ctx
        p = (scene.lash_points - scene.center) @ scene.matrix.T
        ctx.enable(gl.DEPTH_TEST | gl.BLEND)
        ctx.blend_func = (gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
        fb.depth_mask = False
        if scene.splats:
            self.splat(scene, fb, motion, p)
        else:
            self.mesh(scene, fb, p)
        fb.depth_mask = True
        ctx.disable(gl.BLEND)

    def mesh(self, scene, fb, p):
        self.program["scale"].value = scene.scale
        delta = np.gradient(p[:, :, :2], axis=1)
        perp = np.stack((-delta[:, :, 1], delta[:, :, 0]), axis=2)
        perp /= np.maximum(np.linalg.norm(perp, axis=2, keepdims=True), 1e-8)
        radius = self.lids.width
        # Analytic subpixel coverage avoids dotted lashes on a single-sample FBO.
        pixels = scene.scale[0] * fb.size[0] * 0.5
        width = np.sqrt((1.75 * radius) ** 2 + (0.97 / pixels) ** 2)
        alpha = (1.66 * radius / width) * (1.0 - 0.38 * self.lids.lower[:, None])
        d = np.zeros_like(p)
        d[:, :, :2] = perp * width[:, :, None]
        positions = np.stack((p - d, p + d), axis=2).reshape(-1, 3)
        self.data.write(
            np.column_stack((positions, self.tint, self.edge, alpha.ravel().repeat(2))).astype("f")
        )
        self.vao.render(gl.TRIANGLES)

    def release(self):
        for resource in (
            self.vao,
            self.ibo,
            self.data,
            self.program,
            self.cloud,
            self.samples,
            self.gaussian,
        ):
            resource.release()

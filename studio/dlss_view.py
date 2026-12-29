"""Display complete neural frames at the renderer's own cadence, including hair."""

import moderngl as gl
import numpy as np

from .dlss_assets import SIZE
from .motion import MotionHistory, NativeReadback
from .reproject import capture_frame, pose_key
from .video import compatible

FRAG = """
#version 330
in vec2 uv;
out vec4 frag;
uniform vec2 extent;
uniform sampler2D original, enhanced;
uniform sampler2D geometry;
uniform int inspection;
uniform float amount;
void main() {
    vec2 p = (uv - .5) * extent;
    vec2 st = p + .5;
    if(inspection!=0) {
        vec3 guide=texture(geometry,st).xyz;
        vec3 color=vec3(0.);
        if(inspection==1){
            float mag=length(guide.xy);
            float hue=mag>.01 ? atan(-guide.y,guide.x)/6.2831853 : 0.;
            vec3 wheel=clamp(abs(fract(hue+vec3(0.,.66667,.33333))*6.-3.)-1.,0.,1.);
            color=(.19+.81*wheel)*sqrt(1.-exp(-.20*max(mag-.005,0.)));
        } else {
            // Stretch the portrait's depth range for inspection only.
            color=vec3(.30*(1.-guide.z)+.74*smoothstep(.34,.64,1.-guide.z));
        }
        frag=vec4(max(abs(p.x),abs(p.y))<=.5 ? color : vec3(0.),1.);
        return;
    }
    vec3 rgb = mix(texture(original, st).rgb, texture(enhanced, st).rgb, amount);
    // Extend the portrait backdrop across a wide or tall panel without stretching the face.
    float edge = max(abs(p.x), abs(p.y));
    float fade = smoothstep(.495, .60, edge);
    vec3 bg = mix(vec3(.078,.087,.117),vec3(.24,.256,.29),exp(-5.*dot(p,p)));
    frag = vec4(mix(rgb, bg, fade), 1.);
}
"""


class DlssPass:
    def __init__(self, ctx, vert, *, native=False):
        self.prog = ctx.program(vertex_shader=vert, fragment_shader=FRAG)
        self.prog["original"].value = 0
        self.prog["enhanced"].value = 1
        self.prog["geometry"].value = 2
        self.screen = ctx.vertex_array(self.prog, [])
        size = (SIZE, SIZE)

        def color():
            image = ctx.texture(size, 3)
            image.repeat_x = image.repeat_y = False
            return image

        self.enhanced = color()
        depth = ctx.depth_renderbuffer(size)
        self.motion = MotionHistory(ctx, SIZE) if native else None
        self.readback = None if native else NativeReadback(SIZE, geometry=False)
        # Keep display, inference and the next rendered pose in distinct targets.
        self.targets = [
            ctx.framebuffer(
                [color(), ctx.texture(size, 4, dtype="f4")] if native else [color()], depth
            )
            for _ in range(3)
        ]
        self.reset()

    def reset(self):
        if self.motion is not None:
            self.motion.valid = False
        self.index = 0
        self.reference = self.last_key = self.timing = None
        self.pending = []

    def _receive(self, worker):
        result = worker.take()
        if result is not None and self.pending and result.source is self.pending[0][0]:
            self.enhanced.write(np.ascontiguousarray(result.rgb[::-1]))
            self.reference, self.timing, self.index = self.pending.pop(0)
            return result
        return None

    def draw(self, scene, fb, worker, strength, inspection=0):
        key = pose_key(scene)
        tracked = key[0] is not None
        result = self._receive(worker)

        if result is not None and self.pending:
            # A second pose is already in flight. Show the completed one
            # before another full-resolution readback can delay its swap.
            scene.update()
        elif (
            scene.vertices is not None
            and len(self.pending) < len(self.targets) - 1
            and worker.available()
            and key != self.last_key
        ):
            previous = self.pending[-1][0] if self.pending else self.reference
            index = (self.index + len(self.pending) + 1) % len(self.targets)
            target = self.targets[index]
            frame = capture_frame(scene, target, tracked, self.motion, self.readback)
            # Inference often completes during the GPU read. Present it now
            # and let the worker start the next pose without an extra redraw.
            if result is None and self.pending:
                result = self._receive(worker)
            if self.motion is not None and not compatible(previous, frame):
                frame.guides[:, :, :2] = 0
                if self.motion.valid:
                    target.color_attachments[1].write(np.ascontiguousarray(frame.guides[::-1]))
            if worker.offer(frame):
                if self.motion is not None:
                    self.motion.commit(scene, target.size[0])
                self.pending.append((frame, scene.pending_timing, index))
                self.last_key = key

        # Never mix the returned pixels with a different pose. In particular, count
        # swaps against the submitted pose's timestamp, not the current tracker tick.
        if scene.vertices is None or self.reference is None or self.reference.tracked != tracked:
            scene.draw(fb)
            return None

        self.display(scene, fb, strength, inspection)
        return result

    def display(self, scene, fb, strength, inspection=0):
        scene.drawn_timing = self.timing
        w, h = fb.size
        fb.use()
        scene.ctx.viewport = 0, 0, w, h
        scene.ctx.disable(gl.DEPTH_TEST | gl.BLEND | gl.CULL_FACE)
        self.targets[self.index].color_attachments[0].use(0)
        self.enhanced.use(1)
        if self.motion is not None:
            self.targets[self.index].color_attachments[1].use(2)
        self.prog["inspection"].value = inspection
        scale = min(w / 0.30, h / 0.345) * 0.345
        self.prog["extent"].value = (w / scale, h / scale)
        self.prog["amount"].value = strength
        self.screen.render(gl.TRIANGLES, vertices=3)

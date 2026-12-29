"""Camera texture and dense GLR overlay rendered directly on the display GPU."""

import moderngl as gl
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QSizePolicy

from .tracking import metadata

_IMAGE_VERTEX = """
#version 330
out vec2 uv;
void main() {
    vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    uv = vec2(corner.x, 1.0 - corner.y);
    gl_Position = vec4(2.0 * corner - 1.0, 0., 1.);
}
"""
_IMAGE_FRAGMENT = """
#version 330
uniform sampler2D camera;
uniform bool mirror;
in vec2 uv;
out vec4 color;
void main() {
    vec2 sampleUV = vec2(mirror ? 1.-uv.x : uv.x, uv.y);
    color = vec4(texture(camera, sampleUV).bgr, 1.);
}
"""
_POINTS_VERTEX = """
#version 330
uniform vec2 pixels;
uniform bool mirror;
uniform float diameter;
in vec2 xy;
void main() {
    vec2 pos = (xy + 0.5) / pixels * 2. - 1.;
    gl_Position = vec4(mirror ? -pos.x : pos.x, -pos.y, 0., 1.);
    gl_PointSize = diameter;
}
"""
_POINTS_FRAGMENT = """
#version 330
out vec4 color;
uniform bool dots;
void main() {
    if (dots && length(gl_PointCoord - 0.5) > 0.5) discard;
    color = dots ? vec4(.79,1.,.87,1.) : vec4(.48,.85,.69,.83);
}
"""


class CameraView(QOpenGLWidget):
    def __init__(self):
        super().__init__()
        self.frame = self.prediction = None
        self.mirror = self.overlay = True
        self.message = "Starting up"
        defs = metadata("glr")["signatures"][0]["tasks"][0]["landmarks"]
        self.edges = np.uint32([[e["first"], e["second"]] for e in defs["connectivity"]])
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def initializeGL(self):
        ctx = self.ctx = gl.create_context(require=330)
        self.texture = None
        self.image = ctx.program(vertex_shader=_IMAGE_VERTEX, fragment_shader=_IMAGE_FRAGMENT)
        self.blit = ctx.vertex_array(self.image, [])
        self.overlay_program = ctx.program(
            vertex_shader=_POINTS_VERTEX, fragment_shader=_POINTS_FRAGMENT
        )
        self.points = ctx.buffer(reserve=729 * 2 * 4, dynamic=True)
        attrs = [(self.points, "2f", "xy")]
        self.lines = ctx.vertex_array(self.overlay_program, attrs, ctx.buffer(self.edges))
        self.dots = ctx.vertex_array(self.overlay_program, attrs)
        self.dirty = True

    def submit(self, frame, p):
        self.frame = frame
        self.prediction = p
        self.dirty = True
        self.update()

    def paintGL(self):
        ctx = self.ctx
        fb = ctx.detect_framebuffer(self.defaultFramebufferObject())
        fb.use()
        ctx.disable(gl.BLEND | gl.DEPTH_TEST | gl.CULL_FACE)
        ctx.clear(0.039, 0.051, 0.067, 1.0)
        if self.frame is None:
            painter = QPainter(self)
            painter.setPen(QColor("#acb8c3"))
            painter.drawText(
                self.rect().adjusted(32, 0, -32, 0), Qt.AlignCenter | Qt.TextWordWrap, self.message
            )
            painter.end()
            return
        h, w = self.frame.shape[:2]
        width, height = fb.size
        fit = min(width / w, height / h)
        a, b = round(w * fit), round(h * fit)
        ctx.viewport = ((width - a) // 2, (height - b) // 2, a, b)
        if self.dirty:
            if self.texture is None or self.texture.size != (w, h):
                if self.texture is not None:
                    self.texture.release()
                self.texture = ctx.texture((w, h), 3)
                self.texture.repeat_x = self.texture.repeat_y = False
            self.texture.write(self.frame)
            if self.prediction is not None:
                self.points.write(np.ascontiguousarray(self.prediction.points, dtype="f4"))
            self.dirty = False
        self.texture.use(0)
        self.image["mirror"].value = self.mirror
        self.blit.render(gl.TRIANGLES, vertices=3)
        if self.overlay and self.prediction is not None:
            ctx.enable(gl.PROGRAM_POINT_SIZE | gl.BLEND)
            ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
            prog = self.overlay_program
            prog["mirror"].value = self.mirror
            prog["pixels"].value = w, h
            prog["diameter"].value = max(2.2 * self.devicePixelRatioF(), fit * 2.4)
            prog["dots"].value = False
            self.lines.render(gl.LINES)
            prog["dots"].value = True
            self.dots.render(gl.POINTS)
            ctx.disable(gl.PROGRAM_POINT_SIZE | gl.BLEND)

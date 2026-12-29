"""Geometry history shared by the opaque head, skin and hair velocity shaders."""

import ctypes
import sys

import numpy as np

# No projection jitter. Pixel offsets here are centered and Y-up until the
# fragment stage converts them to the D3D top-left coordinate convention.
PREVIOUS = """
uniform bool hasPrevious;
uniform sampler2D previousSurface;
uniform float oldPixels;
vec3 previousVertex(int id) {
    return texelFetch(previousSurface, ivec2(id%256,id/256),0).xyz;
}
vec2 previousScreen(vec3 p) {
    return oldPixels * p.xy / (1. - 1.05*p.z);
}
"""

GUIDES = """
layout(location=1) out vec4 guides;
vec4 geometryGuides(vec2 delta, float alpha) {
    // Convert current -> previous offset to D3D pixels. Blend with the
    // same coverage as RGB, including translucency and the portrait fade.
    return vec4(delta.x, -delta.y, gl_FragCoord.z, alpha);
}
"""


class NativeReadback:
    """Read both attachments while the tracker and DLSS threads keep running.

    The Windows OpenGL calls via WinDLL release the Python interpreter lock
    during driver waits. The render target is bound by HeadRenderer.draw.
    """

    def __init__(self, size, *, geometry=True):
        self.rgb = np.empty((size, size, 3), np.uint8)
        self.guides = np.empty((size, size, 4), np.float32) if geometry else None
        self.gl = None
        if sys.platform == "win32":
            gl = ctypes.WinDLL("opengl32.dll")
            gl.wglGetCurrentContext.restype = ctypes.c_void_p
            if not gl.wglGetCurrentContext():
                return  # An alternate context provider must use ModernGL.
            gl.glReadPixels.argtypes = [ctypes.c_int] * 4 + [ctypes.c_uint] * 2 + [ctypes.c_void_p]
            gl.glReadPixels.restype = None
            gl.glReadBuffer.argtypes = [ctypes.c_uint]
            gl.glReadBuffer.restype = None
            gl.glPixelStorei.argtypes = [ctypes.c_uint, ctypes.c_int]
            gl.glPixelStorei.restype = None
            gl.glGetError.restype = ctypes.c_uint
            self.gl = gl

    def read(self, target):
        width, height = target.size
        if (height, width) != self.rgb.shape[:2]:
            raise ValueError("Motion buffer size mismatch")
        if self.gl is not None:
            gl = self.gl
            # Tight rows, including when another Qt surface changed pack state.
            gl.glPixelStorei(0x0D05, 1)  # GL_PACK_ALIGNMENT
            for param in (0x0D02, 0x0D03, 0x0D04):  # row length, skip rows, skip pixels
                gl.glPixelStorei(param, 0)
            gl.glReadBuffer(0x8CE0)  # GL_COLOR_ATTACHMENT0
            gl.glReadPixels(0, 0, width, height, 0x1907, 0x1401, self.rgb.ctypes.data)
            if self.guides is not None:
                gl.glReadBuffer(0x8CE1)  # GL_COLOR_ATTACHMENT1
                gl.glReadPixels(0, 0, width, height, 0x1908, 0x1406, self.guides.ctypes.data)
                gl.glReadBuffer(0x8CE0)
            if gl.glGetError():
                # Retry both reads through the context instead of publishing
                # stale pixels from a previous frame after a driver error.
                self.gl = None
        if self.gl is None:
            target.read_into(self.rgb, components=3, alignment=1)
            if self.guides is not None:
                target.read_into(self.guides, attachment=1, components=4, dtype="f4")
        # The worker owns these top-down copies until the result is displayed.
        return self.rgb[::-1].copy(), self.guides[::-1].copy() if self.guides is not None else None


class MotionHistory:
    """Keep exactly the geometry sent on the preceding accepted request."""

    def __init__(self, ctx, size):
        self.readback = NativeReadback(size)
        self.data = np.zeros((70 * 256, 3), "f")
        self.surface = ctx.texture((256, 70), 3, dtype="f4")
        self.valid = False
        self.lashes = None

    def commit(self, scene, width):
        self.data[: len(scene.vertices)] = (scene.vertices - scene.center) @ scene.matrix.T
        self.surface.write(self.data)
        self.pixels = scene.scale[0] * width * 0.5
        self.rotation = scene.matrix @ scene.cloud.rotation
        self.origin = scene.matrix @ (scene.cloud.shift - scene.center)
        self.lashes = (
            (scene.lash_points - scene.center) @ scene.matrix.T
            if scene.lash_points is not None
            else None
        )
        self.valid = True


def bind_history(prog, history):
    valid = history is not None and history.valid
    prog["hasPrevious"].value = valid
    if not valid:
        return
    prog["oldPixels"].value = history.pixels
    if "previousSurface" in prog:
        history.surface.use(3)
        prog["previousSurface"].value = 3
    if "oldRotation" in prog:
        prog["oldRotation"].write(history.rotation.T.astype("f").tobytes())
        prog["oldOrigin"].value = tuple(history.origin)

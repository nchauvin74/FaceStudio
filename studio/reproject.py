"""Project the tracked head and capture a rendered frame for DLSS motion history."""

import time

import numpy as np

from .video import RenderFrame


def project_reference(scene):
    view = scene.matrix
    p = (scene.vertices - scene.center) @ view.T
    w = 1.0 - p[:, 2:] * 1.05
    ndc = p * np.float32([*scene.scale, -1.7]) / w
    facing = scene.normals @ view[2]
    return np.column_stack((ndc * 0.5 + 0.5, facing))[scene.source].astype("f")


def pose_key(scene):
    """A stationary rest pose needs one inference, even while the input is idle."""
    timing = scene.pending_timing
    number = timing.number if timing is not None and timing.stages_ms is not None else None
    return number, scene.yaw, scene.pitch, scene.zoom, scene.mirror, scene.age


def capture_frame(scene, target, tracked, motion=None, readback=None):
    scene.draw(target, motion=motion)
    guides = None
    if motion is not None:
        stamp = scene.pending_timing.captured if tracked else time.perf_counter()
        rgb, guides = motion.readback.read(target)
    elif readback is not None:
        rgb, guides = readback.read(target)
        stamp = scene.pending_timing.captured if tracked else time.perf_counter()
    else:
        width, height = target.size
        data = target.read(components=3, alignment=1)
        rgb = np.frombuffer(data, np.uint8).reshape(height, width, 3)[::-1].copy()
        stamp = time.perf_counter()
    return RenderFrame(
        rgb,
        project_reference(scene),
        scene.matrix,
        stamp,
        tracked,
        guides,
    )

"""Fit a low-order view-dependent RGB correction on the registered face.

This pass needs the original observations only while building the avatar.
Four signed coefficients per channel are sufficient for the short yaw arc
and single lifted-chin view. Never extrapolate those views to the back.
"""

from dataclasses import replace

import cv2
import numpy as np

from .appearance import align, anchors
from .lids import lid_mask
from .portrait import ramp
from .texture import (
    depth_buffer,
    normals,
    projection,
    raster,
    register_landmarks,
    texture_views,
)

SIZE = 512

SHADER = """
uniform sampler2DArray response;
uniform vec4 angleWeights;
uniform bool measured;
vec3 directionalTone(vec2 uv) {
    if(!measured) return vec3(0.);
    vec4 r=textureLod(response,vec3(uv,0.),0.);
    vec4 g=textureLod(response,vec3(uv,1.),0.);
    vec4 b=textureLod(response,vec3(uv,2.),0.);
    return vec3(dot(r-vec4(128./255.),angleWeights),
             dot(g-vec4(128./255.),angleWeights),
             dot(b-vec4(128./255.),angleWeights))*.25;
}
"""


def basis(eye):
    x, y, z = eye
    # Fade past the measured hemisphere and clamp vertical extrapolation.
    return np.float32([1, x, x * x, np.clip(y, -0.45, 0.55)]) * np.float32(ramp((z - 0.03) / 0.36))


def solve(rows, residuals, weights):
    """Per-texel weighted ridge regression. Unsupported coefficients stay near zero."""
    a = np.asarray(rows, "f")
    b = np.stack(residuals, axis=1)
    w = np.stack(weights, axis=1)[:, None, :]
    atw = a.T * w
    gram = atw @ a
    gram += np.diag(np.float32([0.24, 0.28, 0.38, 0.35]))
    return np.linalg.solve(gram, atw @ b)


def irradiance(n, point, lighting):
    if lighting is None:
        return 1.0
    x, y, z = n.T * np.float32([[1], [-1], [-1]])
    a, b = np.clip(point[:, :2] * [10, -10], -1.2, 1.2).T
    design = np.column_stack(
        (np.ones_like(x), x, y, z, x * y, x * z, y * z, x * x, y * y, a, b, a * a)
    )
    return np.clip(design @ lighting[:12], 0.58, 1.48)


def fit_response(avatar, rig, observations, progress=lambda _: None):
    """Compare measured color with the neutral render only on visible, matching skin."""
    choices = texture_views(observations)
    if len(choices) < 3 or np.ptp([o.view.yaw for o in choices]) < 30:
        return avatar
    skin = rig.groups["skin"][rig.faces[:, 0]] > 0.5
    faces = rig.faces[skin]
    uv = rig.uv[skin].copy()
    uv[:, :, 1] = 1 - uv[:, :, 1]
    iy, ix, tri, bc = [np.concatenate(x) for x in zip(*raster(uv * SIZE - 0.5, SIZE, SIZE))]
    ids = faces[tri]
    xyz = np.einsum("ij,ijk->ik", bc, rig.base[ids]) * 1000
    x, y, z = xyz.T
    region = np.einsum("ij,ij->i", bc, rig.groups["skin_exterior"][ids])
    region *= ramp((y - 162) / 35) * ramp((378 - y) / 30) * ramp((z - 27) / 47)
    # No irises, lip interior, or baked-in lash shadows on mobile skin.
    region *= ramp((np.hypot((abs(x) - 31) / 18, (y - 303) / 9) - 0.83) / 0.36)
    region[lid_mask(SIZE)[iy, ix] > 0.5] = 0
    region *= ramp((np.hypot(x / 24, (y - 231) / 7) - 0.84) / 0.55)
    keep = region > 0.002
    iy, ix, ids, bc, region = [a[keep] for a in (iy, ix, ids, bc, region)]
    base = cv2.resize(avatar.surface[0], (SIZE, SIZE), interpolation=cv2.INTER_AREA)[iy, ix].astype(
        "f"
    )
    skull = anchors(rig.base)
    neutral = rig.neutral(avatar.identity)[0][skull]
    center_ids = (rig.groups["skin"] > 0) & (rig.base[:, 1] > 0.22) & (rig.base[:, 2] < 0.075)
    rows, residuals, weights = [], [], []
    for index, o in enumerate(choices):
        progress(f"Matching skin across views   {index + 1} / {len(choices)}")
        image = o.view.image
        h, w = image.shape[:2]
        v = o.vertices(rig, avatar.identity)
        rotation, _ = align(neutral, v[skull])
        rows.append(basis(-rotation[2]))
        p = np.einsum("ij,ijk->ik", bc, v[ids])
        n = np.einsum("ij,ijk->ik", bc, normals(v, rig.faces)[ids])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-7)
        facing = -np.einsum("ij,ij->i", p, n) / np.maximum(np.linalg.norm(p, axis=1), 1e-6)
        xy = projection(p, o.K)
        depth, scale = depth_buffer(v, rig.faces, o.K, h, w)
        sx, sy = np.rint(xy * scale).astype(int).T
        visible = depth[sy.clip(0, len(depth) - 1), sx.clip(0, depth.shape[1] - 1)]
        trust = ramp((0.004 - abs(visible - p[:, 2])) / 0.003) * ramp((facing - 0.16) / 0.60)
        xy = register_landmarks(xy, projection(v[rig.lm], o.K), o.view.points, o.view.sigma, (h, w))
        trust *= ramp(np.minimum(xy, [w - 1, h - 1] - xy).min(1) / 8)
        grid = np.pad(xy, ((0, (-len(xy)) % SIZE), (0, 0))).reshape(-1, SIZE, 2)
        rgb = cv2.remap(image, grid.astype("f"), None, cv2.INTER_LINEAR).reshape(-1, 3)[
            : len(ids), ::-1
        ]
        center = v[center_ids].mean(0) + [0, 0.024, 0]
        diff = rgb - base * irradiance(n, p - center, avatar.lighting)
        # Outliers at silhouettes or across expressions do not transfer.
        trust *= 1 - ramp((np.abs(diff).mean(1) - 19) / 33)
        acc = np.zeros((SIZE, SIZE, 4), "f")
        acc[iy, ix, :3] = np.clip(diff, -32, 32) * trust[:, None]
        acc[iy, ix, 3] = trust
        soft = cv2.GaussianBlur(acc, (0, 0), 1.35)[iy, ix]
        residuals.append(soft[:, :3] / (soft[:, 3:] + 0.015))
        weights.append(soft[:, 3])
    coeff = solve(rows, residuals, weights)
    packed = np.full((3, SIZE, SIZE, 4), 128, "u1")
    packed[:, iy, ix, :] = np.clip(
        128.5 + 3.65 * coeff.transpose(2, 0, 1) * region[None, :, None], 0, 255
    )
    return replace(avatar, response=packed)

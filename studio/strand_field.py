"""Resample photographed color and direction onto continuous scalp-bound locks."""

import cv2
import numpy as np

from .groom import comb, roots, smooth, unit

# A fixed number of control points lets the mesh and Gaussian passes use the
# same centerlines. Legacy samples have stretch <= 1.65.
STEPS = 7
GUIDE = 1.82
ORIGIN = np.float32([0, 0.312, 0.021])


def chart(points):
    """Azimuthal projection about the crown with no seam down the back."""
    normal = unit(points - ORIGIN)
    radial = normal[:, [0, 2]]
    r = np.linalg.norm(radial, axis=1, keepdims=True)
    return (256 + 94 * np.arctan2(r, normal[:, 1:2]) * radial / np.maximum(r, 1e-6)).astype("f")


def fields(hair, points, tangent):
    # Fuse overlapping camera sheets by direction about the fitted skull.
    # Use a signless 3D structure tensor so opposite strand observations agree.
    uv = np.rint(chart(hair[:, :3])).astype(int).clip(0, 511)
    axis = unit(hair[:, 8:])
    outer = axis[:, :, None] * axis[:, None, :]
    weight = hair[:, 7:8] ** 2
    rgb = np.clip(hair[:, 3:6], 0.025, 0.86)
    source = np.column_stack((weight, rgb * weight, outer.reshape(-1, 9) * weight))
    plane = np.zeros((512, 512, source.shape[1]), "f")
    np.add.at(plane, (uv[:, 1], uv[:, 0]), source)
    xy = chart(points).reshape(-1, 1, 2)

    def sample(data, sigma):
        # Remap in rows small enough for OpenCV's signed 16-bit pixel index.
        blurred = cv2.GaussianBlur(data, (0, 0), sigma)
        return np.concatenate(
            [
                cv2.remap(blurred, chunk, None, cv2.INTER_LINEAR)[:, 0]
                for chunk in np.array_split(xy, 4)
            ]
        )

    broad = sample(plane, 3.4)
    fine = sample(plane[:, :, :4], 1.15)
    color = (fine[:, 1:] + 0.45 * broad[:, 1:4]) / np.maximum(
        fine[:, :1] + 0.45 * broad[:, :1], 1e-5
    )
    tensor = broad[:, 4:].reshape(-1, 3, 3)
    projected = np.einsum("ijk,ik->ij", tensor, tangent)
    confidence = np.linalg.norm(projected, axis=1) / np.maximum(broad[:, 0], 1e-5)
    return color, broad[:, 0], unit(projected), confidence


def groom_strands(hair, rig, head):
    """Keep sparse or long hairstyles intact. Rebuild dense short grooms."""
    if len(hair) < 5000:
        return hair
    stretch = np.linalg.norm(hair[:, 8:], axis=1)
    if (hair[:, 1] < 0.207).sum() > 500:
        return hair
    x, y, z = hair[:, :3].T
    crown = (y > 0.356) & (abs(x) < 0.067) & (hair[:, 7] > 0.32)
    if crown.sum() < 160 or (z < -0.035).sum() < 800:
        return hair
    frontal = crown & (z > 0.06) & (abs(x) < 0.038) & (stretch < 1.40)
    front = (
        float(np.clip(np.percentile(y[frontal], 6), 0.358, 0.391)) if frontal.sum() > 40 else 0.375
    )
    rng = np.random.default_rng(711)
    p, n, d = roots(rig, head, front, rng, 90000)
    if len(p) < 1000:
        return hair
    flow, _, height, tone = comb(p, n, d, rng)
    q = p + n * height[:, None]
    color, density, direction, strength = fields(hair, q, flow)
    # Comb the axis into the tangent plane, especially where a camera looked
    # nearly parallel to the scalp. Blending here avoids a part at view seams.
    direction -= n * (n * direction).sum(1, keepdims=True)
    mix = (0.75 * smooth(strength / 0.72))[:, None]
    flow = unit(flow * (1 - mix) + unit(direction) * mix)
    side = unit(np.cross(n, flow))
    confidence = smooth(density / 0.21)
    coverage = smooth((d + 0.002) / 0.010) * confidence
    # Don't extend the frontal hairline over visible forehead skin.
    x, y, z = p.T
    hairline = smooth((z - 0.050) / 0.042) * smooth((y - 0.312) / 0.048)
    edge = smooth((y - front + 0.010 + 0.002 * np.sin(340 * x) + 0.0014 * np.sin(875 * x)) / 0.018)
    coverage *= 1 - hairline * (1 - edge)
    # Give front locks a side part rather than a vertical brush cut.
    part = np.tanh((x + 0.010 + 0.004 * np.sin(47 * z)) / 0.008)
    sweep = np.column_stack((1.12 * part, np.full_like(x, 0.71), np.full_like(x, -0.68)))
    sweep -= n * (sweep * n).sum(1, keepdims=True)
    mix = (0.64 * hairline)[:, None]
    flow = unit((1 - mix) * flow + mix * unit(sweep))
    side = unit(np.cross(n, flow))
    color *= (0.86 + 0.16 * tone)[:, None]
    color = np.clip(color, 0.018, 0.82)
    keep = np.flatnonzero(coverage > 0.05)
    if len(keep) < 1000:
        return hair
    # A short dense layer carries the photographed albedo beneath finer locks.
    coat_roots = keep[
        (coverage[keep] > 0.45) & ((hairline[keep] < 0.48) | (y[keep] > front + 0.007))
    ]
    ids = rng.choice(coat_roots, min(34000, len(coat_roots)), replace=False)
    coat = np.column_stack(
        (
            p[ids] + n[ids] * (height[ids] * rng.uniform(0.18, 0.56, len(ids)))[:, None],
            color[ids] * rng.normal(0.80, 0.06, (len(ids), 1)),
            rng.uniform(0.00085, 0.00132, len(ids)),
            coverage[ids] * 0.93,
            flow[ids],
        )
    )

    # Root groups share a curl, longitudinal color profile and taper. Use the
    # same guides for triangles, view-dependent highlights and Gaussian axes.
    choose = rng.choice(
        keep, min(6700, len(keep)), replace=False, p=coverage[keep] / coverage[keep].sum()
    )
    guide = np.repeat(choose, 3)
    count = len(guide)
    p, n, t, side, h, rgb, near = (v[guide] for v in (p, n, flow, side, height, color, d))
    top = smooth((n[:, 1] + 0.12) / 1.02)
    length = (0.014 + 0.017 * top) * rng.uniform(0.8, 1.19, count)
    length *= 0.46 + 0.54 * smooth((near + 0.005) / 0.026)
    length = np.minimum(length, 0.008 + 0.81 * np.maximum(near, 0) + top * 0.018)
    s = np.linspace(0, 1, STEPS)[None, :]
    arc = length[:, None] * s
    phase = np.repeat(rng.uniform(0, 2 * np.pi, (len(choose), 1)), 3, axis=0)
    lateral = np.tile([0, -1, 1], len(choose))[:, None] * rng.uniform(0.00045, 0.00108, (count, 1))
    lateral = lateral * (1 - 0.80 * s) + 0.00155 * (np.sin(phase + 3.5 * s) - np.sin(phase)) * s
    lateral += rng.normal(0, 0.00052, (count, 1)) * s**2
    h *= rng.uniform(0.68, 1.08, count)
    lift = h[:, None] * np.sin(2.31 * s) ** 0.81 - arc**2 / 0.19
    lift += (
        rng.normal(0.0006, 0.00085, (count, 1)) + 0.003 * (rng.random((count, 1)) < 0.025)
    ) * s**3
    path = p[:, None, :] + n[:, None, :] * lift[:, :, None]
    path += t[:, None, :] * arc[:, :, None] + side[:, None, :] * lateral[:, :, None]
    axis = unit(np.gradient(path, axis=1).reshape(-1, 3))
    shade = rng.lognormal(-0.012, 0.137, (count, 1)) * (0.68 + 0.39 * np.sin(2.27 * s))
    tint = np.clip(rgb[:, None, :] * shade[:, :, None], 0, 1)
    alpha = coverage[guide, None] * (0.91 - 0.64 * s**4)
    width = (0.00044 + 0.024 * length[:, None]) * (1.0 - 0.44 * s**3)
    locks = np.column_stack(
        (path.reshape(-1, 3), tint.reshape(-1, 3), width.ravel(), alpha.ravel(), axis * GUIDE)
    )
    return np.vstack((coat, locks)).astype("f")

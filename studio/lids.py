"""GNM v4 eyelid margins, clean skin, blink seals and curved lash geometry."""

from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np

from .appearance import align, anchors
from .assets import MODELS
from .groom import smooth

# Two outer rows immediately in front of the eye socket, from duct to temple.
_UPPER = [
    568,
    606,
    1281,
    1280,
    1279,
    1277,
    1278,
    1164,
    1165,
    1161,
    1162,
    1170,
    1169,
    1166,
    1295,
    1296,
]
_LOWER = [
    541,
    622,
    1044,
    1045,
    1052,
    1053,
    1184,
    1183,
    1182,
    1181,
    1179,
    1180,
    1301,
    1299,
    1300,
    5173,
]


@lru_cache(maxsize=1)
def margins():
    with np.load(MODELS / "gnm_head.npz") as data:
        p = data["template_vertex_positions"]
        faces = data["triangles"]
        uv = data["triangle_uvs"]
        groups = dict(zip(data["vertex_group_names"], data["vertex_groups"]))
    ids = np.array([_UPPER, _LOWER], "i")
    reflected = p[ids] * [-1, 1, 1]
    candidates = np.flatnonzero((p[:, 0] < 0) & (groups["skin"] > 0.5))
    distances = np.linalg.norm(reflected[:, :, None] - p[candidates], axis=3)
    ids = np.stack((ids, candidates[distances.argmin(2)]))
    coords = np.zeros((len(p), 2), "f")
    coords[faces.ravel()] = uv.reshape(-1, 2)
    coords[:, 1] = 1 - coords[:, 1]
    return ids, coords[ids], p, groups["skin"] > 0.5


@lru_cache(maxsize=3)
def _lid_patches(size):
    """Distance from the lash roots in 2K texels, independent of expression and gaze."""
    patches = []
    scale = size / 2048
    for top, bottom in margins()[1]:
        loop = np.vstack((top, bottom[::-1])) * size - 0.5
        x, y = (loop.min(0) - 36 * scale).astype(int)
        right, base = (loop.max(0) + 36 * scale).astype(int)
        mask = np.zeros((base - y, right - x), "u1")
        cv2.fillPoly(mask, [np.rint(loop - [x, y]).astype("i")], 1)
        dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5) - cv2.distanceTransform(
            mask, cv2.DIST_L2, 5
        )
        dist = cv2.GaussianBlur(dist, (0, 0), max(0.8, 2 * scale))
        gy, gx = np.gradient(dist)
        norm = np.maximum(np.hypot(gx, gy), 0.1)
        gy, gx = gy / norm, gx / norm
        d = dist / scale
        # The upper lid unfolds much farther at a blink. Stop before the brow,
        # fade at the tear ducts, and pad the rim slightly for texture filtering.
        upper = gy < 0
        fade = np.where(upper, smooth((23 - d) / 10), smooth((11 - d) / 5))
        fade *= smooth((d + 6) / 4) * smooth((np.abs(gy) - 0.10) / 0.45)
        patches.append((np.s_[y:base, x:right], fade, d, gx, gy))
    return patches


@lru_cache(maxsize=3)
def lid_mask(size):
    """Texture-space exclusion for photo corrections, even with partly closed eyes."""
    mask = np.zeros((size, size), "f")
    for region, fade, *_ in _lid_patches(size):
        mask[region] = fade
    mask.flags.writeable = False
    return mask


def clean_lids(texture):
    """Lift projected dark streaks using the skin or pigment on the same eyelid."""
    result = texture.copy()
    scale = len(texture) / 2048
    for region, fade, d, gx, gy in _lid_patches(len(texture)):
        result[region] = _clean_patch(texture[region].astype("f"), scale, fade, d, gx, gy)
    return result


def _clean_patch(patch, scale, fade, d, gx, gy):
    yy, xx = np.indices(d.shape, dtype="f")
    source = cv2.GaussianBlur(patch, (0, 0), 1.1 * scale)
    reach = np.where(gy < 0, 1.0, 0.55).astype("f")

    def sample(depth, image=source):
        # Prevent an oblique normal from sampling the other side of a corner.
        offset = (reach * depth - d) * scale
        return cv2.remap(
            image,
            xx + 0.55 * gx * offset,
            yy + gy * offset,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    # A median across the arc normals rejects isolated lash tips. A broad
    # band of different chroma close to the margin is often eyeshadow.
    outer = np.median([sample(t) for t in (16, 19, 22, 25, 28)], axis=0)
    inner = np.median([sample(t) for t in (7, 10, 13)], axis=0)
    # A brown tint can differ mainly in saturation. Compare relative
    # chroma too, with a floor so dark noise cannot dominate the test.
    relative = inner / np.maximum(inner.mean(2, keepdims=True), 32)
    relative -= outer / np.maximum(outer.mean(2, keepdims=True), 32)
    pigment = np.maximum(
        smooth((np.ptp(inner - outer, axis=2) - 10) / 15),
        smooth((np.ptp(relative, axis=2) - 0.155) / 0.09),
    )
    donor = outer + pigment[:, :, None] * (inner - outer)
    donor = cv2.GaussianBlur(donor, (0, 0), 1.65 * scale)
    shadow = cv2.cvtColor(donor - patch, cv2.COLOR_RGB2GRAY)
    dark = smooth((shadow - 2) / 9)
    # Also blend the bright outline left by contrast enhancement next to a lash.
    radius = max(1, round(2.5 * scale))
    dilated = cv2.dilate(dark * fade, np.ones((2 * radius + 1,) * 2, "u1"))
    amount = fade * np.maximum(dark, cv2.GaussianBlur(dilated, (0, 0), 2.2 * scale))
    # Restore fine, low-amplitude grain from clean skin farther up the lid.
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    detail = gray - cv2.GaussianBlur(gray, (0, 0), 2.3 * scale)
    grain = sample(22 + 0.60 * d, detail).clip(-4, 4)
    donor += grain[:, :, None]
    return np.rint(patch + amount[:, :, None] * (donor - patch)).clip(0, 255)


def clean_profile_lids(avatar):
    """Repair a previously built profile, including view-dependent lash shadows."""
    texture = clean_lids(avatar.texture)
    response = avatar.response
    if response is not None:
        # 128 represents zero correction in the packed RGB response atlas.
        protected = lid_mask(response.shape[1]) > 0.5
        if np.any(response[:, protected] != 128):
            response = response.copy()
            response[:, protected] = 128
    if response is avatar.response and np.array_equal(texture, avatar.texture):
        return avatar
    return replace(avatar, texture=texture, response=response)


class Lids:
    # Render and export four connected segments for each hair.
    segments = 4

    def __init__(self, neutral, *, subtle=False):
        ids, _, base, skin = margins()
        self.ids = ids
        self.anchor = anchors(base)
        self.rest = neutral[self.anchor]
        self.delta = []
        self.blink_drop = 0.00224 if subtle else 0.00145
        for upper, lower in ids:
            # Weight just the outer skin at the lid edge. The two eyeballs
            # remain independent. Using the same indices stabilizes blinks.
            gap = (neutral[upper[5:10]] - neutral[lower[6:11]])[:, 1].mean()
            near = np.flatnonzero(skin & (np.linalg.norm(base - base[upper[7]], axis=1) < 0.022))
            span = np.abs(base[near, 0] - base[upper[7], 0])
            strength = 1 - smooth((span - 0.005) / 0.010)
            d = np.linalg.norm(base[near, None] - base[upper], axis=2).min(1)
            mask = strength * np.exp(-((d / 0.004) ** 2))
            aperture = np.zeros_like(mask)
            if subtle:
                bottom = np.linalg.norm(base[near, None] - base[lower], axis=2).min(1)
                aperture = 0.00058 * mask - 0.00095 * strength * np.exp(-((bottom / 0.004) ** 2))
            self.delta.append(
                (upper, lower, max(gap, 0.004), near, mask[:, None], aperture[:, None])
            )
        rng = np.random.default_rng(842)
        batches = []
        for side in range(2):
            for row, count in [(0, 81), (1, 43)]:
                # Short, separated lashes at the inner corners, longer at the outer third.
                u = (np.arange(count) + rng.uniform(0.15, 0.85, count)) / count
                a = (0.055 + u * 0.925) * 15
                k = a.astype(int)
                weight = a - k
                volume = 0.35 + 0.65 * np.sin(np.pi * u * 0.85) ** 0.75
                length = volume * rng.uniform(0.61, 1.13, count) * (0.00445 if row == 0 else 0.0021)
                fan = (1 - 2 * side) * (0.07 + 0.48 * u + rng.normal(0, 0.145, count))
                curl = rng.uniform(0.7, 1.2, count)
                color = rng.uniform(0.75, 1.25, count) * (1 if row == 0 else 1.65)
                batches.append(
                    np.column_stack(
                        (
                            ids[side, row, k],
                            ids[side, row, k + 1],
                            weight,
                            length,
                            fan,
                            curl,
                            color,
                            np.full(count, side),
                            np.full(count, row),
                        )
                    )
                )
        info = np.vstack(batches).astype("f")
        self.a, self.b = info[:, :2].astype(int).T
        self.w, self.length, self.fan, self.curl, tint = [v[:, None] for v in info[:, 2:7].T]
        self.side, self.lower = info[:, 7:9].astype(int).T
        self.color = tint * np.float32([0.151, 0.093, 0.070])
        self.s = np.linspace(0, 1, self.segments + 1, dtype="f")[None, :]
        self.width = (0.000083 - 0.000026 * self.lower[:, None]).astype("f") * (
            1 - 0.94 * self.s**1.55
        )
        if subtle:
            self.length *= 0.71
            self.width *= 0.66
            self.color += np.float32([0.054, 0.061, 0.09])

    def pose(self, vertices, age=0):
        rot, _ = align(self.rest, vertices[self.anchor])
        out = vertices.copy()
        blink = []
        for upper, lower, rest_gap, near, mask, aperture in self.delta:
            gap = ((vertices[upper[5:10]] - vertices[lower[6:11]]) @ rot[:, 1]).mean()
            closed = smooth((0.34 - gap / rest_gap) / 0.29)
            hood = max(age, 0) * 0.000011 + min(age, 0) * 0.000003
            out[near] += (
                (aperture - hood * mask) * smooth((gap / rest_gap - 0.24) / 0.65) * rot[:, 1]
            )
            # Close the narrow seam left by the expression basis at full blink.
            out[near] += mask * closed * (0.00058 * rot[:, 2] - self.blink_drop * rot[:, 1])
            blink.append(smooth((1 - gap / rest_gap) / 0.94))
        base = out[self.a] * (1 - self.w) + out[self.b] * self.w
        upper = (1 - self.lower[:, None]).astype("f")
        closure = np.float32(blink)[self.side, None]
        s = self.s
        travel = self.length * s
        flat = self.fan * travel
        up = upper * (0.04 + 0.49 * self.curl * s - 0.83 * closure) - (1 - upper) * (
            0.55 + 0.21 * s
        )
        raised = up * travel
        outward = (0.00078 + 0.00055 * upper) + travel * (0.89 - 0.11 * s)
        points = base[:, None] + np.stack((flat, raised, outward), axis=2) @ rot.T
        return out, points, rot

    def ribbons(self, points, rot):
        # A tilted cross-section gives the lash a visible root in profile.
        side = rot[:, 0] * 0.93 + rot[:, 1] * 0.37
        d = self.width[:, :, None] * side
        xyz = np.stack((points - d, points + d), axis=2).reshape(-1, 3)
        start = 2 * np.arange(points.shape[0] * points.shape[1]).reshape(points.shape[:2])[:, :-1]
        faces = (start.reshape(-1, 1) + [0, 2, 1, 1, 2, 3]).astype("u4").ravel()
        return xyz, faces

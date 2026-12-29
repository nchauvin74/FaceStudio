"""CPU UV baking. Skin has a separate GNM UV tile from eyes and oral anatomy."""

import cv2
import numpy as np

from .avatar import SIZE


def render_layout(faces, uv, groups):
    """Split UV seams once and retain the source index for each animated vertex."""
    visible = groups["eye_exteriors"][faces[:, 0]] == 0
    faces = faces[visible]
    uv = uv[visible].copy()
    uv[:, :, 1] = 1 - uv[:, :, 1]
    # Internal parts overlap the skin in GNM's UV layout. Reserve a white
    # patch in the corner for those parts and shade them by vertex color.
    uv[groups["skin"][faces[:, 0]] == 0] = 0.006
    rows = np.column_stack((faces.ravel(), uv.reshape(-1, 2)))
    unique, indices = np.unique(rows, axis=0, return_inverse=True)
    return (
        unique[:, 0].astype("i"),
        unique[:, 1:].astype("f"),
        indices.astype("u4").reshape(-1, 3),
    )


def normals(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    tri = np.cross(b - a, c - a)
    out = np.zeros_like(vertices)
    for corner in faces.T:
        np.add.at(out, corner, tri)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def raster(triangles, width, height):
    """Yield covered pixel centers and barycentric coordinates in bounded batches."""
    low = np.ceil(triangles.min(1)).astype("i").clip(0, [width, height])
    high = np.floor(triangles.max(1)).astype("i").clip(-1, [width - 1, height - 1])
    dims = np.maximum(high - low + 1, 0)
    counts = dims[:, 0] * dims[:, 1]
    ends = np.cumsum(counts)
    for start in range(0, int(ends[-1]), 200000):
        pos = np.arange(start, min(ends[-1], start + 200000))
        tri = np.searchsorted(ends, pos, side="right")
        off = pos - ends[tri] + counts[tri]
        x = low[tri, 0] + off % dims[tri, 0]
        y = low[tri, 1] + off // dims[tri, 0]
        a, b, c = triangles[tri].transpose(1, 0, 2)
        dx = x.astype("f") - a[:, 0]
        dy = y.astype("f") - a[:, 1]
        ux, uy = (b - a).T
        vx, vy = (c - a).T
        det = ux * vy - uy * vx
        good = np.abs(det) > 1e-7
        det[~good] = 1
        u = (dx * vy - dy * vx) / det
        v = (dy * ux - dx * uy) / det
        bc = np.column_stack((1 - u - v, u, v))
        good &= bc.min(1) >= -1e-5
        yield y[good], x[good], tri[good], bc[good]


def projection(v, K):
    return v[:, :2] / v[:, 2:] * K[[0, 1], [0, 1]] + K[:2, 2]


def depth_buffer(v, faces, K, h, w):
    # Rasterize reciprocal depth, including triangles covering the far cheek.
    scale = min(1, 768 / max(h, w))
    h, w = round(h * scale), round(w * scale)
    pixels = projection(v, K) * scale
    inv_z = 1 / v[:, 2]
    buf = np.zeros((h, w), "f")
    for y, x, tri, bc in raster(pixels[faces], w, h):
        depth = np.einsum("ij,ij->i", bc, inv_z[faces[tri]])
        np.maximum.at(buf, (y, x), depth)
    return 1 / np.maximum(buf, 1e-6), scale


def texture_views(observations):
    # One primary view preserves fine detail. Side views fill occlusions.
    chin = [o for o in observations if o.view.chin_up]
    ranked = sorted(
        (o for o in observations if not o.view.chin_up),
        key=lambda o: o.view.quality / (1 + abs(o.view.yaw) / 25),
        reverse=True,
    )
    choice = [ranked[0]]
    for o in ranked[1:]:
        if min(abs(o.view.yaw - a.view.yaw) for a in choice) >= 14:
            choice.append(o)
    # Keep the lifted chin even though its yaw overlaps the frontal image.
    return choice[:5] + chin[:1]


def cavity(head, faces):
    """Estimate crevice shading from the multiscale mesh Laplacian."""
    a = faces.ravel()
    b = faces[:, [1, 2, 0]].ravel()
    scale = np.maximum(np.linalg.norm(head[b] - head[a], axis=1), 0.0001)
    weight = 1 / scale
    total = np.bincount(a, weight, minlength=len(head))
    n = normals(head, faces)
    blurred = head.copy()
    shade = np.zeros(len(head), "f")
    for step in range(12):
        for k in range(3):
            avg = np.bincount(a, weight * blurred[b, k], minlength=len(head))
            blurred[:, k] = avg / np.maximum(total, 1e-8)
        if step in (2, 11):
            inward = np.einsum("ij,ij->i", blurred - head, n)
            shade += np.clip(inward / (0.002 if step == 2 else 0.005), -0.16, 0.87)
    return np.clip(shade, -0.15, 1.0)


def finish_skin(texture, rig, head):
    """Restore local contrast without amplifying chroma noise or UV borders."""
    image = texture.astype("f")
    light = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    fine = cv2.GaussianBlur(light, (0, 0), 1.4)
    broad = cv2.GaussianBlur(light, (0, 0), 5.2)
    detail = np.clip(0.46 * (light - fine) + 0.24 * (fine - broad), -10, 10)
    skin = rig.groups["skin"][rig.faces[:, 0]] > 0
    faces = rig.faces[skin]
    uv = rig.uv[skin].copy()
    uv[:, :, 1] = 1 - uv[:, :, 1]
    occlusion = cavity(head, faces)
    exterior = rig.groups["skin_exterior"]
    ears = rig.groups["ears"]
    out = texture.copy()
    for y, x, tri, bc in raster(uv * len(out) - 0.5, len(out), len(out)):
        ids = faces[tri]

        def interp(values, bc=bc, ids=ids):
            return np.einsum("ij,ij->i", bc, values[ids])

        z = interp(rig.base[:, 2])
        ear = interp(ears)
        strength = interp(exterior)
        frontal = np.clip((z - 0.04) / 0.04, 0, 1) * strength
        c = image[y, x].copy()
        # Lift a magenta cast in deep shadows while retaining the photographed skin tint.
        excess = np.maximum(0, c[:, 2] - c[:, 1] + 3.0)
        c[:, 1] += np.minimum(10.0, excess * 0.44)
        c[:, 2] -= np.minimum(14.0, excess * 0.56)
        c += (detail[y, x] * frontal)[:, None]
        c *= 1 - (interp(occlusion) * (0.095 + 0.19 * ear))[:, None]
        orbital = interp(rig.groups["left_orbital_region"] + rig.groups["right_orbital_region"])
        c += (orbital * strength * np.clip((136 - light[y, x]) / 68, 0, 1))[:, None] * np.float32(
            [10, 8, 6]
        )
        c *= 1 + ear[:, None] * np.float32([0.03, -0.025, -0.037])
        out[y, x] = np.clip(c, 0, 255)
    return out


def register_landmarks(xy, projected, observed, sigma, shape):
    """Smooth the remaining landmark residuals into a local photo warp.

    Corrections are limited by face size and only applied to texture lookup.
    Depth tests and the identity fit stay in the original camera coordinates.
    """
    h, w = shape
    width = np.ptp(observed[:, 0])
    if width < 24:
        return xy
    step = max(2.0, width / 100.0)
    residual = observed - projected
    error = np.linalg.norm(residual, axis=1)
    trust = 1 / (1 + (sigma / (width * 0.012)) ** 2)
    trust *= np.clip(1 - (error / (width * 0.045)) ** 2, 0, 1) ** 2
    grid = np.zeros((int(h / step) + 2, int(w / step) + 2, 3), "f")
    x, y = np.rint(projected / step).astype("i").T
    good = (x >= 0) & (y >= 0) & (x < grid.shape[1]) & (y < grid.shape[0])
    values = np.column_stack((residual * trust[:, None], trust))
    np.add.at(grid, (y[good], x[good]), values[good])
    grid = cv2.GaussianBlur(grid, (0, 0), 2.5)
    field = grid[:, :, :2] / (grid[:, :, 2:] + 0.01)
    lookup = np.pad(xy / step, ((0, (-len(xy)) % SIZE), (0, 0))).reshape(-1, SIZE, 2)
    correction = cv2.remap(field, lookup, None, cv2.INTER_LINEAR).reshape(-1, 2)[: len(xy)]
    return xy + 0.78 * np.clip(correction, -width * 0.012, width * 0.012)


def bake(rig, identity, observations, progress, hair):
    skin = rig.groups["skin"][rig.faces[:, 0]] > 0
    faces = rig.faces[skin]
    uv = rig.uv[skin].copy()
    uv[:, :, 1] = 1 - uv[:, :, 1]
    iy, ix, tri, bc = [np.concatenate(v) for v in zip(*raster(uv * SIZE - 0.5, SIZE, SIZE))]
    ids = faces[tri]

    def mix(values):
        return np.einsum("ij,ijk->ik", bc, values[ids])

    template = mix(rig.base)
    neutral = mix(rig.neutral(identity)[0])
    exterior = mix(rig.groups["skin_exterior"][:, None])[:, 0]

    # The template ends at the neck and contains no hair. Feather before the
    # silhouette, hairline, and neckline instead of projecting the background.
    def fade(x):
        t = np.clip(x, 0, 1)
        return t * t * (3 - 2 * t)

    mask = fade((template[:, 1] - 0.18) / 0.045) * fade((0.41 - template[:, 1]) / 0.034)
    mask *= fade((template[:, 2] - 0.022) / 0.043) * exterior
    mask *= 1 - 0.91 * mix(rig.groups["ears"][:, None])[:, 0]
    inner = rig.groups["mouth_sock"] * 0.83 + rig.groups["eye_sockets"] * 0.45
    darkness = mix(inner[:, None])
    active = mask > 0.001
    ids, bc = ids[active], bc[active]
    n = len(ids)
    colors = np.zeros((n, 3), "f")
    soft_detail = np.zeros(n, "f")
    sharp_detail = np.zeros(n, "f")
    sharp_weight = np.zeros(n, "f")
    weight = np.zeros(n, "f")
    choices = texture_views(observations)
    for i, o in enumerate(choices):
        progress(f"Baking skin texture   {i + 1} / {len(choices)}")
        img = o.view.image
        h, w = img.shape[:2]
        v = o.vertices(rig, identity)
        if not np.isfinite(v).all() or v[:, 2].min() <= 0.01:
            continue
        xyz = mix(v)
        N = mix(normals(v, faces))
        cos = -np.einsum("ij,ij->i", N, xyz) / np.linalg.norm(xyz, axis=1)
        xy = projection(xyz, o.K)
        zbuf, scale = depth_buffer(v, faces, o.K, h, w)
        x, y = np.rint(xy * scale).astype("i").T
        z = zbuf[y.clip(0, len(zbuf) - 1), x.clip(0, zbuf.shape[1] - 1)]
        visibility = fade((0.004 - np.abs(z - xyz[:, 2])) / 0.003)
        xy = register_landmarks(xy, projection(v[rig.lm], o.K), o.view.points, o.view.sigma, (h, w))
        edge = np.minimum(xy, [w - 1, h - 1] - xy).min(1)
        confidence = np.maximum(0, cos) ** 5 * visibility * fade(edge / 6)
        confidence *= o.view.quality / choices[0].view.quality
        if o.view.chin_up:
            # Use the extra view on the lower jaw and underside of the chin.
            # Keep the eyes, nose and forehead from the level shots.
            confidence *= fade((0.275 - template[active, 1]) / 0.035)
        if i == 0:
            confidence *= 2
        # OpenCV limits each remap dimension to 32767.
        grid = np.pad(xy, ((0, (-n) % SIZE), (0, 0))).reshape(-1, SIZE, 2)
        sampled = cv2.remap(img, grid, None, cv2.INTER_CUBIC)
        rgb = sampled.reshape(-1, 3)[:n, ::-1].astype("f")
        # Prevent double edges on detailed features when side views disagree
        # with a well-supported frontal sample.
        if i:
            diff = np.abs(rgb - colors / np.maximum(weight[:, None], 1e-6)).mean(1)
            confidence *= 1 - 0.84 * fade(weight / 0.42) * fade((diff - 12) / 32)
        # Merge broad tone across views, but use a much narrower blend for
        # native photographic detail. Small alignment errors would otherwise
        # blur pores, eyebrows, facial hair and the edges of the lips.
        light = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sigma = float(np.clip(np.ptp(o.view.points[:, 0]) * 0.004, 1.15, 5))
        low = cv2.GaussianBlur(light, (0, 0), sigma)
        local = cv2.remap(low, grid, None, cv2.INTER_LINEAR).ravel()[:n]
        high = np.clip(rgb @ np.float32([0.299, 0.587, 0.114]) - local, -42, 42)
        soft_detail += high * confidence
        score = confidence**4
        sharp_weight += score
        sharp_detail += high * score
        colors += rgb * confidence[:, None]
        weight += confidence
    if np.sum(weight > 0.12) < 1000:
        raise ValueError("No clear texture. Face the camera in bright, even light.")
    colors /= np.maximum(weight[:, None], 1e-6)
    soft_detail /= np.maximum(weight, 1e-6)
    sharp_detail /= np.maximum(sharp_weight, 1e-12)
    correction = np.clip(sharp_detail - soft_detail, -22, 22)
    colors += (correction * fade(weight / 0.15))[:, None]
    cheeks = rig.groups["left_cheek_region"] + rig.groups["right_cheek_region"]
    sample = (mix(cheeks[:, None])[:, 0] > 0.5) & (weight > 0.1)
    if sample.sum() < 150:
        sample = weight > 0.12
    tint = np.percentile(colors[sample], 60, axis=0).astype("f")
    # Extrapolate from nearby visible texels into small holes at creases
    # and silhouettes. Fade large unseen regions to a sampled cheek tone.
    color = np.zeros((SIZE, SIZE, 3), "f")
    alpha = np.zeros((SIZE, SIZE, 1), "f")
    color[iy[active], ix[active]] = colors
    alpha[iy[active], ix[active], 0] = mask[active] * fade(weight / 0.035)
    pyramid = [(color, alpha)]
    for _ in range(7):
        avg = cv2.pyrDown(color * alpha)
        alpha = cv2.pyrDown(alpha)[:, :, None]
        color = avg / np.maximum(alpha, 1e-6)
        pyramid.append((color, alpha))
    atlas = np.full_like(color, tint)
    for level, (color, alpha) in reversed(list(enumerate(pyramid[:-1]))):
        atlas = cv2.pyrUp(atlas)
        atlas += (color - atlas) * np.minimum(alpha * (1 if level == 0 else 1.7), 1)
    # Dark oral cavity and sockets do not share the exterior skin color.
    atlas[iy, ix] *= 1 - darkness
    # Backfill the part of the scalp under the captured hair. Only infer
    # coverage on the rear if the scan actually saw hair on the crown.
    crown = hair[(hair[:, 1] > 0.356) & (np.abs(hair[:, 0]) < 0.067)]
    if len(crown) > 160:
        hair_rgb = np.median(crown[:, 3:6], axis=0) * 224
        x, y, z = neutral.T
        frontal = crown[(crown[:, 2] > 0.075) & (np.abs(crown[:, 0]) < 0.038)]
        front = np.percentile(frontal[:, 1], 7) if len(frontal) > 40 else 0.375
        threshold = (
            0.24 + 0.051 * fade((z + 0.05) / 0.07) + (front - 0.291) * fade((z - 0.03) / 0.083)
        )
        threshold += 0.014 * (1 - fade((np.abs(x) - 0.033) / 0.022))
        threshold = np.where(z > 0.083, np.maximum(threshold, 0.348), threshold)
        cover = fade((y - threshold) / 0.014) * exterior
        cover *= fade((y - 0.28) / 0.038) + (1 - fade((y - 0.28) / 0.038)) * (1 - fade(z / 0.04))
        # Use the measured hair tone for gaps between surfels. The crown
        # retains some of the captured variations in illumination.
        grain = np.random.default_rng(71).normal(1, 0.086, (len(x), 1)).astype("f")
        base = hair_rgb * grain * (0.71 + 0.32 * fade((y[:, None] - 0.26) / 0.13))
        atlas[iy, ix] += (base - atlas[iy, ix]) * cover[:, None] * 0.94
    # Extend colors a few texels over island boundaries to prevent UV seams.
    covered = np.zeros((SIZE, SIZE), "f")
    covered[iy, ix] = 1
    for _ in range(3):
        near = cv2.blur(covered, (3, 3))
        border = (near > 0) & (covered == 0)
        atlas[border] = cv2.blur(atlas * covered[:, :, None], (3, 3))[border] / near[border, None]
        covered[border] = 1
    atlas[: SIZE // 65, : SIZE // 65] = 255
    return np.clip(atlas, 0, 255).astype("uint8")

"""Complete a partial, segmented hair cloud on the fitted GNM scalp.

All dimensions are in metres in the head's rest frame. The optional top and
rear photographs constrain coverage, color and the local direction of locks.
"""

from dataclasses import replace

import numpy as np

from .texture import finish_skin, normals, raster


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def scalp(points, front):
    """Signed height above a curved nape, ear arch, temple and front hairline."""
    x, y, z = points.T
    side = np.abs(x)
    high = smooth((side - 0.028) / 0.042)
    nape = 0.224 + 0.011 * high + 0.002 * np.sin(x * 139) + 0.0013 * np.sin(x * 241 + 1)
    arch = 0.309 + 0.003 * np.sin(x * 89)
    rim = nape + (arch - nape) * smooth((z + 0.030) / 0.037)
    rim -= 0.029 * smooth((z - 0.016) / 0.021)
    rim += (front - 0.28) * smooth((z - 0.048) / 0.060)
    rim -= 0.003 * high * smooth((z - 0.045) / 0.035)
    # Guard against a steep forehead and stray samples on the cheeks.
    rim = np.maximum(rim, 0.21 + 0.145 * smooth((z - 0.045) / 0.05))
    return y - rim + 0.0014 * np.sin(x * 490 + z * 350)


def roots(rig, head, front, rng, count):
    faces = rig.faces
    good = (rig.groups["skin_exterior"][faces].mean(1) > 0.7) & (
        rig.groups["ears"][faces].max(1) < 0.4
    )
    good &= scalp(head[faces].reshape(-1, 3), front).reshape(-1, 3).max(1) > -0.006
    ids = faces[good]
    a, b, c = head[ids].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    # Stratify the area distribution to keep sparsely tessellated scalp
    # triangles as well covered as those around the temples.
    cumulative = np.cumsum(area, dtype=np.float64)
    tri = np.searchsorted(
        cumulative, (np.arange(count) + rng.random(count)) * cumulative[-1] / count
    )
    ids = ids[tri]
    u, v = rng.random((2, count))
    u = np.sqrt(u)
    weights = np.stack((1 - u, u * (1 - v), u * v), axis=1).astype("f")
    points = np.einsum("ij,ijk->ik", weights, head[ids])
    n = unit(np.einsum("ij,ijk->ik", weights, normals(head, faces)[ids]))
    dist = scalp(points, front)
    keep = (dist > -0.002) & (points[:, 2] < 0.115)
    return points[keep], n[keep], dist[keep]


def comb(points, n, d, rng):
    """Sweep back from the part over the crown and turn down behind each ear."""
    x, y, z = points.T
    top = smooth((n[:, 1] + 0.07) / 0.98)
    wave = np.sin(99 * x + 28 * y + 4 * np.sin(36 * z))
    side = np.tanh((x + 0.008) / 0.025)
    flow = np.column_stack(
        (
            0.30 * side + 0.19 * wave + 0.12 * np.cos(y * 84 + z * 36) + 0.56 * side * top,
            -0.95 + 1.28 * top + 0.55 * smooth((z - 0.025) / 0.060),
            -0.48 - 0.8 * top + 0.18 * wave,
        )
    )
    tangent = unit(flow - n * np.sum(flow * n, axis=1, keepdims=True))
    cross = np.cross(n, tangent)
    tangent = unit(tangent + cross * rng.normal(0, 0.078, (len(x), 1)))
    # Correlated ridges carry broad locks. Finer wisps follow those ridges.
    coord = x + 0.006 * np.sin(42 * y + 39 * z) + 0.005 * np.sin(60 * z + 29 * x) + 0.26 * y * side
    lock = np.sin(coord * 465 + 1.7 * np.sin(190 * coord)) + 0.53 * np.sin(826 * coord + 1)
    height = 0.004 + 0.007 * top + 0.003 * smooth((y - 0.25) / 0.08) + 0.0017 * lock + 0.001 * wave
    height *= 0.21 + 0.79 * smooth((d + 0.003) / 0.028)
    tone = 0.74 + 0.25 * smooth((y - 0.24) / 0.125) + 0.113 * lock + 0.054 * wave
    return tangent, cross, height, tone


def photo_fields(photos, p, n, rgb, flow=None):
    """Fuse the two views by visibility. A clear, bare scalp reduces density."""
    total = np.zeros(len(p), "f")
    seen = total.copy()
    color = np.zeros_like(p)
    direction = np.zeros_like(p)
    detail = total.copy()
    for photo in photos:
        confidence, coverage, tint, *extra = photo.sample(p, n, flow)
        # Limit each view to the scalp region that it actually observes.
        if photo.photo.kind == "top":
            confidence *= smooth((p[:, 1] - 0.315) / 0.052)
        else:
            confidence *= 1 - smooth((p[:, 2] + 0.018) / 0.060)
        weight = coverage * confidence
        total += confidence
        seen += weight
        color += tint * weight[:, None]
        if extra:
            tangent, coherence = extra
            strength = weight * coherence
            direction += tangent * strength[:, None]
            detail += strength
    visibility = np.minimum(total, 1)
    density = 1 - visibility + visibility * seen / np.maximum(total, 1e-5)
    weight = np.minimum(seen, 1)[:, None]
    tint = rgb * (1 - weight) + weight * color / np.maximum(seen[:, None], 1e-5)
    if flow is not None:
        amount = 0.87 * np.minimum(detail, 1)[:, None]
        flow = unit((1 - amount) * flow + amount * unit(direction))
    return tint, density, flow


def fibers(rig, head, front, rgb, budget, rng, photos=()):
    p, n, d = roots(rig, head, front, rng, 85000)
    # Keep the strongest measured frontal region visible.
    t, c, h, light = comb(p, n, d, rng)
    blend = (1 - 0.85 * smooth((p[:, 2] - 0.057) / 0.039)) * smooth((d + 0.002) / 0.011)
    tint = np.broadcast_to(rgb, p.shape)
    if photos:
        tint, density, t = photo_fields(photos, p + n * h[:, None], n, rgb, t)
        blend *= density
        h *= 0.3 + 0.7 * density
        light = 0.55 + 0.45 * light
    c = unit(np.cross(n, t))
    base = min(len(p), budget * 2 // 5)
    # A guide and two followers share a bend and gather toward the tip.
    # The roots remain independently attached to the fitted scalp.
    guides = min(len(p), (budget - base) // 18)
    take = rng.choice(len(p), base, replace=False)
    height = h * (0.5 + 0.41 * rng.random(len(p)))
    coat = np.column_stack(
        (
            p + n * height[:, None],
            tint * (light * rng.normal(1, 0.09, len(p)))[:, None],
            rng.uniform(0.00084, 0.00135, len(p)),
            blend * 0.90,
            t,
        )
    )[take]
    # Six overlapping, tapered Gaussian segments per short strand. Tangent
    # length carries the strand's longitudinal stretch to the vertex shader.
    choose = rng.choice(len(p), guides, replace=False).repeat(3)
    p, n, t, c, h, light, blend, tint = (a[choose] for a in (p, n, t, c, h, light, blend, tint))
    length = rng.uniform(0.012, 0.023, (guides, 1)).repeat(3, axis=0)
    phase = rng.uniform(0, 6.283, (guides, 1)).repeat(3, axis=0)
    guides *= 3
    spacing = np.tile([0, -1, 1], guides // 3)[:, None] * rng.uniform(0.00055, 0.0014, (guides, 1))
    length *= rng.uniform(0.83, 1.05, (guides, 1))
    lift = rng.uniform(0.0004, 0.0032, (guides, 1)) + 0.005 * (rng.random((guides, 1)) < 0.035)
    s = np.linspace(0, 1, 6)[None, :]
    off = length * (s - 0.34)
    vertical = h[:, None] * (0.76 + 0.28 * np.sin(2.75 * s)) + lift * s - off * off / 0.19
    vertical *= smooth(s / 0.42)
    lateral = 0.00092 * np.sin(phase + s * 3.6) + spacing * (1 - 0.72 * s)
    lateral += rng.normal(0, 0.00026, (guides, 1)) * np.sin(phase + s * 6) * s
    path = p[:, None, :] + t[:, None, :] * off[:, :, None]
    path += n[:, None, :] * vertical[:, :, None] + c[:, None, :] * lateral[:, :, None]
    axis = unit(np.gradient(path, axis=1).reshape(-1, 3))
    strength = light * rng.lognormal(0.045, 0.24, guides)
    color = tint[:, None, :] * strength[:, None, None] * (0.80 + 0.34 * np.sin(2.3 * s))[:, :, None]
    opacity = blend[:, None] * (0.71 - 0.39 * s**4)
    radius = length * (0.047 - 0.012 * s**2)
    ends = np.column_stack(
        (
            path.reshape(-1, 3),
            color.reshape(-1, 3),
            radius.ravel(),
            opacity.ravel(),
            axis * 1.65,
        )
    )
    cloud = np.vstack((coat, ends))
    cloud[:, 3:6] = np.clip(cloud[:, 3:6], 0, 1)
    return cloud[cloud[:, 7] > 0.025].astype("f")


def long_strands(measured, rgb, rng):
    """Join long side locks to the occipital hair when both sides reach below the jaw."""
    x, y, z = measured[:, :3].T
    low = (y < 0.22) & (z > 0) & (measured[:, 7] > 0.55)
    if min(np.sum(low & (x * side > 0.064)) for side in (-1, 1)) < max(180, len(x) * 0.012):
        return np.empty((0, 11), "f")
    # Rays below the jaw miss the head ellipsoid. Bring their depth back
    # toward the ears to avoid a disconnected sheet below the cheek.
    curtain = 0.037 + 0.006 * np.sin(98 * np.abs(x) + 19 * y) + 0.004 * np.cos(143 * y)
    z -= smooth((0.292 - y) / 0.068) * np.maximum(z - curtain, 0)
    length = float(np.clip(0.355 - np.percentile(y[low], 5), 0.135, 0.217))
    tint = np.median(measured[low, 3:6], axis=0) * 0.63 + rgb * 0.37
    count, segments = 920, 54
    theta = np.linspace(-1.91, 1.91, count)[:, None]
    s = np.linspace(0, 1, segments)[None, :]
    phase = np.sin(theta * 10.7) + 0.37 * np.cos(theta * 21)
    length = length + rng.normal(0, 0.006, (count, 1)) + 0.008 * phase
    height = 0.355 - length * s
    radius = 0.091 + 0.003 * phase + rng.normal(0, 0.002, (count, 1))
    radius = radius - 0.008 * smooth((height - 0.305) / 0.05) + 0.004 * np.sin(7 * s + phase)
    twist = theta + 0.023 * np.sin(11 * s + phase) + 0.012 * np.sin(23 * s + phase * 2)
    twist += rng.normal(0, 0.012, (count, 1)) * np.sin(16 * s + theta)
    path = np.stack(
        [radius * np.sin(twist), height, 0.015 - (radius + 0.008) * np.cos(twist)], axis=2
    )
    axis = unit(np.gradient(path, axis=1).reshape(-1, 3))
    shade = rng.lognormal(-0.025, 0.17, (count, 1)) * (0.98 + 0.12 * phase) * (0.97 - 0.23 * s)
    color = np.clip(shade[:, :, None] * tint, 0, 1)
    weight = smooth(s / 0.16) * (1 - smooth((s - 0.81) / 0.19))
    opacity = np.broadcast_to(0.88 * weight, height.shape)
    # A wider, darker layer fills gaps behind the narrow outer locks.
    inner = np.arange(count)[:, None] % 3 == 0
    radii = (0.00122 - 0.00035 * s) * np.where(inner, 1.56, 1.0)
    color *= np.where(inner, 0.84, 1.0)[:, :, None]
    path[:, :, 0] *= np.where(inner, 0.95, 1.0)
    path[:, :, 2] *= np.where(inner, 0.95, 1.0)
    return np.column_stack(
        (path.reshape(-1, 3), color.reshape(-1, 3), radii.ravel(), opacity.ravel(), 1.47 * axis)
    ).astype("f")[opacity.ravel() > 0.01]


def undercoat(texture, rig, head, front, rgb, photos=()):
    """Carry the same nape and ear boundaries into the exportable skin tile."""
    tex = texture.copy()
    size = len(tex)
    faces = rig.faces
    valid = (rig.groups["skin_exterior"][faces].mean(1) > 0.7) & (
        rig.groups["ears"][faces].max(1) < 0.4
    )
    valid &= head[faces, 1].max(1) > 0.205
    uv = rig.uv[valid].copy()
    uv[:, :, 1] = 1 - uv[:, :, 1]
    ids = faces[valid]
    if photos:
        surface = normals(head, faces)
    for y, x, tri, bc in raster(uv * size - 0.5, size, size):
        p = np.einsum("ij,ijk->ik", bc, head[ids[tri]])
        px, py, pz = p.T
        alpha = smooth((scalp(p, front) + 0.004) / 0.014) * (1 - smooth((pz - 0.04) / 0.047))
        bands = px + 0.007 * np.sin(40 * py + 25 * pz) + 0.003 * np.sin(60 * py)
        shade = (
            0.58
            + 0.25 * smooth((py - 0.23) / 0.14)
            + 0.095 * np.sin(470 * bands)
            + 0.07 * np.cos(1480 * bands)
        )
        tint = rgb
        if photos:
            n = unit(np.einsum("ij,ijk->ik", bc, surface[ids[tri]]))
            tint, density, _ = photo_fields(photos, p + n * 0.007, n, rgb)
            alpha *= density
        color = tint * 255 * shade[:, None]
        tex[y, x] = np.clip(tex[y, x] + (color - tex[y, x]) * alpha[:, None], 0, 255)
    return tex


def complete(avatar, rig, photos=()):
    """Preserve already complete and bald profiles, including legacy files."""
    hair = avatar.hair
    if not photos and (hair[:, 2] < -0.035).sum() > 800:
        return avatar
    if photos:
        # Replace the inferred cap on an existing portrait. Preserve the
        # original face-facing measurements and side locks below the temples.
        hair = hair[(hair[:, 2] > 0.048) | ((hair[:, 1] < 0.31) & (hair[:, 2] > 0.002))]
        # A crop of an earlier connected groom is a point sample now. Its
        # original control-point grouping no longer survives the selection.
        lengths = np.linalg.norm(hair[:, 8:], axis=1, keepdims=True)
        hair[:, 8:] *= np.minimum(1.0, 1.38 / np.maximum(lengths, 1e-6))
    crown = hair[(hair[:, 1] > 0.356) & (np.abs(hair[:, 0]) < 0.067) & (hair[:, 7] > 0.52)]
    if len(crown) < 160 and not photos:
        return avatar
    frontal = crown[(crown[:, 2] > 0.075) & (np.abs(crown[:, 0]) < 0.038)]
    front = (
        float(np.clip(np.percentile(frontal[:, 1], 7), 0.358, 0.394))
        if len(frontal) > 40
        else 0.375
    )
    head = rig.neutral(avatar.identity)[0]
    references = [photo.register(head) for photo in photos]
    if len(crown) >= 160:
        rgb = np.percentile(crown[:, 3:6], 54, axis=0)
    else:
        samples = np.vstack([ref.rgb[ref.photo.mask > 0.72][::8] for ref in references])
        if len(samples) < 160:
            return avatar
        rgb = np.median(samples, axis=0) / 255
    rng = np.random.default_rng(947)
    measured = hair.copy()
    # Reduce edge contamination in the camera mask and let the inferred
    # volume take over at grazing angles instead of ending in a flat sheet.
    measured[:, 7] *= smooth((measured[:, 2] + 0.005) / 0.060)
    measured[:, 7] *= 1 - smooth((np.abs(measured[:, 0]) - 0.082) / 0.011)
    side = smooth((np.abs(measured[:, 0]) - 0.060) / 0.016)
    measured[:, 7] *= 1 - side * (1 - smooth((measured[:, 2] - 0.037) / 0.044))
    measured[:, 7] *= 1 - smooth((measured[:, 1] - 0.405) / 0.016)
    measured = measured[measured[:, 7] > 0.035]
    locks = long_strands(measured, rgb, rng)
    limit = 105000 if not len(locks) else 84000
    if len(measured) > limit:
        measured = measured[np.linspace(0, len(measured) - 1, limit, dtype=int)]
    # Retain individual highlights in confidently segmented areas.
    limit = rgb * 1.88 + 0.04 + 0.27 * measured[:, 7:8]
    measured[:, 3:6] = np.minimum(measured[:, 3:6], limit)
    added = fibers(rig, head, front, rgb, 74000 if not len(locks) else 46000, rng, references)
    hair = np.vstack((added, locks, measured))
    tex = undercoat(avatar.texture, rig, head, front, rgb, references)
    return replace(avatar, texture=tex, hair=hair)


def update_hair(avatar, photos):
    from .avatar import Basis

    if len(photos) != 2 or {v.kind for v in photos} != {"top", "rear"}:
        raise ValueError("A crown and a back photo are required.")
    rig = Basis()
    return portrait(complete(avatar, rig, photos), rig, new_hair=True)


def portrait(avatar, rig=None, *, new_hair=False):
    """Keep fitted identity, iris information and the source profile intact."""
    from .avatar import Basis
    from .lids import clean_lids
    from .strand_field import groom_strands

    if avatar.refined and not new_hair:
        return avatar
    rig = rig or Basis()
    head = rig.neutral(avatar.identity)[0]
    return replace(
        avatar,
        texture=avatar.texture if avatar.refined else clean_lids(avatar.texture),
        hair=groom_strands(avatar.hair, rig, head),
        refined=True,
    )


def refine(avatar, rig, photos=()):
    """Apply the portrait pass once, at build time or to an original scan."""
    head = rig.neutral(avatar.identity)[0]
    tex = finish_skin(avatar.texture, rig, head)
    return portrait(complete(replace(avatar, texture=tex), rig, photos), rig)

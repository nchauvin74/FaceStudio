"""Project segmented hair into head space and estimate iris color from a frontal view."""

import cv2
import numpy as np

from .assets import MODELS
from .avatar import HAIR_LIMIT
from .texture import depth_buffer, projection, texture_views


def align(rest, posed):
    """Rigid transform from the neutral cranium to its current pose."""
    a = rest.mean(0)
    b = posed.mean(0)
    u, _, vt = np.linalg.svd((rest - a).T @ (posed - b))
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T @ u.T
    return r, b - r @ a


def anchors(rest):
    return np.flatnonzero(rest[:, 1] > 0.337)[::4]


def guide_mask(mask, gray, radius):
    """Refine uncertain segmentation edges using the high-resolution hair silhouette."""
    size = (radius * 2 + 1,) * 2
    guide = gray.astype("f") / 255
    avg = cv2.blur(guide, size)
    coverage = cv2.blur(mask, size)
    variance = cv2.blur(guide * guide, size) - avg * avg
    slope = (cv2.blur(guide * mask, size) - avg * coverage) / (np.maximum(variance, 0) + 0.002)
    refined = cv2.blur(slope, size) * guide + cv2.blur(coverage - slope * avg, size)
    return np.clip(refined, 0, 1)


def hair_mask(engine, view):
    pts = view.points
    center = (pts.max(0) + pts.min(0)) * 0.5
    size = float(np.ptp(pts, axis=0).max()) * 1.78
    center[1] -= 0.07 * size
    m = np.float32([[1, 0, -center[0]], [0, 1, -center[1]]]) * (256 / size)
    m[:, 2] += 128
    crop = cv2.warpAffine(view.image, m, (256, 256), borderMode=cv2.BORDER_REPLICATE)
    engine.set_tensor(
        engine.get_input_details()[0]["index"], crop[None, :, :, ::-1].astype("f") / 127.5 - 1
    )
    engine.invoke()
    scores = engine.get_tensor(engine.get_output_details()[0]["index"])[0]
    probs = np.exp(scores - scores.max(2, keepdims=True))
    mask = probs[:, :, 1] / probs.sum(2)
    h, w = view.image.shape[:2]
    result = cv2.warpAffine(mask, m, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    gray = cv2.cvtColor(view.image, cv2.COLOR_BGR2GRAY)
    return guide_mask(result, gray, int(np.clip(round(size / 150), 2, 16)))


def eye_color(v, rig, obs):
    xy = projection(v, obs.K)
    rgb = obs.view.image[:, :, ::-1]
    h, w = rgb.shape[:2]
    samples = []
    for eye in ("left_eye", "right_eye"):
        pts = xy[(rig.groups[eye] > 0.5) & (rig.groups["irises"] > 0.5)]
        center = pts.mean(0)
        radius = np.ptp(pts[:, 0]) * 0.5
        phase = np.arange(30) * np.pi * 2 / 30
        x, y = np.rint(
            center[:, None] + np.stack([np.cos(phase), np.sin(phase)]) * radius * 0.73
        ).astype(int)
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        samples.extend(rgb[y[valid], x[valid]])
    if len(samples) < 10:
        return np.float32([0.28, 0.2, 0.14])
    return np.clip(np.percentile(samples, 45, axis=0) / 255, 0.09, 0.55).astype("f")


def iris_detail(v, rig, obs):
    """Encode bounded iris variation. Suppress the eyelids, pupil and baked reflections."""
    if abs(obs.view.yaw) > 15:
        return None
    xy = projection(v, obs.K)
    y, x = (np.mgrid[0:64, 0:64].astype("f") + 0.5 - 32) / 32
    ring = np.hypot(x, y)
    tiles = []
    for eye in ("left_eye", "right_eye"):
        pts = xy[(rig.groups[eye] > 0.5) & (rig.groups["irises"] > 0.5)]
        cx, cy = pts.mean(0)
        r = np.ptp(pts[:, 0]) * 0.5
        if r < 10 or min(cx, cy, obs.view.image.shape[1] - cx, obs.view.image.shape[0] - cy) < r:
            return None
        photo = cv2.remap(obs.view.image, cx + r * x, cy - r * y, cv2.INTER_CUBIC)[
            :, :, ::-1
        ].astype("f")
        # Keep mainly the lateral iris arcs, usually unobscured by eyelids.
        usable = (ring > 0.47) & (ring < 0.92) & (np.abs(y) < 0.46)
        median = np.median(photo[usable], axis=0)
        delta = photo - median
        confidence = (
            np.clip((0.67 - np.abs(y)) / 0.24, 0, 1)
            * np.clip((0.97 - ring) / 0.13, 0, 1)
            * np.clip((ring - 0.38) / 0.16, 0, 1)
        )
        confidence *= np.clip((68 - np.abs(delta).mean(2)) / 42, 0, 1)
        tiles.append(np.clip(128 + confidence[:, :, None] * delta * 2, 0, 255).astype("u1"))
    return np.hstack(tiles)


def strand_direction(gray, y, x, sigma):
    """The minor eigenvector of the local gradient tensor follows a strand."""
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)

    def smooth(product):
        return cv2.GaussianBlur(product, (0, 0), sigma)[y, x]

    xx, yy, xy = smooth(dx * dx), smooth(dy * dy), smooth(dx * dy)
    angle = 0.5 * np.arctan2(2 * xy, xx - yy)
    coherence = np.hypot(xx - yy, 2 * xy) / (xx + yy + 64)
    axis = np.column_stack((-np.sin(angle), np.cos(angle), np.zeros_like(angle)))
    return axis, coherence


def hair_cloud(rig, obs, v, head, mask, spacing):
    # Back-project hair rays onto a cranial ellipsoid. At the hairline use
    # actual skin depth so the splats meet the animated forehead.
    K = obs.K
    h, w = mask.shape
    rows, cols = np.nonzero(mask > 0.47)
    if len(rows) < 60:
        return np.empty((0, 11), "f")
    indices = anchors(rig.base)
    rot, t = align(head[indices], v[indices])
    center = rot @ np.float32([0, 0.311, 0.022]) + t
    step = max(1, round(K[0, 0] * spacing / center[2]))
    keep = (rows % step == 0) & (cols % step == 0)
    y, x = rows[keep], cols[keep]
    ray = np.column_stack((x, y, np.ones(len(x)))).astype("f") @ np.linalg.inv(K).T
    radii = np.float32([0.089, 0.111, 0.106])
    camera_origin = (-t @ rot - np.float32([0, 0.311, 0.022])) / radii
    direction = (ray @ rot) / radii
    a = np.einsum("ij,ij->i", direction, direction)
    b = direction @ camera_origin
    c = camera_origin @ camera_origin - 1
    z = (-b - np.sqrt(np.maximum(0, b * b - a * c))) / a
    zbuf, scale = depth_buffer(v, rig.faces, K, h, w)
    depth = zbuf[
        (y * scale).astype(int).clip(0, len(zbuf) - 1),
        (x * scale).astype(int).clip(0, zbuf.shape[1] - 1),
    ]
    z = np.where(depth < 1.5 * center[2], np.minimum(z, depth - 0.004), z)
    # A pixel subtends a wider surface at grazing angles. Spread the depth
    # samples near that silhouette to avoid regular bands in side views.
    dz = np.maximum(0, (b * b - a * c) / a)
    stretch = np.exp(-np.abs(dz) * 9) * np.exp(-np.abs(b * b - a * c) / a)
    rng = np.random.default_rng(320)
    z += rng.normal(0, 0.002, len(z)).astype("f") * stretch
    xyz = (ray * z[:, None] - t) @ rot
    px, py, pz = xyz.T
    # Keep side hair and the crown. Suppress facial hair and distant bystanders.
    good = (np.abs(px) < 0.156) & (py > 0.13) & (py < 0.472) & (np.abs(pz) < 0.18)
    good &= (py > 0.324) | (np.abs(px) > 0.064)
    alpha = np.clip((mask[y, x] - 0.42) * 2.8, 0, 1)
    alpha *= np.clip((py - 0.13) / 0.04, 0, 1)
    rgb = obs.view.image[y, x, ::-1] / 255
    # Keep well-defined photographed strands thin, with their measured highlight.
    gray = cv2.cvtColor(obs.view.image, cv2.COLOR_BGR2GRAY)
    axis, coherence = strand_direction(gray, y, x, max(1.15, step * 0.7))
    axis = (axis @ rot) * (1 + 0.39 * coherence[:, None])
    radius = step * z / K[0, 0] * (1 + 0.44 * stretch)
    return np.column_stack((xyz, rgb, radius, alpha, axis))[good].astype("f")


def appearance(rig, identity, observations):
    from ai_edge_litert.interpreter import Interpreter

    engine = Interpreter(model_path=str(MODELS / "selfie.tflite"), num_threads=2)
    engine.allocate_tensors()
    head = rig.neutral(identity)[0]
    clouds = []
    views = texture_views([o for o in observations if not o.view.chin_up])
    for i, obs in enumerate(views):
        v = obs.vertices(rig, identity)
        if i == 0:
            iris = eye_color(v, rig, obs)
            eyes = iris_detail(v, rig, obs)
        mask = hair_mask(engine, obs.view)
        cloud = hair_cloud(rig, obs, v, head, mask, 0.00049 if i == 0 else 0.00087)
        if i > 0:
            # Add the newly visible temple, leaving frontal detail untouched.
            cloud = cloud[np.abs(cloud[:, 0]) > 0.064]
        clouds.append(cloud)
    hair = np.concatenate(clouds)
    if len(hair) > HAIR_LIMIT:
        hair = hair[np.linspace(0, len(hair) - 1, HAIR_LIMIT, dtype=int)]
    return iris, hair, eyes

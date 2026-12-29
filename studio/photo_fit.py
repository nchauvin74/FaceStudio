"""Local render / compare / correct loop for a complete Face Studio scan."""

from dataclasses import dataclass, replace

import cv2
import moderngl as gl
import numpy as np

from .appearance import align, anchors
from .avatar import Avatar, Basis, View, fit, select_views
from .comparison import SIZE, Studio, project
from .groom import smooth, unit
from .lids import clean_profile_lids, lid_mask
from .strand_field import GUIDE, ORIGIN, STEPS, chart


def solve(x, residual, penalty):
    """Robust ridge fit. Downweight occlusion, glints and small registration errors."""
    x = x.astype("d")
    result = np.zeros((x.shape[1], residual.shape[1]))
    regularizer = np.diag(penalty) * len(x)
    for _ in range(4):
        error = np.abs(x @ result - residual).mean(axis=1)
        weighted = x.T / np.sqrt(1 + (error / 0.045) ** 2)
        result = np.linalg.solve(weighted @ x + regularizer, weighted @ residual)
    return result.astype("f")


def incident(normal, position):
    # Same basis and units as captureLight in splats.py.
    x, y, z = normal.T
    a, b = np.clip(position * 10, -1.2, 1.2).T
    return np.column_stack(
        (np.ones_like(x), x, y, z, x * y, x * z, y * z, x * x, y * y, a, b, a * a)
    )


def eye_response(normal, position, features):
    # Corresponds to room[14:29] in the calibrated eye shader.
    x, y, gap, _ = features.T
    a, b = np.clip(position * 10, -1, 1).T
    u, v, z = normal.T
    white = smooth((np.hypot(x, y) - 0.86) / 0.41)
    return np.column_stack(
        (
            np.ones_like(x),
            white,
            a,
            b,
            a * a,
            u,
            v,
            1 - z,
            x,
            y,
            smooth(gap / 5),
            white * a,
            white * b,
            white * u,
            white * v,
        )
    )


def prepare(studio, avatar):
    light = np.zeros((29, 3), "f")
    light[0] = 1
    light[12] = [0.44, 0.44, 0.50]
    if avatar.lighting is not None:
        light[: len(avatar.lighting)] = avatar.lighting
    seed = replace(avatar, lighting=light)
    whites = []
    for ref, surface, normal, eye in studio.probes(seed):
        # Lighting uses only the visible front surface. Keep mobile lips,
        # eyeballs and lashes out of the permanent skin texture.
        y, x = np.where(
            (surface[:, :, 0] > 0.01)
            & (normal[:, :, 2] > 0.14)
            & (ref.skin > 0.60)
            & ~ref.regions["eye"]
            & ~ref.regions["lashes"]
        )
        n = normal[y, x, :3]
        pos = surface[y, x, 2:]
        uv = surface[y, x, :2]
        ty, tx = (uv[:, ::-1] * len(avatar.texture)).astype(int).clip(0, len(avatar.texture) - 1).T
        weight = smooth((n[:, 2] - 0.14) / 0.55) * smooth((ref.skin[y, x] - 0.60) / 0.27)
        weight *= smooth((0.817 - y / SIZE) / 0.06)
        weight *= 1 - lid_mask(len(avatar.texture))[ty, tx]
        ref.skin_samples = (y, x, ty, tx, weight, incident(n, pos))
        y, x = np.where((eye[:, :, 3] > 0.5) & ref.regions["eye"])
        ref.eye_samples = (y, x, eye_response(normal[y, x, :3], surface[y, x, 2:], eye[y, x]))
        if len(x) > 40:
            whites.append(np.percentile(ref.rgb[y, x], 84, axis=0))
    if avatar.lighting is None and whites:
        light[12] = np.clip(np.median(whites, axis=0) / 255, 0.22, 0.76)
    return seed


def correct_face(studio, avatar, errors, step):
    light = avatar.lighting.copy()
    skin, eyes = [], []
    height = len(avatar.texture)
    atlas = np.zeros((height, height, 4), "f")
    for ref, residual in zip(studio.refs, errors, strict=True):
        if not ref.face:
            continue
        y, x, ty, tx, weight, basis = ref.skin_samples
        delta = residual[y, x]
        good = weight * smooth((65 - np.abs(delta).mean(1)) / 38)
        keep = good > 0.01
        values = np.column_stack((delta.clip(-36, 36), np.ones(len(x), "f")))
        np.add.at(atlas, (ty[keep], tx[keep]), (values * good[:, None])[keep])
        take = np.flatnonzero(good > 0.45)[::12]
        albedo = avatar.texture[ty[take], tx[take]]
        skin.append(np.column_stack((basis[take], albedo, delta[take])))
        y, x, design = ref.eye_samples
        eyes.append(np.column_stack((design, residual[y, x])))
    skin = np.vstack(skin)
    if len(skin) < 200:
        raise ValueError("Too little visible skin for a reliable lighting fit.")
    penalty = np.float32([1, 6, 6, 21, 19, 17, 17, 17, 17, 9, 9, 18]) * 0.00016
    for c in range(3):
        x = skin[:, :12] * (skin[:, 12 + c : 13 + c] / 255)
        delta = solve(x, skin[:, 15 + c : 16 + c] / 255, penalty)
        light[:12, c] += step * 0.50 * np.clip(delta[:, 0], -0.12, 0.12)
    eyes = np.vstack(eyes)
    if len(eyes) >= 150:
        penalty = np.float32([85, 64, 18, 35, 28, 35, 38, 26, 45, 55, 22, 20, 30, 35, 35]) * 0.00014
        delta = solve(eyes[:, :15], eyes[:, 15:] / 255, penalty)
        light[14:] += step * 0.80 * np.clip(delta, -0.15, 0.15)

    # Blend across adjacent texels. Low coverage fades to the original photograph.
    def correction(sigma):
        field = cv2.GaussianBlur(atlas, (0, 0), sigma)
        return field[:, :, :3] / (field[:, :, 3:] + 0.18)

    adjustment = 0.60 * correction(1.55) + 0.40 * correction(5.0)
    # The Gaussian kernels span the lash exclusion in some poses. Protect
    # the moving lids again in UV space after filtering, on every pass.
    adjustment *= (1 - lid_mask(height))[:, :, None]
    color = np.rint(avatar.texture + step * 0.65 * adjustment).clip(0, 255).astype("u1")
    return replace(avatar, texture=color, lighting=light.clip(-4, 4))


def distance(mask):
    mask = cv2.morphologyEx(mask.astype("u1"), cv2.MORPH_CLOSE, np.ones((9, 9), "u1"))
    return cv2.distanceTransform(mask, cv2.DIST_L2, 5) - cv2.distanceTransform(
        1 - mask, cv2.DIST_L2, 5
    )


def tangents(hair):
    guides = np.linalg.norm(hair[:, 8:], axis=1) > 1.73
    if guides.any() and guides.sum() % STEPS == 0:
        path = hair[guides, :3].reshape(-1, STEPS, 3)
        hair[guides, 8:] = unit(np.gradient(path, axis=1).reshape(-1, 3)) * GUIDE
    return hair


def correct_hair(studio, avatar, current, errors, step):
    hair = avatar.hair.copy()
    if len(hair) < 160:
        return hair
    points = hair[:, :3]
    direction = unit(points - ORIGIN)
    color = np.zeros((len(hair), 4), "f")
    displacement = np.zeros_like(color)
    for i, (ref, residual) in enumerate(zip(studio.refs, errors, strict=True)):
        xyz = points @ ref.rotation.T + ref.shift
        xy = np.rint(project(xyz, ref.center, ref.scale)).astype(int)
        x, y = xy.clip(0, SIZE - 1).T
        depth = np.full((SIZE, SIZE), np.inf, "f")
        np.minimum.at(depth, (y, x), xyz[:, 2])
        front = cv2.erode(depth, np.ones((9, 9), "u1"))[y, x]
        weight = np.exp(-((np.maximum(xyz[:, 2] - front - 0.006, 0) / 0.012) ** 2))
        weight *= np.clip(-direction @ ref.rotation[2], 0, 1) ** 2
        weight *= ((xy >= 0) & (xy < SIZE)).all(axis=1)
        visible = weight * smooth((ref.hair[y, x] - 0.50) / 0.4)
        offset = cv2.GaussianBlur(residual, (0, 0), 2.3)[y, x] / 255
        color[:, :3] += offset.clip(-0.095, 0.095) * visible[:, None]
        color[:, 3] += visible

        # Only the boundary of the hairstyle should pull on the 3D strands.
        pred = studio.camera.segment(current.frames["3DGS"][i][:, :, ::-1])[:, :, 1]
        expected = ref.hair > 0.5
        if not (0.003 < expected.mean() < 0.7 and 0.003 < (pred > 0.5).mean() < 0.7):
            continue
        edge = distance(cv2.resize(pred, (SIZE, SIZE)) > 0.5)[y, x]
        target = cv2.GaussianBlur(distance(expected), (0, 0), 4)
        dy, dx = np.gradient(target)
        normal = np.column_stack((dx[y, x], dy[y, x])) @ ref.rotation[:2]
        w = np.exp(-((edge / 9) ** 2)) * np.sqrt(weight) * (1 if ref.face else 0.55)
        move = np.clip(edge - target[y, x], -32, 32) / ref.scale
        displacement[:, :3] += normal * (w * move)[:, None]
        displacement[:, 3] += w
    hair[:, 3:6] = np.clip(hair[:, 3:6] + step * 0.68 * color[:, :3] / (color[:, 3:] + 0.15), 0, 1)
    # Smooth the correction over the scalp before updating entire locks.
    xy = np.rint(chart(points)).astype(int).clip(0, 511)
    field = np.zeros((512, 512, 4), "f")
    np.add.at(field, (xy[:, 1], xy[:, 0]), displacement)
    values = cv2.GaussianBlur(field, (0, 0), 5)[xy[:, 1], xy[:, 0]]
    shift = values[:, :3] / (values[:, 3:] + 0.055)
    shift *= np.minimum(1, 0.006 / np.maximum(np.linalg.norm(shift, axis=1, keepdims=True), 1e-7))
    hair[:, :3] += step * shift
    return tangents(hair)


def transfer_hair(rig, avatar, template):
    """Retarget a user-selected groom to this skull without copying facial data."""
    if not len(template.hair):
        raise ValueError("The hairstyle profile contains no hair.")
    skull = anchors(rig.base)
    src = rig.neutral(template.identity)[0][skull]
    dst = rig.neutral(avatar.identity)[0][skull]
    rotation, offset = align(src, dst)
    hair = template.hair.copy()
    hair[:, :3] = hair[:, :3] @ rotation.T + offset
    hair[:, 8:] = hair[:, 8:] @ rotation.T
    return replace(avatar, hair=hair)


@dataclass
class Result:
    avatar: Avatar
    before: dict
    after: dict
    history: list
    sheet: np.ndarray

    @property
    def summary(self):
        return "  ·  ".join(
            f"{mode} {self.before[mode]:.1f} → {value:.1f}" for mode, value in self.after.items()
        )


def comparison_sheet(refs, before, after, size=368):
    """A labeled, private review sheet. Never sent to a network service."""
    columns = ("Scan photo", "Mesh before", "Mesh after", "3DGS before", "3DGS after")
    rows = []
    header = np.full((48, size * 5, 3), (20, 23, 28), "u1")
    for i, name in enumerate(columns):
        cv2.putText(
            header,
            name,
            (14 + size * i, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            (137, 239, 211) if i in (2, 4) else (232, 235, 238),
            1,
            cv2.LINE_AA,
        )
    for i, ref in enumerate(refs):
        images = [ref.rgb] + [
            data.frames[mode][i] for mode in ("Mesh", "3DGS") for data in (before, after)
        ]
        rows.append(
            np.hstack([cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA) for im in images])
        )
    return np.vstack([header, *rows])


def refine(avatar, views, progress=lambda _: None, *, template=None, rounds=7):
    """Clean the eyelids, then keep only fits that improve both renderers."""
    faces = [view for view in views if isinstance(view, View)]
    if (
        len(faces) != 6
        or len(views) != 8
        or {v.kind for v in views if not isinstance(v, View)} != {"top", "rear"}
    ):
        raise ValueError("Choose an eight-photo guided scan, including the crown and back.")
    progress("Checking the fit to the original scan")
    rig = Basis()
    identity, observations, _ = fit(rig, select_views(faces))
    # CPU replay and CUDA capture can yield slightly different fits.
    if (
        avatar.views != 8
        or abs(np.ptp([v.yaw for v in faces]) - avatar.yaw_span) > 2.0
        or np.linalg.norm(identity - avatar.identity) > 1.75
    ):
        raise ValueError("These photos do not match this profile. Choose its original scan folder.")
    age = avatar.age
    current = replace(avatar, age=0) if age else avatar
    ctx = gl.create_standalone_context(require=330)
    try:
        studio = Studio(ctx, current, rig, views, observations, progress)
        baseline = best = studio.measure(current, "Original")
        history = [{"stage": "Original", "accepted": True, "errors": baseline.errors}]
        # A photograph includes both the skin and the lashes. Separate them
        # before optimizing so matching a photographed shadow can't undo cleanup.
        progress("Separating eyelid color from photographed lashes")
        cleaned = clean_profile_lids(current)
        if cleaned is not current:
            current = cleaned
            best = studio.measure(current, "Eyelid cleanup")
            history.append({"stage": "Eyelid cleanup", "accepted": True, "errors": best.errors})

        def consider(candidate, title, measured=None):
            nonlocal current, best
            if measured is None:
                measured = studio.measure(candidate, title)
            gain = measured.improvement(best)
            keep = gain > 0.0001
            history.append({"stage": title, "accepted": keep, "errors": measured.errors})
            progress(
                f"{title}  ·  "
                + "  ·  ".join(f"{k} {v:.2f}" for k, v in measured.scores.items())
                + ("  ·  kept" if keep else "  ·  reverted")
            )
            if keep:
                current, best = candidate, measured
            return gain

        if template is not None:
            consider(transfer_hair(rig, current, template), "Hairstyle")
        progress("Measuring light, eyelids and visible skin")
        calibrated = prepare(studio, current)
        comparison = best
        if current.lighting is None:
            comparison = studio.measure(calibrated, "Lighting calibration")
            consider(calibrated, "Lighting calibration", comparison)
        step = 1.0
        for i in range(rounds):
            label = f"Pass {i + 1} / {rounds}"
            progress(f"{label}  ·  Matching skin, eyes and strands")
            errors = [
                ref.rgb.astype("f") - cv2.addWeighted(mesh, 0.5, gs, 0.5, 0, dtype=cv2.CV_32F)
                for ref, mesh, gs in zip(
                    studio.refs, comparison.frames["Mesh"], comparison.frames["3DGS"], strict=True
                )
            ]
            hair = correct_hair(studio, calibrated, comparison, errors, step)
            candidate = replace(correct_face(studio, calibrated, errors, step), hair=hair)
            gain = consider(candidate, label)
            if gain <= 0.0001:
                step *= 0.45
                if step < 0.22:
                    break
            else:
                calibrated, comparison = current, best
                if gain < 0.001:
                    break
                step *= 0.88
        sheet = comparison_sheet(studio.refs, baseline, best)
        if age:
            current = replace(current, age=age)
        return Result(current, baseline.scores, best.scores, history, sheet)
    finally:
        ctx.release()


def from_scan(avatar, folder, progress, **kwargs):
    from .scan_archive import load_views
    from .tracking import Tracker

    progress("Reading the original eight photographs")
    # Avoid capturing a second CUDA graph while the live camera tracker is active.
    tracker = Tracker("cpu", status=progress)
    views = list(load_views(folder, tracker))
    del tracker
    return refine(avatar, views, progress, **kwargs)

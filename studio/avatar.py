"""GNM v4 avatar profiles, view selection, and shared-identity landmark fitting."""

import zipfile
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from .assets import MODELS
from .head import Parameters
from .scan_angles import CHIN_PITCH, FACE_TARGETS, PITCH_TOLERANCE, TOLERANCE, edge_cue
from .tracking import Crop, metadata
from .voice import CUES

SIZE = 2048
HAIR_LIMIT = 180000
FORMAT = "face-studio/gnm-head-v4/1"
PORTRAIT_FORMAT = "face-studio/gnm-head-v4/2"
CALIBRATED_FORMAT = "face-studio/gnm-head-v4/3"


@dataclass(frozen=True)
class Avatar:
    identity: np.ndarray
    texture: np.ndarray  # RGB, top left origin
    views: int
    yaw_span: float
    error_px: float
    iris: np.ndarray = field(default_factory=lambda: np.float32([0.28, 0.2, 0.14]))
    hair: np.ndarray = field(default_factory=lambda: np.empty((0, 11), "f"))
    eye_detail: np.ndarray | None = None
    refined: bool = False
    lighting: np.ndarray | None = None  # RGB scan illumination, see splats.PORTRAIT_LIGHT
    age: int = 0  # Relative appearance adjustment, not years.
    response: np.ndarray | None = None  # Signed RGB view coefficients, packed around 128

    @cached_property
    def surface(self):
        from .portrait import bake

        return bake(self)

    def __post_init__(self):
        if (
            self.identity.shape != (253,)
            or type(self.age) is not int
            or not -100 <= self.age <= 100
            or (
                self.response is not None
                and (self.response.dtype != np.uint8 or self.response.shape != (3, 512, 512, 4))
            )
            or self.identity.dtype != np.float32
            or not np.isfinite(self.identity).all()
            or np.abs(self.identity).max() > 128
            or self.texture.shape not in ((1024, 1024, 3), (SIZE, SIZE, 3))
            or self.texture.dtype != np.uint8
            or not 3 <= self.views <= 12
            or not 0 <= self.yaw_span <= 180
            or not 0 <= self.error_px < 1e4
            or self.iris.shape != (3,)
            or self.iris.dtype != np.float32
            or not ((self.iris >= 0) & (self.iris <= 1)).all()
            or self.hair.ndim != 2
            or self.hair.shape[1] != 11
            or len(self.hair) > HAIR_LIMIT
            or self.hair.dtype != np.float32
            or not np.isfinite(self.hair).all()
            or np.any(np.abs(self.hair) > 2)
            or (
                self.lighting is not None
                and (
                    not self.refined
                    or self.lighting.shape not in ((14, 3), (29, 3))
                    or self.lighting.dtype != np.float32
                    or not np.isfinite(self.lighting).all()
                    or np.abs(self.lighting).max() > 4
                )
            )
            or (
                self.eye_detail is not None
                and (self.eye_detail.shape != (64, 128, 3) or self.eye_detail.dtype != np.uint8)
            )
        ):
            raise ValueError("Invalid GNM v4 avatar data")

    def save(self, path):
        with Path(path).open("wb") as f:
            np.savez_compressed(
                f,
                format=CALIBRATED_FORMAT
                if self.lighting is not None
                else (PORTRAIT_FORMAT if self.refined else FORMAT),
                identity=self.identity,
                texture=self.texture,
                views=self.views,
                yaw=self.yaw_span,
                error=self.error_px,
                iris=self.iris,
                hair=self.hair,
                **({"age": self.age} if self.age else {}),
                **({"response": self.response} if self.response is not None else {}),
                **({"eye_detail": self.eye_detail} if self.eye_detail is not None else {}),
                **({"lighting": self.lighting} if self.lighting is not None else {}),
            )

    @classmethod
    def load(cls, path):
        with zipfile.ZipFile(path) as z:
            if (
                not 8 <= len(z.infolist()) <= 12
                or sum(t.file_size for t in z.infolist()) > 24_000_000
            ):
                raise ValueError("Unexpected avatar file contents")
        with np.load(path, allow_pickle=False) as data:
            version = data["format"].item()
            if version not in (FORMAT, PORTRAIT_FORMAT, CALIBRATED_FORMAT) or (
                ("lighting" in data) != (version == CALIBRATED_FORMAT)
            ):
                raise ValueError("Select a Face Studio GNM v4 profile")
            return cls(
                data["identity"],
                data["texture"],
                int(data["views"]),
                float(data["yaw"]),
                float(data["error"]),
                data["iris"],
                data["hair"],
                data.get("eye_detail"),
                version != FORMAT,
                data.get("lighting"),
                data["age"].item() if "age" in data else 0,
                data.get("response"),
            )

    @classmethod
    def portrait(cls, path):
        """Upgrade earlier captures in memory without modifying the source."""
        from .groom import portrait

        return portrait(cls.load(path))


def angles(pose, crop, width, height):
    """Measure turns relative to the lens as seen from the face."""
    forward = (pose.rotations[0] @ pose.rotations[1])[:, 2]
    # GNM rotations are in camera space. A face looking into the lens from
    # the side already has yaw in that space. Build the local viewing axes
    # at the detected face using the same projection as the mesh regressor.
    k = crop.intrinsics(width, height, size=1)[0]
    lens = np.array([k[0, 2] - 0.5, k[1, 2] - 0.5, -k[0, 0]])
    lens /= np.linalg.norm(lens)
    right = np.array([-lens[2], 0, lens[0]])
    right /= np.linalg.norm(right)
    down = np.cross(right, lens)
    x, y, z = forward @ right, forward @ down, forward @ lens
    return np.degrees([np.arctan2(x, z), np.arctan2(y, np.hypot(x, z))])


class ScanIssue(ValueError):
    """Recoverable photo problem with a specific spoken correction."""

    def __init__(self, cue, message=None):
        super().__init__(message or CUES[cue])
        self.cue = cue


@dataclass
class View:
    image: np.ndarray
    pose: Parameters
    points: np.ndarray
    sigma: np.ndarray
    yaw: float
    quality: float
    pitch: float = 0.0
    chin_up: bool = False

    @classmethod
    def take(cls, image, p, *, chin_up=False):
        if image is None or p is None:
            raise ScanIssue("visible", "Keep your face visible anywhere in the frame")
        h, w = image.shape[:2]
        yaw, pitch = angles(p.raw, p.crop, w, h)
        x, y = p.points.T
        if ((x < 0) | (x >= w) | (y < 0) | (y >= h)).mean() > 0.1:
            raise ScanIssue(
                edge_cue(
                    yaw,
                    left=(x < 0).mean() > 0.02,
                    right=(x >= w).mean() > 0.02,
                    top=(y < 0).mean() > 0.02,
                    bottom=(y >= h).mean() > 0.02,
                )
            )
        if max(np.ptp(x), np.ptp(y)) < 0.18 * min(h, w):
            raise ScanIssue("closer")
        if abs(yaw) > max(FACE_TARGETS) + TOLERANCE:
            raise ScanIssue("right" if yaw > 0 else "left")
        if abs(pitch) > CHIN_PITCH + (PITCH_TOLERANCE if chin_up else TOLERANCE):
            if pitch > 0:
                raise ScanIssue("raise", "Raise your chin slightly")
            raise ScanIssue("lower", "Lower your chin slightly")
        roi = p.crop.extract(image, 192, cv2.BORDER_REPLICATE)[0, 32:-32, 32:-32]
        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        if not 24 < gray.mean() < 239:
            raise ScanIssue("light", "Use even lighting on your face")
        detail = np.sqrt(cv2.Laplacian(gray, cv2.CV_32F).var())
        if detail < 2.2:
            raise ScanIssue("hold", "Hold still for a sharper image")
        uncertainty = float(np.median(p.sigmas)) * 448 / p.crop.side
        if uncertainty > 5:
            raise ScanIssue("hold", "Hold still for a clearer face track")
        # Prefer sharp, neutral frames. De-emphasize open mouths and closed eyes.
        activity = np.linalg.norm(p.raw.expression[[0, 100, 200, 201]])
        # Rank the actual face crop as well as the detector's small thumbnail.
        # A large, defocused still must not displace a sharp frontal reference.
        resolution = min(1024, max(192, round(p.crop.side)))
        native = p.crop.extract(image, resolution, cv2.BORDER_REPLICATE)[0]
        y = cv2.cvtColor(native, cv2.COLOR_RGB2GRAY)
        c = resolution // 5
        high = cv2.GaussianBlur(y[c:-c, c:-c], (3, 3), 0.6)
        energy = cv2.Laplacian(high, cv2.CV_32F).std()
        focus = float(np.clip(energy / 5, 0.5, 1.4))
        quality = focus * min(detail / 13, 1) / (max(0.8, uncertainty) * (1 + 0.24 * activity))
        # GNM camera Y points down. Express pitch in the guide's chin-up convention.
        return cls(
            image, p.raw, p.points, p.sigmas, float(yaw), float(quality), -float(pitch), chin_up
        )


def select_views(views, limit=9):
    """Keep the sharpest view per yaw interval before filling remaining slots."""
    ordered = sorted(views, key=lambda v: -v.quality)
    unique, others = {}, []
    for view in ordered:
        bucket = round(view.yaw / 10)
        if bucket in unique:
            others.append(view)
        else:
            unique[bucket] = view
    return (list(unique.values()) + others)[:limit]


def camera(view):
    h, w = view.image.shape[:2]
    return Crop(0, 0, 1).intrinsics(w, h, size=1)[0]


class Basis:
    """Evaluate fixed-pose skinning, which is affine in identity and expression."""

    def __init__(self):
        with np.load(MODELS / "gnm_head.npz") as d:
            self.base = d["template_vertex_positions"]
            self.joints = d["template_joint_positions"]
            self.id = d["vertex_identity_basis"]
            self.jid = d["joint_identity_basis"]
            self.expr = d["expression_basis"]
            self.corrective = d["pose_correctives_regressor"]
            self.weights = d["skinning_weights"].T.copy()
            self.parents = d["joint_parent_indices"]
            self.names = d["joint_names"]
            self.faces = d["triangles"]
            self.uv = d["triangle_uvs"]
            self.groups = dict(zip(d["vertex_group_names"], d["vertex_groups"]))
        self.lm = np.array(
            metadata("glr")["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"]
        )

    def neutral(self, identity):
        return (
            self.base + np.einsum("i,ivc->vc", identity, self.id),
            self.joints + np.einsum("i,ijc->jc", identity, self.jid),
        )

    def _transforms(self, pose):
        # The first row is the template. Remaining rows differentiate the
        # translation part of skinning through the identity-dependent joints.
        j = np.concatenate([self.joints[None], self.jid])
        origins = [j[:, 0].copy()]
        origins[0][0] += pose.translation
        world = [pose.rotations[0]]
        for i, parent in enumerate(self.parents[1:], 1):
            world.append(world[parent] @ pose.rotations[i])
            origins.append(origins[parent] + (j[:, i] - j[:, parent]) @ world[parent].T)
        rot = np.stack(world)
        offsets = np.stack(origins, 1) - np.einsum("jab,ijb->ija", rot, j)
        return rot, offsets

    def posed(self, pose, indices=slice(None)):
        rot, offsets = self._transforms(pose)
        off = offsets[0] + np.einsum("i,ijc->jc", pose.identity, offsets[1:])
        corr = (pose.rotations - np.eye(3, dtype="f")).flatten()
        vertices = self.base[indices] + np.einsum("i,ivc->vc", pose.identity, self.id[:, indices])
        vertices += np.einsum("i,ivc->vc", pose.expression, self.expr[:, indices])
        vertices += np.einsum("i,ivc->vc", corr, self.corrective.reshape(36, -1, 3)[:, indices])
        weights = self.weights[indices]
        return (
            np.einsum("vab,vb->va", (weights @ rot.reshape(4, 9)).reshape(-1, 3, 3), vertices)
            + weights @ off
        )

    def derivatives(self, pose):
        rot, offsets = self._transforms(pose)
        weights = self.weights[self.lm]
        r = (weights @ rot.reshape(4, 9)).reshape(-1, 3, 3)
        beta = np.einsum("vab,ivb->vai", r, self.id[:HEAD, self.lm])
        beta += np.einsum("vj,ijc->vci", weights, offsets[1 : HEAD + 1])
        expr = np.einsum("vab,ivb->vai", r, self.expr[EXPR[:, None], self.lm])
        return np.concatenate([beta, expr], axis=2)


HEAD = 170
EXPR = np.r_[0:8, 100:108, 200:216]
LOCAL = len(EXPR) + 6


class Observation:
    def __init__(self, rig, view, identity):
        self.view = view
        self.K = camera(view)
        src = view.pose
        self.pose = Parameters(identity, src.expression, src.rotations, src.translation)
        self.base = rig.posed(self.pose, rig.lm)
        self.jac = rig.derivatives(self.pose)
        self.center = self.base.mean(0)
        self.delta = np.zeros(LOCAL, dtype="f")
        self.precision = 1 / np.maximum(1.25, view.sigma) ** 2
        h, w = view.image.shape[:2]
        self.precision *= ((view.points >= 0) & (view.points < [w, h])).all(1)

    def linearize(self, beta):
        coeff = np.r_[beta, self.delta[:-6]]
        xyz = self.base + np.einsum("vci,i->vc", self.jac, coeff) - self.center
        r, t = self.delta[-6:-3], self.center + self.delta[-3:]
        pixels, j = cv2.projectPoints(xyz, r, t, self.K, None)
        residual = self.view.points - pixels[:, 0]
        err = np.linalg.norm(residual, axis=1)
        weight = self.precision / np.sqrt(1 + self.precision * err**2 / 6.25)
        # Chain the pinhole derivative through the corrective rigid rotation.
        dp = j[:, :6].astype("f").reshape(-1, 2, 6)
        dxyz = dp[:, :, 3:] @ cv2.Rodrigues(r)[0]
        a = np.concatenate([dxyz @ self.jac, dp], 2)
        return a.reshape(-1, HEAD + LOCAL), residual.ravel(), np.repeat(weight, 2), err

    def vertices(self, rig, identity):
        expr = self.pose.expression.copy()
        expr[EXPR] += self.delta[:-6]
        pose = Parameters(identity, expr, self.pose.rotations, self.pose.translation)
        r = cv2.Rodrigues(self.delta[-6:-3])[0]
        return (rig.posed(pose) - self.center) @ r.T + self.center + self.delta[-3:]


def fit(rig, views):
    """IRLS on 729 landmarks per view. Eliminate local pose/expression by Schur complement."""
    if len(views) < 3:
        raise ValueError("Capture at least three clear views")
    identities = np.stack([v.pose.identity for v in views])
    median = np.median(identities, 0)
    quality = np.array([v.quality for v in views], dtype="f")
    quality /= quality.mean()
    prior = np.average(np.clip(identities, median - 1, median + 1), axis=0, weights=quality)
    obs = [Observation(rig, v, prior) for v in views]
    beta = np.zeros(HEAD, dtype="f")
    # Priors keep uncertain anatomy near the robust GMR estimate.
    local_prior = np.float32([8] * len(EXPR) + [200] * 3 + [1e5, 1e5, 1e4])
    id_prior = 12 * len(views)
    for _ in range(5):
        lhs = np.eye(HEAD, dtype="f") * id_prior
        rhs = -id_prior * beta
        back = []
        for weight, o in zip(quality, obs):
            a, b, w, _err = o.linearize(beta)
            atw = a.T * (weight * w)
            normal = cv2.gemm(atw, a, 1, None, 0)
            r = np.einsum("ij,j->i", atw, b)
            normal[HEAD:, HEAD:] += np.diag(local_prior)
            r[HEAD:] -= local_prior * o.delta
            ok, elim = cv2.solve(
                normal[HEAD:, HEAD:],
                np.c_[normal[HEAD:, :HEAD], r[HEAD:]],
                flags=cv2.DECOMP_CHOLESKY,
            )
            if not ok:
                raise ValueError("Could not align the views. Try a slower turn.")
            cross = normal[:HEAD, HEAD:]
            lhs += normal[:HEAD, :HEAD] - cross @ elim[:, :HEAD]
            rhs += r[:HEAD] - cross @ elim[:, -1]
            back.append(elim)
        ok, step = cv2.solve(lhs, rhs[:, None], flags=cv2.DECOMP_CHOLESKY)
        if not ok:
            raise ValueError("Could not fit this capture. Try more even lighting.")
        step = step.ravel()
        step = np.clip(beta + step, -1.5, 1.5) - beta
        beta += step
        for o, elim in zip(obs, back):
            o.delta += elim[:, -1] - elim[:, :HEAD] @ step
    result = prior.copy()
    result[:HEAD] += beta
    errors = [np.median(o.linearize(beta)[-1]) for o in obs]
    if (
        not np.isfinite(errors).all()
        or np.median([e / v.image.shape[0] for e, v in zip(errors, views)]) > 0.035
    ):
        raise ValueError("Alignment was poor. Keep one face clearly visible during the scan.")
    return result, obs, float(np.median(errors))


def build(views, progress=lambda _text: None):
    from .appearance import appearance
    from .groom import refine
    from .reflectance import fit_response
    from .scalp import ScalpPhoto
    from .texture import bake

    photos = [v for v in views if isinstance(v, ScalpPhoto)]
    views = select_views([v for v in views if not isinstance(v, ScalpPhoto)])
    progress(f"Fitting one head across {len(views)} views")
    rig = Basis()
    identity, obs, error = fit(rig, views)
    progress("Estimating eye color and attaching hair")
    iris, hair, eyes = appearance(rig, identity, obs)
    progress("Aligning fine detail across the full-resolution photos")
    rgb = bake(rig, identity, obs, progress, hair)
    avatar = Avatar(
        identity,
        rgb,
        len(views) + len(photos),
        float(np.ptp([v.yaw for v in views])),
        error,
        iris,
        hair,
        eyes,
    )
    progress("Fitting strands around the crown and nape")
    return fit_response(refine(avatar, rig, photos), rig, obs, progress)

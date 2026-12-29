"""Register scan cameras once and compare the two production render paths offscreen."""

from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import moderngl as gl
import numpy as np

from .appearance import align, anchors, guide_mask
from .avatar import View
from .lids import margins
from .renderer import HeadRenderer
from .texture import normals

SIZE = 960
FLIP = np.float32([1, -1, -1])


def project(vertices, center, scale):
    p = vertices - center
    return SIZE / 2 + p[:, :2] * scale / (1 + 1.05 * p[:, 2:])


def register(view, obs, head, rig, avatar, anchor, scale):
    """Warp each original into the viewer's camera, preserving its expression."""
    if isinstance(view, View):
        v = obs.vertices(rig, avatar.identity)
        direction = v[anchor].mean(0) + [0, 0.024, 0]
        axis = np.cross(direction / np.linalg.norm(direction), [0, 0, 1])
        length = np.linalg.norm(axis)
        rotation = cv2.Rodrigues(axis * np.arcsin(min(length, 1)) / max(length, 1e-8))[0]
        v = (v @ rotation.T).astype("f")
        center = v[anchor].mean(0) + np.float32([0, 0.024, 0])
        rays = rotation @ np.linalg.inv(obs.K)
        src = cv2.perspectiveTransform(view.points[:, None], rays)[:, 0]
        dst = project(v[rig.lm], center, scale)
        transform, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
        if transform is None:
            raise ValueError("Could not register a face view to the scan.")
        warp = np.vstack([transform, [0, 0, 1]]) @ rays
    else:
        v = (head @ view.register(head).axes.T) * np.float32([1, 1, -1])
        center = v[anchor].mean(0) + np.float32([0, 0.024, 0])
        bounds = project(v[head[:, 1] > 0.216], center, scale)
        lo, hi = np.percentile(bounds, [0.25, 99.75], axis=0)
        cx, cy, width, height = view.pose.box
        ratio = np.median((hi - lo + 0.014 * scale) / [width, height])
        dx, dy = (lo + hi) * 0.5 - ratio * np.array([cx, cy])
        warp = np.array([[ratio, 0, dx], [0, ratio, dy], [0, 0, 1]])
    photo = cv2.warpPerspective(view.image, warp, (SIZE, SIZE), flags=cv2.INTER_CUBIC)
    return v, center, photo


class Reference:
    def __init__(self, view, obs, rig, avatar, head, anchor, camera):
        self.face = isinstance(view, View)
        self.zoom = 0.95 if self.face else 0.90
        self.scale = SIZE * 0.935 / 0.345 * self.zoom
        v, self.center, photo = register(view, obs, head, rig, avatar, anchor, self.scale)
        self.pose = SimpleNamespace(vertices=v, normals=normals(v, rig.faces))
        skull = anchors(rig.base)
        self.rotation, self.shift = align(head[skull], v[skull])
        self.rgb = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
        seg = camera.segment(photo)
        self.hair = guide_mask(
            cv2.resize(seg[:, :, 1], (SIZE, SIZE)), cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), 5
        )
        self.skin = cv2.resize(seg[:, :, 3], (SIZE, SIZE))
        self.regions = {"hair": self.hair > 0.56}
        if self.face:
            eye = np.zeros((SIZE, SIZE), "u1")
            lash = eye.copy()
            for i, (top, bottom) in enumerate(margins()[0]):
                if (i == 0 and view.yaw > 48) or (i == 1 and view.yaw < -48):
                    continue
                arc = project(v[np.r_[top, bottom[::-1]]], self.center, self.scale)
                polygon = np.rint(arc).astype("i")
                cv2.fillPoly(eye, [polygon], 1)
                cv2.polylines(lash, [polygon], True, 1, 7)
            lid = cv2.dilate(eye, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))) - eye
            self.regions.update(skin=self.skin > 0.56, eye=eye > 0, lid=lid > 0, lashes=lash > 0)

    def score(self, rgb, camera):
        diff = cv2.absdiff(self.rgb, rgb)
        result = {key: float(diff[mask].mean()) for key, mask in self.regions.items() if mask.any()}
        expected = cv2.resize(self.hair, (256, 256)) > 0.5
        actual = camera.segment(rgb[:, :, ::-1])[:, :, 1] > 0.5
        union = (expected | actual).sum()
        if union:
            result["outline"] = float((expected ^ actual).sum() / union * 50)
        return result


@dataclass
class Comparison:
    frames: dict
    errors: dict

    @property
    def scores(self):
        return {
            mode: float(np.mean(list(regions.values()))) for mode, regions in self.errors.items()
        }

    def improvement(self, previous):
        """The worse of the two relative gains. Never trade one renderer for the other."""
        return min(
            1 - value / max(previous.scores[mode], 1e-8) for mode, value in self.scores.items()
        )


class Studio:
    def __init__(self, ctx, avatar, rig, views, observations, progress):
        from .creator import rest_mesh
        from .scalp import ScanCamera

        self.ctx = ctx
        self.progress = progress
        self.camera = ScanCamera()
        self.scene = HeadRenderer()
        self.scene.configure()
        self.scene.initialize_buffers(ctx, photo_fit=True)
        self.scene.mirror = False
        self.fb = ctx.simple_framebuffer((SIZE, SIZE), components=3)
        self.rest = rest_mesh(avatar)
        head = self.rest.vertices * FLIP
        poses = {id(o.view): o for o in observations}
        self.refs = []
        for i, view in enumerate(views):
            progress(f"Registering photo {i + 1} / {len(views)}")
            self.refs.append(
                Reference(
                    view, poses.get(id(view)), rig, avatar, head, self.scene.anchor, self.camera
                )
            )

    def measure(self, avatar, stage):
        frames, errors = {}, {}
        for mode in ("Mesh", "3DGS"):
            self.progress(f"{stage}  ·  Rendering {mode} from all eight angles")
            self.scene.set_avatar(avatar, mode == "3DGS", self.rest)
            frames[mode] = []
            stats = {}
            for ref in self.refs:
                self.scene.zoom = ref.zoom
                self.scene.submit(ref.pose)
                self.scene.draw(self.fb)
                raw = self.fb.read(components=3, alignment=1)
                rgb = np.frombuffer(raw, "u1").reshape(SIZE, SIZE, 3)[::-1].copy()
                frames[mode].append(rgb)
                for key, error in ref.score(rgb, self.camera).items():
                    stats.setdefault(key, []).append(error)
            errors[mode] = {key: float(np.mean(values)) for key, values in stats.items()}
        if self.ctx.error != "GL_NO_ERROR":
            raise RuntimeError("Could not render the comparison on this GPU.")
        return Comparison(frames, errors)

    def probes(self, avatar):
        """Read UV, surface normal and eye coordinates before hair and lashes are composited."""
        ctx, scene = self.ctx, self.scene
        size = (SIZE, SIZE)
        target = ctx.framebuffer(
            [
                ctx.renderbuffer(size, components=4, dtype="f4" if i >= 2 else "f1")
                for i in range(5)
            ],
            ctx.depth_renderbuffer(size),
        )

        def read(index):
            raw = target.read(components=4, dtype="f4", attachment=index)
            return np.frombuffer(raw, "f").reshape(SIZE, SIZE, 4)[::-1]

        scene.set_avatar(avatar, False, self.rest)
        for ref in self.refs:
            if not ref.face:
                continue
            scene.zoom = ref.zoom
            scene.submit(ref.pose)
            scene.draw(self.fb)
            target.use()
            ctx.enable_only(gl.DEPTH_TEST)
            target.clear()
            scene.mesh.render()
            surface, normal, eye = read(2), read(3), read(4)
            if ctx.error != "GL_NO_ERROR":
                raise RuntimeError("Could not read the auxiliary photo comparison buffers.")
            yield ref, surface, normal, eye
        for item in (*target.color_attachments, target.depth_attachment):
            item.release()
        target.release()

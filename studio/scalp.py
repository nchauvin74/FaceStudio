"""Full-circle scan poses and orthographic registration of the two scalp photographs."""

from dataclasses import dataclass

import cv2
import numpy as np

from .appearance import guide_mask, strand_direction
from .assets import MODELS
from .scan_angles import (
    BACK_TOLERANCE,
    BACK_YAW,
    CROWN_PITCH,
    PITCH_TOLERANCE,
    TOLERANCE,
    difference,
    edge_cue,
    in_range,
)
from .scan_setup import pose_model


def correction(kind, yaw, pitch, roll):
    if kind == "rear":
        # HFHPE yaw increases when the wearer turns right, opposite to GNM.
        # The signed shortest turn also reverses the cue after an overshoot.
        turn = difference(BACK_YAW, yaw)
        if abs(turn) > BACK_TOLERANCE:
            if abs(turn) >= BACK_YAW - TOLERANCE:
                # Near front, don't let noise switch the initial choice of left.
                return "rear"
            if abs(turn) > 60:
                return "body_right" if turn > 0 else "body_left"
            return "rear_right" if turn > 0 else "rear_left"
        return "level" if abs(pitch) > 20 or abs(roll) > 19 else "hold"
    if kind == "top":
        if abs(roll) > 19:
            return "level"
        if abs(yaw) > 20:
            return "front"
        if not in_range(pitch, CROWN_PITCH, PITCH_TOLERANCE):
            return "lower" if pitch > CROWN_PITCH else "raise"
        return "hold"
    raise ValueError("Unknown hair view")


def camera_axes(yaw, pitch, roll):
    y, p, r = np.radians([-yaw, -pitch, roll])
    rotate = cv2.Rodrigues
    view = (
        rotate(np.float64([0, 0, r]))[0]
        @ rotate(np.float64([0, y, 0]))[0]
        @ rotate(np.float64([p, 0, 0]))[0]
    )
    view[1] *= -1
    return view.astype("f")


@dataclass
class HeadPose:
    box: tuple
    yaw: float
    pitch: float
    roll: float

    def cue(self, kind):
        return correction(kind, self.yaw, self.pitch, self.roll)


@dataclass
class ScalpPhoto:
    kind: str
    image: np.ndarray
    pose: HeadPose
    mask: np.ndarray
    crop: tuple

    def register(self, head):
        return RegisteredPhoto(self, head)


class ScanCamera:
    """A segmented head crop stays available even when the face tracker drops out."""

    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter

        pose_model()
        path = MODELS / "hfhpe.onnx"
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.engine = Interpreter(model_path=str(MODELS / "selfie.tflite"), num_threads=2)
        self.engine.allocate_tensors()
        self.input = self.engine.get_input_details()[0]["index"]
        self.output = self.engine.get_output_details()[0]["index"]

    def segment(self, image):
        rgb = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        self.engine.set_tensor(self.input, rgb[None].astype("f") / 127.5 - 1)
        self.engine.invoke()
        scores = self.engine.get_tensor(self.output)[0]
        probs = np.exp(scores - scores.max(2, keepdims=True))
        return probs / probs.sum(2, keepdims=True)

    def _head_mask(self, image):
        """Cover the entire sensor without stretching heads into a square."""
        h, w = image.shape[:2]
        scale = 256 / max(h, w)
        width, height = round(w * scale), round(h * scale)
        x, y = (256 - width) // 2, (256 - height) // 2
        region = np.s_[y : y + height, x : x + width]
        padded = np.full((256, 256, 3), 127, "u1")
        padded[region] = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        probs = self.segment(padded)[region]
        # Hair and face skin. Normalize the short side to 256 for the size
        # checks. The pose and final hair mask still use the source pixels.
        scale = 256 / min(h, w)
        size = (round(w * scale), round(h * scale))
        return (cv2.resize(probs[:, :, 1] + probs[:, :, 3], size) > 0.46).astype("u1")

    def _region(self, image):
        head = self._head_mask(image)
        head = cv2.morphologyEx(head, cv2.MORPH_CLOSE, np.ones((5, 5), "u1"))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(head, 8)
        if len(stats) <= 1:
            raise ValueError("visible")
        label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        x, y, bw, bh, area = stats[label].tolist()
        if area < 256:
            raise ValueError("visible")
        # Only substantial clipping at a real camera edge matters. A few
        # strands touching the edge or a cropped padding region are fine.
        left, right = (labels[:, [0, -1]] == label).sum(0) > 0.25 * bh
        top = (labels[0] == label).sum() > 0.25 * bw
        bottom = bh < 1.55 * bw and (labels[-1] == label).sum() > 0.25 * bw
        return (x, y, bw, bh, area), {"left": left, "right": right, "top": top, "bottom": bottom}

    def face_edge(self, view):
        """A turned face can have visible landmarks but a clipped skull."""
        h, w = view.image.shape[:2]
        lo, hi = view.points.min(0), view.points.max(0)
        margin = (hi - lo).max() * 0.35
        if min(*lo, w - hi[0], h - hi[1]) > margin:
            return None
        try:
            (x, y, bw, bh, _), edges = self._region(view.image)
        except ValueError:
            # A missing hair mask must never veto otherwise good landmarks.
            return None
        cx, cy = (lo + hi) * (128 / min(h, w))
        if x <= cx <= x + bw and y <= cy <= y + bh:
            return edge_cue(view.yaw, **edges)
        return None

    def estimate(self, image):
        h, w = image.shape[:2]
        (x, y, bw, bh, area), edges = self._region(image)
        if not any(edges.values()):
            if bw < 32 or bh < 40 or area < 1100:
                raise ValueError("closer")
            if not 0.46 < bw / bh < 1.66 or area < 0.32 * bw * bh:
                raise ValueError("visible")
        # Limit the amount of hanging hair below the jaw in the pose crop.
        bh = min(bh, round(1.42 * bw))
        scale = min(h, w) / 256
        cx, cy = (x + 0.5 * bw) * scale, (y + 0.5 * bh) * scale
        size = max(bw, bh) * scale
        angles = self._angles(image, cx, cy, 1.1 * size)
        if angles is None and (edges["left"] or edges["right"]):
            # Clipping underestimates head size. A wider crop can recover
            # the turn direction for a spoken cue even without landmarks.
            angles = self._angles(image, cx, cy, 1.35 * size)
        # HFHPE yaw has the opposite sign to GNM in the raw camera frame.
        move = edge_cue(-angles[0] if angles is not None else None, **edges)
        if move:
            raise ValueError(move)
        if angles is None:
            raise ValueError("hold")
        yaw, pitch, roll = angles
        if abs(yaw) < 50 and pitch < -20:
            # A bowed head sometimes jumps between moderate and extreme
            # pitch on a small crop change. Vote on this very same frame.
            samples = [angles]
            for factor in (1.0, 1.05, 1.17, 1.24):
                other = self._angles(image, cx, cy, factor * size)
                if other is not None and abs(other[0]) < 50:
                    samples.append(other)
            if len(samples) >= 3:
                # Pick an observed pitch instead of interpolating across a jump.
                yaw, pitch, roll = sorted(samples, key=lambda a: a[1])[len(samples) // 2]
        return HeadPose((cx, cy, bw * scale, bh * scale), float(yaw), float(pitch), float(roll))

    def _angles(self, image, cx, cy, size):
        m = np.float32([[size / 128, 0, cx - size / 2], [0, size / 128, cy - size / 2]])
        crop = cv2.warpAffine(
            image,
            m,
            (128, 128),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, mean=(127.5,) * 3, swapRB=True)
        self.net.setInput(blob)
        pairs, confidence = self.net.forward(["cos_sin", "kappa"])
        yaw, pitch, roll = np.degrees(np.arctan2(pairs[0, 1::2], pairs[0, ::2]))
        if not np.isfinite([yaw, pitch, roll, *confidence[0]]).all() or min(confidence[0, :2]) < 5:
            return None
        return yaw, pitch, roll

    def take(self, image, kind):
        pose = self.estimate(image)
        cue = pose.cue(kind)
        if cue != "hold":
            raise ValueError(cue)
        cx, cy, bw, bh = pose.box
        h, w = image.shape[:2]
        pad = int(0.64 * max(bw, bh))
        x, y = max(0, int(cx) - pad), max(0, int(cy) - pad)
        crop = image[y : min(h, int(cy) + pad), x : min(w, int(cx) + pad)]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (192, 192), interpolation=cv2.INTER_AREA)[32:-32, 32:-32]
        if not 6 < small.mean() < 249 or cv2.Laplacian(small, cv2.CV_32F).std() < 1.6:
            raise ValueError("retry")
        hair = self.segment(crop)[:, :, 1]
        mask = guide_mask(cv2.resize(hair, gray.shape[::-1]), gray, max(2, min(14, pad // 90)))
        return ScalpPhoto(kind, image, pose, mask, (x, y))


class RegisteredPhoto:
    """Project fitted scalp samples into a still. Preserve measured color and line direction."""

    def __init__(self, photo, head):
        self.photo = photo
        pose = photo.pose
        self.axes = camera_axes(pose.yaw, pose.pitch, pose.roll)
        cx, cy, bw, bh = pose.box
        x, y = photo.crop
        # A weak-perspective crop fit using the fitted skull, excluding neck and shoulders.
        skull = head[head[:, 1] > 0.216]
        screen = skull @ self.axes[:2].T
        lo, hi = np.percentile(screen, [0.25, 99.75], axis=0)
        self.scale = np.float32(
            np.median([bw / (hi[0] - lo[0] + 0.019), bh / (hi[1] - lo[1] + 0.019)])
        )
        self.offset = np.float32([cx - x, cy - y]) - 0.5 * (hi + lo) * self.scale
        h, w = photo.mask.shape
        self.rgb = photo.image[y : y + h, x : x + w, ::-1]
        self.gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)

    def sample(self, points, normals, flow=None):
        xy = (points @ self.axes[:2].T) * self.scale + self.offset
        x, y = np.rint(xy).astype(int).T
        h, w = self.photo.mask.shape
        confidence = np.clip((normals @ self.axes[2] - 0.15) / 0.6, 0, 1)
        confidence *= (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = x.clip(0, w - 1), y.clip(0, h - 1)
        coverage = np.clip((self.photo.mask[y, x] - 0.2) / 0.58, 0, 1)
        color = self.rgb[y, x].astype("f") / 255
        if flow is None:
            return confidence, coverage, color
        axis, coherence = strand_direction(self.gray, y, x, max(1.2, self.scale * 0.00048))
        tangent = axis[:, :2] @ self.axes[:2]
        # Lift the undirected photograph line onto the local tangent plane.
        tangent -= (
            self.axes[2]
            * (np.sum(tangent * normals, axis=1) / np.maximum(normals @ self.axes[2], 0.15))[
                :, None
            ]
        )
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
        tangent[np.sum(tangent * flow, axis=1) < 0] *= -1
        return confidence, coverage, color, tangent, coherence

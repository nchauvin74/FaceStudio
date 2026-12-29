"""Single-face tracking with GLR Edge XXS followed by GMR ViT-L."""

import json
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from .assets import MODELS, prepare
from .head import Head, Parameters


class LiteModel:
    backend = "LiteRT CPU"

    def __init__(self, path, signature):
        from ai_edge_litert.interpreter import Interpreter

        self.interpreter = Interpreter(model_path=str(path), num_threads=6)
        self.run = self.interpreter.get_signature_runner(signature)

    def __call__(self, **inputs):
        return self.run(**inputs)


def metadata(model):
    return json.loads((MODELS / model / "metadata.json").read_text("utf8"))


@dataclass(frozen=True)
class Crop:
    x: float
    y: float
    side: float

    @classmethod
    def box(cls, x, y, w, h, margin=0.20):
        side = max(w, h) * (1 + margin)
        return cls(x + (w - side) * 0.5, y + (h - side) * 0.5, side)

    def extract(self, image, size, border):
        scale = size / self.side
        transform = np.float32([[scale, 0, -self.x * scale], [0, scale, -self.y * scale]])
        if scale < 0.5:
            # As in GNM's ROI utility, prefilter large crops before the warp.
            image = cv2.resize(
                image, None, fx=2 * scale, fy=2 * scale, interpolation=cv2.INTER_AREA
            )
            transform[:, :2] /= 2 * scale
        crop = cv2.warpAffine(image, transform, (size, size), borderMode=border)
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)[None]

    def intrinsics(self, w, h, size=252):
        scale = size / self.side
        focal = np.hypot(w, h) * scale / (2 * np.tan(np.pi / 6))
        return np.float32(
            [
                [
                    [focal, 0, (w / 2 - self.x) * scale],
                    [0, focal, (h / 2 - self.y) * scale],
                    [0, 0, 1],
                ]
            ]
        )

    def map(self, points, size=448):
        return points * (self.side / size) + np.float32([self.x, self.y])


@dataclass
class Prediction:
    points: np.ndarray
    sigmas: np.ndarray
    crop: Crop
    raw: Parameters
    pose: Parameters
    vertices: np.ndarray
    normals: np.ndarray
    ms: tuple


class Tracker:
    def __init__(self, device="auto", status=lambda msg: None):
        status("Checking model files")
        prepare(status)
        status("Starting inference engine")
        import torch

        torch.set_num_threads(4)
        cv2.setNumThreads(2)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            from .cuda import CudaModel

            model = CudaModel
        else:
            model = LiteModel
        self.backend = model.backend
        status(f"Loading GNM Landmarks  /  {self.backend}")
        self.glr = model(MODELS / "glr/model.tflite", "serving_default")
        status(f"Loading GNM Mesh Regressor  /  {self.backend}")
        self.gmr = model(MODELS / "gmr/model.tflite", "inference_with_camera_to_image")
        status("Preparing the head mesh")
        self.head = Head(device)
        self.detector = cv2.FaceDetectorYN_create(str(MODELS / "yunet.onnx"), "", (320, 320), 0.7)
        self.reset()

    def reset(self):
        self.roi = self.pose = self.last_sigma = None

    def locate(self, frame):
        h, w = frame.shape[:2]
        scale = min(512 / max(w, h), 1)
        size = (round(w * scale), round(h * scale))
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        self.detector.setInputSize(size)
        faces = self.detector.detect(small)[1]
        if faces is None:
            return None
        x, y, width, height = max(faces, key=lambda f: f[2] * f[3])[:4] / scale
        return Crop.box(x, y, width, height, 0.35)

    def landmarks(self, frame):
        h, w = frame.shape[:2]
        roi = self.roi or self.locate(frame)
        if roi is None:
            return None
        output = self.glr(image=roi.extract(frame, 448, cv2.BORDER_CONSTANT))
        points = roi.map(output["landmarks_pixel"][0])
        sigma = np.sqrt(np.maximum(0, output["landmarks_variances"][0, :, 0]))
        median = float(np.median(sigma))
        visible = ((points >= 0) & (points < [w, h])).all(axis=1)
        if (
            not np.isfinite(points).all()
            or not np.isfinite(sigma).all()
            or median > 12
            or visible.mean() < 0.6
            or (self.last_sigma and median > max(5, self.last_sigma * 2.5))
        ):
            return None
        box = Crop.box(*points.min(0), *np.ptp(points, axis=0))
        if not 32 < box.side < max(w, h) * 1.7:
            return None
        self.roi, self.last_sigma = box, median
        return points, sigma * (roi.side / 448), box

    def predict(self, frame, smoothing=True, lock=False, identity=None, *, expression_gain=1.0):
        start = perf_counter()
        landmarks = self.landmarks(frame)
        if landmarks is None:
            self.reset()
            return None
        points, sigmas, crop = landmarks
        mid = perf_counter()
        output = self.gmr(
            color_image=crop.extract(frame, 252, cv2.BORDER_REPLICATE),
            camera_to_image=crop.intrinsics(*frame.shape[1::-1]),
        )
        if not all(np.isfinite(a).all() for a in output.values()):
            self.reset()
            return None
        raw = Parameters.decode(output)
        if self.pose is None:
            self.pose = raw
        elif smoothing:
            self.pose = raw.smooth(self.pose, 0.68, lock)
        elif lock:
            self.pose = Parameters(
                self.pose.identity, raw.expression, raw.rotations, raw.translation
            )
        else:
            self.pose = raw
        end = perf_counter()
        # Keep the camera estimate independent of the selected avatar. This
        # allows new scans and switching back without contaminating the filter.
        pose = self.pose
        if identity is not None:
            pose = Parameters(identity, pose.expression, pose.rotations, pose.translation)
        # Apply only to this output. Keep the measured pose and filter history
        # independent of expression strength, including when the slider resets.
        if expression_gain != 1.0:
            pose = self.head.expression_control.apply(pose, expression_gain)
        vertices, normals = self.head.surface(pose)
        times = (mid - start, end - mid, perf_counter() - end)
        return Prediction(
            points, sigmas, crop, raw, pose, vertices, normals, tuple(t * 1000 for t in times)
        )

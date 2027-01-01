"""Suggest Gradium casting categories locally from high-resolution scan stills."""

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from .assets import MODELS, fetch
from .voice_preferences import AGE_GROUPS

# TinyLens Apache-2.0 FP32 exports. Both use identical 224px RGB preprocessing.
_MODELS = {
    "age": (
        "38c205158782aedb60f43fe3c914c914e1541707",
        "b95a484ce6cc54408671c9de8d2ee2ea238032a238fc1da22b1001b535fec559",
    ),
    "gender": (
        "3a1ad6c4823ac3f629ebbbbbf674019696491205",
        "77abc23d3abda51216871008bc3d2a3aecc55261a3019677f2adc020932414af",
    ),
}


@dataclass(frozen=True)
class Estimate:
    gender: str | None = None
    age_group: str | None = None


def face_crop(image, face):
    """Correct roll with YuNet eye landmarks and sample from the original BGR still."""
    x, y, w, h = face[:4]
    eyes = face[6:8] - face[4:6]
    if min(w, h) < 100 or np.linalg.norm(eyes) < 36:
        return None
    center = np.array([x + w / 2, y + h / 2])
    size = max(w, h) * 1.25
    if np.any(center - size * 0.4 < 0) or np.any(center + size * 0.4 > image.shape[1::-1]):
        return None
    angle = np.degrees(np.arctan2(eyes[1], eyes[0]))
    matrix = cv2.getRotationMatrix2D(tuple(map(float, center)), float(angle), float(448 / size))
    matrix[:, 2] += 224 - center
    crop = cv2.warpAffine(image, matrix, (448, 448), borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)


def _probabilities(kind, batch):
    import onnxruntime as ort

    revision, digest = _MODELS[kind]
    name = f"{kind}-classifier-small"
    path = MODELS / "voice-match" / f"{name}.onnx"
    fetch(
        path, f"https://huggingface.co/tinylens/{name}/resolve/{revision}/onnx/model.onnx", digest
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    logits = session.run(None, {"pixel_values": batch})[0]
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    scores /= scores.sum(axis=1, keepdims=True)
    # Average mirrors before counting distinct views.
    return scores.reshape(len(batch) // 2, 2, -1).mean(axis=1)


def _gender(scores):
    if scores is None or not np.isfinite(scores).all():
        return None
    # TinyLens class order is female, male. Require agreement across views.
    male = scores[:, 1]
    threshold = 0.9 if len(male) == 1 else 0.8
    if np.median(male) >= threshold and np.min(male) > 0.5:
        return "male"
    if np.median(1 - male) >= threshold and np.max(male) < 0.5:
        return "female"
    return None


def _age_group(scores):
    if scores is None or not np.isfinite(scores).all():
        return None
    # Combine FairFace bins into <20, 20–29, 30–39, 40–59 and 60+ voice categories.
    groups = np.add.reduceat(scores, [0, 3, 4, 5, 7], axis=1)
    if np.ptp(groups.argmax(axis=1)) > 1:
        return None
    mean = groups.mean(axis=0)
    second, best = np.sort(mean)[-2:]
    if best < (0.45 if len(groups) == 1 else 0.4) or best - second < 0.1:
        return None
    return AGE_GROUPS[mean.argmax()]


def estimate(crops):
    """Return independent hints. Missing or inconclusive predictions are optional."""
    if not crops:
        return Estimate()
    images = np.stack([view for crop in crops for view in (crop, crop[:, ::-1])])
    rgb = images[..., ::-1].astype(np.float32) / 255
    rgb -= (0.485, 0.456, 0.406)
    rgb /= (0.229, 0.224, 0.225)
    batch = np.ascontiguousarray(rgb.transpose(0, 3, 1, 2))

    def predict(kind):
        try:
            return _probabilities(kind, batch)
        except Exception as exc:  # noqa: BLE001 - optional download or native ONNX failure
            logging.getLogger(__name__).warning(
                "Voice %s estimate unavailable (%s)", kind, type(exc).__name__
            )
            return None

    return Estimate(_gender(predict("gender")), _age_group(predict("age")))

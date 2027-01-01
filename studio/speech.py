"""Phonon audio, speech-driven pose and camera-independent animation of a saved rig."""

from dataclasses import dataclass
from math import sin
from types import SimpleNamespace

import cv2
import numpy as np

from .assets import ROOT
from .head import Head, Parameters
from .voice_match import phonon


def resample(audio, source, dest):
    audio = np.asarray(audio, np.float32).reshape(-1)
    if source == dest:
        return audio
    size = max(1, round(len(audio) * dest / source))
    return cv2.resize(
        audio.reshape(1, -1),
        (size, 1),
        interpolation=cv2.INTER_AREA if source > dest else cv2.INTER_LINEAR,
    ).ravel()


@dataclass
class Clip:
    samples: np.ndarray
    rate: int
    frames: object

    def pose(self, t):
        # The playback clock, not the number of GUI redraws, determines the pose.
        last = len(self.frames[0]) - 1
        index = max(0.0, min(t * 25, last))
        i = int(index)
        j = min(i + 1, last)
        f = np.float32(index - i)
        return tuple(a[i] + f * (a[j] - a[i]) for a in self.frames)


class Speech:
    def __init__(self, lang):
        from callable_lipsync import Gnm, LipSync

        self.tts = phonon(lang)
        self.model = "31M" if self.tts.languages == ["en"] else "40M"
        self.motion = LipSync("tiny", ahead=0.32, expressiveness=1.65, threads=1)
        self.convert = Gnm()

    def synthesize(self, text, voice, seed=None):
        samples = self.tts.synth(text, voice=voice, seed=seed)
        rate = self.tts.sample_rate
        if len(samples) == 0 or not np.isfinite(samples).all():
            raise RuntimeError("Phonon returned empty or invalid audio.")
        audio = resample(samples, rate, 16000)
        self.motion.reset(seed=seed)
        frames = np.concatenate(
            (self.motion(np.pad(audio, (0, -len(audio) % 640))), self.motion.flush())
        )
        return Clip(samples, rate, self.convert(frames))


class Animator:
    def __init__(self, avatar):
        import torch

        torch.set_num_threads(4)
        self.head = Head("cpu")
        self.identity = avatar.identity
        with np.load(ROOT / "assets/expressions.npz") as shapes:
            self.blink = shapes["BlinkLeft"] + shapes["BlinkRight"]
            self.smile = shapes["SmileWide"]
        self.attention = 0.0
        self.thinking = 0.0

    def pose(self, t, state, playback, gain):
        self.attention += 0.12 * ((state == "Hearing you") - self.attention)
        self.thinking += 0.09 * ((state == "Thinking") - self.thinking)
        blink = max(0.0, 1 - abs((t + 0.33 * sin(0.83 * t)) % 3.75 - 1.8) / 0.115)
        expression = self.smile * (0.043 + 0.08 * self.attention) + self.blink * blink
        angles = np.zeros((4, 3), np.float32)
        angles[0, 0] = 0.007 * sin(1.6 * t)
        angles[1] = (
            0.014 * sin(1.05 * t) + 0.038 * self.attention * sin(5 * t),
            0.025 * sin(0.95 * t),
            0.015 * sin(1.41 * t),
        )
        angles[2:, 1] = 0.018 * np.tanh(6 * sin(1.9 * t)) - angles[1, 1] + 0.13 * self.thinking
        angles[2:, 0] = -0.07 * self.thinking - angles[1, 0]
        translation = np.zeros(3, np.float32)
        if playback is not None:
            clip, elapsed = playback
            weight = np.float32(
                np.clip(min(elapsed / 0.08, (len(clip.samples) / clip.rate - elapsed) / 0.11), 0, 1)
            )
            motion, turns, shift = clip.pose(elapsed)
            expression += weight * (motion - expression)
            angles += weight * (turns - angles)
            # Keep the listener near the center of gaze during larger spoken nods.
            angles[2:, :2] -= 0.58 * weight * (angles[:2, :2].sum(axis=0) + angles[2:, :2])
            translation += weight * shift
        matrices = np.stack([cv2.Rodrigues(r)[0] for r in angles])
        pose = Parameters(self.identity, expression.astype("f"), matrices, translation)
        return self.head.expression_control.apply(pose, gain)

    def frame(self, t, state, playback, gain):
        vertices, normals = self.head.surface(self.pose(t, state, playback, gain))
        flip = np.float32([1, -1, -1])
        return SimpleNamespace(vertices=vertices * flip, normals=normals * flip)

"""Offline English scan cues. Phonon runs at setup, never on the capture thread."""

import sys
import time
import wave

from .assets import MODELS

CUES = {
    "front": "Look straight at the camera.",
    "left": "Turn your head a little to your left.",
    "right": "Turn your head a little to your right.",
    "left25": "Turn your head twenty five degrees to your left.",
    "left60": "Keep turning left, to about sixty degrees.",
    "right25": "Face forward, then turn twenty five degrees to your right.",
    "right60": "Keep turning right, to about sixty degrees.",
    "straight": "Keep your nose pointing straight ahead.",
    "chin_up": "Face forward and lift your chin about thirty degrees.",
    "visible": "Keep your head in view. Anywhere in the frame is fine.",
    "closer": "Move towards the camera.",
    "away": "Move away from the camera.",
    "move_forward": "Move your head forward.",
    "move_back": "Move your head backward.",
    "move_left": "Shift your head to your left.",
    "move_right": "Shift your head to your right.",
    "move_up": "Move your head up without tilting it.",
    "move_down": "Move your head down without tilting it.",
    "level": "Keep your head level.",
    "top": "Face forward and look down about sixty degrees. Show the top of your head.",
    "lower": "Lower your chin a little more.",
    "raise": "Raise your chin slightly.",
    "rear": "Turn your chair or body to your left until you face away from the camera.",
    "body_left": "Keep turning your body to your left.",
    "body_right": "Keep turning your body to your right.",
    "rear_left": "Turn your head a little more to your left.",
    "rear_right": "Turn your head a little more to your right.",
    "hold": "Hold still.",
    "retry": "Let's try that photo again.",
    "done": "Scan complete. You can face the camera again.",
    "stop": "Scan paused. Face the camera to check the screen.",
    "light": "Check the light and keep your face visible.",
}
MODELS_BY_SIZE = ("phonon-6.8m-en", "phonon-31m-en")


def cue_folder(model):
    return MODELS / model / "scan-en-v4"


class Voice:
    def __init__(self):
        self.model = next(
            (
                m
                for m in MODELS_BY_SIZE
                if all((cue_folder(m) / f"{k}.wav").is_file() for k in CUES)
            ),
            None,
        )
        self.enabled = self.model is not None and sys.platform == "win32"
        self.last = None
        self.until = self.repeat = 0.0

    def stop(self):
        if self.last and sys.platform == "win32":
            import winsound

            try:
                winsound.PlaySound(None, 0)
            except RuntimeError:
                self.enabled = False
        self.last = None
        self.until = self.repeat = 0.0

    def say(self, key, *, urgent=False):
        if not self.enabled:
            return
        now = time.monotonic()
        if not urgent and (now < self.until or (self.last == key and now < self.repeat)):
            return
        import winsound

        file = cue_folder(self.model) / f"{key}.wav"
        try:
            with wave.open(str(file), "rb") as wav:
                duration = wav.getnframes() / wav.getframerate()
            winsound.PlaySound(
                str(file), winsound.SND_ASYNC | winsound.SND_FILENAME | winsound.SND_NODEFAULT
            )
        except (RuntimeError, OSError, EOFError, wave.Error):
            self.enabled = False
            return
        self.last = key
        self.until = now + duration + 0.25
        self.repeat = self.until + 3.0

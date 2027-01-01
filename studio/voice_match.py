"""Rank Phonon voices by saved preferences or local photo estimates, then articulation."""

import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .assets import MODELS, ROOT, face_detector, fetch, verified
from .scan_archive import matching_scan, read_photos
from .scan_setup import download
from .voice_estimator import Estimate, estimate, face_crop
from .voice_preferences import AGE_GROUPS, preference_for

# Use the same sentence for every audition in a language. None of it is played.
LANGUAGES = {
    "en": ("English", "Hello, it's good to see you. How are you?"),
    "fr": ("French", "Bonjour, ça me fait plaisir de te voir. Comment ça va ?"),
    "de": ("German", "Hallo, schön dich zu sehen. Wie geht es dir?"),
    "es": ("Spanish", "Hola, me alegro de verte. ¿Cómo estás?"),
    "pt": ("Portuguese", "Olá, é bom ver você. Como vai?"),
    "it": ("Italian", "Ciao, che bello vederti. Come stai?"),
    "nl": ("Dutch", "Hallo, fijn je te zien. Hoe gaat het?"),
    "ar": ("Arabic", "مرحباً، يسعدني أن أراك. كيف حالك؟"),
    "fi": ("Finnish", "Hei, hauska nähdä. Mitä kuuluu?"),
    "hi": ("Hindi", "नमस्ते, आपसे मिलकर अच्छा लगा। आप कैसे हैं?"),
    "ja": ("Japanese", "こんにちは。お会いできて嬉しいです。お元気ですか？"),
    "ko": ("Korean", "안녕하세요, 만나서 반가워요. 잘 지내세요?"),
    "no": ("Norwegian", "Hei, hyggelig å se deg. Hvordan går det?"),
    "pl": ("Polish", "Cześć, miło cię widzieć. Jak się masz?"),
    "sv": ("Swedish", "Hej, kul att se dig. Hur mår du?"),
}
# Keep every natural speaker in the multilingual locales. Gradium also publishes
# English fantasy characters under the separate "characters" locale.
CATALOG = "6eb682034a8b7ddf8b0cc14664975b93f1bcb403"
REVISIONS = {
    "multilingual": "fa10c749e661c88989b7cf5506243ec6f3ee71f1",
    "ar": "4f52961f3d54c357184dda81d5dd50868b581fb5",
    "hi": "e183586d644ac7bcc624a6403fa37b4d320a5b04",
    "it": "bfa2cc2b9d434d2f9a8ffd2f44bccb39350f27aa",
    "ja": "d2ed5e71c62c70cb15ec4204ed0b321a6165256e",
    "ko": "20c9f3a7eafa84c1cf0edbd91133dee6f9b650d2",
    "nl": "27a534c826221d7edb2a947d17ee94c994f54f04",
    "no": "f104b8e900adb7355f35f15d999db51de194b68d",
    "sv": "c99fded77b0d8626d7090353700a30c22c17bb0e",
    "fi": "ff48985411b20717c71632695857095294987f8f",
    "pl": "99b316961fc43dc50cae1161a291956330f6410a",
}


# A second, declarative line balances the greeting's question intonation.
MULTILINGUAL = {
    "en": "We can meet by the blue door before five.",
    "fr": "On peut se retrouver devant la porte bleue avant cinq heures.",
    "de": "Wir können uns vor fünf an der blauen Tür treffen.",
    "es": "Podemos vernos en la puerta azul antes de las cinco.",
    "pt": "Podemos nos encontrar na porta azul antes das cinco.",
}
MULTILINGUAL_FILES = {
    "config.json": "e312ab694d5ec1f79ccea520a2eeec989969ce07e9b4189ae7e9ad8e035ef82e",
    "tokenizer.json": "a5e8c6060bf927ed367314f21355148fdf4acff6fadb94e49c86bc7182449433",
    "default-voice.safetensors": "dc537478eaadc1a5257fcda2e3501ab81e14c111a5d95a5838f350db2afd0f1a",
    "model.q8.gguf": "96fa067813244e0c6c5997b98ec2596b65ec8574b14916b48e97db056ff97e27",
}


def prepare_voice(lang):
    from huggingface_hub import hf_hub_download

    group = "multilingual" if lang in MULTILINGUAL else lang
    model = "phonon-40m-" + group

    def intact(path):
        return (
            verified(path, MULTILINGUAL_FILES[path.name])
            if group == "multilingual"
            else path.is_file()
        )

    for filename in MULTILINGUAL_FILES:
        path = MODELS / model / filename
        if intact(path):
            continue
        try:
            hf_hub_download(
                "gradium/" + model,
                filename,
                revision=REVISIONS[group],
                local_dir=path.parent,
                token=True,
                force_download=path.exists(),
            )
        except (OSError, ValueError) as error:
            if lang == "en":
                # Preserve English on installations without the gated model.
                download("phonon-31m-en")
                return "phonon-31m-en"
            raise RuntimeError(
                f"Check access at https://huggingface.co/gradium/{model} and sign in with "
                "hf auth login, then retry. English needs no account."
            ) from error
        if not intact(path):
            raise RuntimeError(f"Invalid {model}/{filename}. Check the installed files and retry.")
    return model


def phonon(lang):
    import ptts

    model = prepare_voice(lang)
    return ptts.TTS(str(MODELS / model), lang=lang, quant="q8")


def mouth_ratio(face):
    """Roll and scale invariant measure. Reject small and heavily occluded faces."""
    eye1, eye2, _, left, right = face[4:14].reshape(5, 2)
    eyes = np.linalg.norm(eye1 - eye2)
    if eyes < 32:
        return None
    ratio = float(np.linalg.norm(left - right) / eyes)
    return ratio if 0.48 < ratio < 1.20 else None


def reference_faces(avatar, *, include_crops=True):
    folder = matching_scan(avatar)
    widths = []
    crops = []
    if folder:
        detector = cv2.FaceDetectorYN_create(str(face_detector()), "", (320, 320), 0.8)
        for target, image in read_photos(folder):
            if target not in (0, 25, -25):
                continue
            height, width = image.shape[:2]
            scale = min(1, 1280 / width)
            size = (round(width * scale), round(height * scale))
            detector.setInputSize(size)
            _, faces = detector.detect(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
            if faces is not None and len(faces) == 1:
                ratio = mouth_ratio(faces[0])
                if ratio is not None:
                    widths.append(ratio)
                    if include_crops:
                        # Transfer the detection to the original high-resolution still.
                        box = faces[0, :14].reshape(-1, 2) * [width / size[0], height / size[1]]
                        crop = face_crop(image, box.ravel())
                        if crop is not None:
                            crops.append(crop)
            if target == -25:
                break
    return widths, crops


@dataclass(frozen=True)
class Articulation:
    target: np.ndarray
    width: float
    basis: np.ndarray
    eyes: float
    photos: int

    @classmethod
    def measure(cls, avatar, head, ratios):
        # Project the same mouth corners as ExpressionControl, in head-local
        # coordinates. No frame tracking, identity classifier or biometric lookup.
        joints = head.joints.numpy() + (avatar.identity @ head.joint_basis.numpy()).reshape(4, 3)
        eyes = np.linalg.norm(joints[2] - joints[3])
        ids = [4573, 10701]
        corners = head.rest.numpy()[ids] + np.einsum(
            "i,ijc->jc", avatar.identity, head.basis[:253].numpy().reshape(253, -1, 3)[:, ids]
        )
        rest = float((corners[0, 0] - corners[1, 0]) / eyes)
        probe = head.expression_control.mouth
        # Use the measured range for a good scan. Fall back towards a modest
        # speaking excursion around the fitted width for sparse/oblique views.
        target = rest + np.array([-0.038, 0, 0.038])
        if ratios:
            observed = np.clip(np.percentile(ratios, [10, 50, 90]), rest - 0.10, rest + 0.10)
            target += (observed - target) * len(ratios) / 4
        return cls(
            target,
            rest,
            (probe[:, 0] - probe[:, 3]),
            float(eyes),
            len(ratios),
        )

    def score(self, excursion):
        estimated = self.width + excursion / self.eyes
        return np.abs(estimated - self.target) @ [0.25, 0.5, 0.25]


def calibrate(speech, lang, name, key, basis, digest):
    # All avatars use the same linear expression basis. Cache only three
    # generic offsets in metres, independent of user identity and pictures.
    prompts = [LANGUAGES[lang][1]]
    if speech.model == "40M" and lang in MULTILINGUAL:
        prompts.append(MULTILINGUAL[lang])
        revision = REVISIONS["multilingual"]
    else:
        revision = REVISIONS.get(lang, speech.model)
    # Invalidate measurements if the checkpoint, voice or test lines change.
    stamp = hashlib.sha256(json.dumps([revision, digest, prompts]).encode()).hexdigest()[:16]
    path = MODELS / "phonon-voices" / "calibration-v2" / speech.model / f"{lang}-{key}-{stamp}.json"
    try:
        result = np.asarray(json.loads(path.read_text("utf8")), dtype=float)
        if result.shape == (3,) and np.all(np.abs(result) < 0.05):
            return result
    except (ValueError, TypeError, OSError):
        pass
    measurements = []
    for seed, text in enumerate(prompts, 42):
        clip = speech.synthesize(text, name, seed=seed)
        motion = clip.frames.expression[:, 200:382] @ basis
        measurements.append(np.percentile(motion, [10, 50, 90]))
    result = np.mean(measurements, axis=0)
    if not np.all(np.abs(result) < 0.05):
        raise ValueError("Invalid voice motion")
    try:
        path.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(json.dumps(result.tolist()).encode("utf8"))
        Path(tmp.name).replace(path)
    except OSError:
        pass
    return result


def voice_path(lang, model, key, digest):
    # Reuben is byte-for-byte the default voice supplied with the 40M pack.
    if (
        model == "40M"
        and lang in MULTILINGUAL
        and digest == MULTILINGUAL_FILES["default-voice.safetensors"]
    ):
        default = MODELS / "phonon-40m-multilingual" / "default-voice.safetensors"
        if verified(default, digest):
            return default
    file = f"voices/{key}.safetensors"
    path = MODELS / "phonon-voices" / file
    fetch(path, f"https://huggingface.co/gradium/phonon-voices/resolve/{CATALOG}/{file}", digest)
    return path


@dataclass(frozen=True)
class VoiceMatch:
    name: str | None
    photos: int
    tested: int
    total: int
    gender: str | None
    age_group: str | None
    source: str


def casting_profile(avatar, head, status):
    preference = preference_for(avatar)
    try:
        ratios, crops = reference_faces(avatar, include_crops=preference is None)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, cv2.error):
        ratios, crops = [], []
    profile = Articulation.measure(avatar, head, ratios)
    if preference:
        return profile, preference, "Saved preference"
    if crops:
        status("Estimating voice category")
        try:
            result = estimate(crops)
            if result.gender or result.age_group:
                return profile, result, "Photo estimate"
        except (OSError, RuntimeError, ValueError):
            # Missing model or incompatible crops should not disable speech.
            pass
    return profile, Estimate(), "Articulation only"


def audition(avatar, head, speech, lang, status, stopped):
    profile, preference, source = casting_profile(avatar, head, status)
    catalog = json.loads((ROOT / "assets/phonon-voices.json").read_text("utf8"))
    candidates = catalog[lang]
    if preference.gender:
        candidates = [row for row in candidates if row[3] == preference.gender]
    best = None
    winner = selected_gender = selected_age = None
    tested = 0
    for i, (name, key, digest, gender, age_group) in enumerate(candidates, 1):
        if stopped.is_set():
            return None
        status(f"Matching voice  ·  {i} of {len(candidates)}")
        try:
            path = voice_path(lang, speech.model, key, digest)
            if stopped.is_set():
                return None
            speech.tts.add_voice(name, str(path))
            excursion = calibrate(speech, lang, name, key, profile.basis, digest)
        except (OSError, RuntimeError, ValueError):
            # A single unavailable voice must not prevent local conversations.
            continue
        tested += 1
        # Catalog age groups are broad. Prefer the nearest available group,
        # then let mouth motion decide among those voices.
        distance = 0
        if preference.age_group:
            distance = abs(AGE_GROUPS.index(age_group) - AGE_GROUPS.index(preference.age_group))
        rank = (distance, profile.score(excursion))
        if best is None or rank < best:
            best, winner = rank, name
            selected_gender, selected_age = gender, age_group
    if preference.gender and winner is None:
        raise RuntimeError(
            f"No {preference.gender} voice available for {LANGUAGES[lang][0]}. "
            "Check the voice downloads and retry."
        )
    return VoiceMatch(
        winner, profile.photos, tested, len(candidates), selected_gender, selected_age, source
    )

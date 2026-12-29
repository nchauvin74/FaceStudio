"""Install the scan-only pose estimator and generate local Phonon speech prompts."""

import argparse
import os
import tarfile
import wave

import numpy as np

from .assets import MODELS, ROOT, fetch, verified
from .voice import CUES, MODELS_BY_SIZE, cue_folder

POSE_SHA = "6dc06f19d1cc89a2a72e8663bc246eeb5aaa4888dce914695794d79af00ceb66"
ARCHIVE_SHA = "90cc25f0977b2066481477ae1493bc8dd6e23a99fdb56523914650276a38dca6"
RELEASE = "https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/"
PACKAGE = "vitt_distill_128_ypr_unified_v19_r180_lr2e4"
RESOURCES = {
    "phonon-6.8m-en": (
        "eaeeb489e98d5e6f22cff7cfd5c6d47ca3589b7f",
        "7cb8106a65d662086a93111cc144b01daee5d264626bb481aa788f699f370183",
        "97c7f8c253413574406ab80dd23f49c3ebb2517163b00a9bf86b9c4cf43e7e23",
    ),
    "phonon-31m-en": (
        "0a1604157a6c659480e779361a61f809451d0d49",
        "a7d9aad2cd6dc66473f24a08bc6d2939030ef4d751ef82349361fbef3272dbae",
        "dc537478eaadc1a5257fcda2e3501ab81e14c111a5d95a5838f350db2afd0f1a",
    ),
}


def pose_model():
    dest = MODELS / "hfhpe.onnx"
    if verified(dest, POSE_SHA):
        return
    archive = ROOT / ".work/hfhpe.tar.gz"
    fetch(archive, RELEASE + PACKAGE + ".tar.gz", ARCHIVE_SHA)
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".part")
    with tarfile.open(archive) as tar:
        tmp.write_bytes(tar.extractfile(f"{PACKAGE}/hfhpe_vitt_ypr_kappa_1x3x128x128.onnx").read())
    if not verified(tmp, POSE_SHA):
        raise RuntimeError("Head pose checksum mismatch")
    os.replace(tmp, dest)


def download(model):
    revision, weights, voice = RESOURCES[model]
    folder = MODELS / model
    for name, sha in (
        ("config.json", None),
        ("tokenizer.json", None),
        ("model.q8.gguf", weights),
        ("default-voice.safetensors", voice),
    ):
        path = folder / name
        if model == "phonon-31m-en":
            # Fetch only from the pinned public revision, with no local credentials.
            digest = (
                sha
                or {
                    "config.json": "b5d0f88353638370d94035b7d73d7d6577c0554d78f8d7ecfd40490aae39ae85",
                    "tokenizer.json": "691a00068fa7b989f2f3e5ae5daa2d1a5bb319f2d5360deafcfb19a8bb6e7936",
                }[name]
            )
            fetch(path, f"https://huggingface.co/gradium/{model}/resolve/{revision}/{name}", digest)
            continue
        if not (verified(path, sha) if sha else path.is_file()):
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                "gradium/" + model,
                name,
                revision=revision,
                local_dir=folder,
                token=True,
                force_download=path.exists(),
            )
        if sha and not verified(path, sha):
            raise RuntimeError(f"Checksum mismatch for {name}")


def synthesize(model):
    import ptts

    folder = cue_folder(model)
    folder.mkdir(exist_ok=True, parents=True)
    speaker = ptts.TTS(str(MODELS / model), lang="en", quant="q8")
    print(f"Generating {len(CUES)} prompts with Gradium {model} on {speaker.device}", flush=True)
    for key, phrase in CUES.items():
        audio = speaker.synth(phrase)
        if (
            not np.isfinite(audio).all()
            or np.max(np.abs(audio)) < 0.01
            or not 0.23 < len(audio) / speaker.sample_rate < 12
        ):
            raise RuntimeError(f"Invalid audio for {key}")
        tmp = folder / f"{key}.part"
        with wave.open(str(tmp), "wb") as wav:
            wav.setparams((1, 2, speaker.sample_rate, 0, "NONE", ""))
            wav.writeframes((np.clip(audio, -1, 1) * 32000).astype("<i2").tobytes())
        os.replace(tmp, folder / f"{key}.wav")


def prepare_scan(*, require_6m=False):
    pose_model()
    small, public = MODELS_BY_SIZE
    # Never initiate a gated download or a login during ordinary startup.
    folder = MODELS / small
    _, weights, voice = RESOURCES[small]
    installed = (
        (folder / "config.json").is_file()
        and (folder / "tokenizer.json").is_file()
        and verified(folder / "model.q8.gguf", weights)
        and verified(folder / "default-voice.safetensors", voice)
    )
    model = small if require_6m or installed else public
    if not installed:
        download(model)
    if not all((cue_folder(model) / f"{k}.wav").is_file() for k in CUES):
        synthesize(model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-6m", action="store_true")
    args = parser.parse_args()
    prepare_scan(require_6m=args.require_6m)

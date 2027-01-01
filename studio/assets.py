"""Download missing public resources and verify local copies before use."""

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DEMO = ROOT / "assets" / "sample.mp4"
_HF = "https://huggingface.co/google/"
_GLR = _HF + "glr-v4/resolve/e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a/v4_0/tflite/glr_head_small/"
_GMR = _HF + "gmr-v4/resolve/d035e2875e132e7b82924862c5e05974b041364c/v4_0/tflite/gmr_head/"
_GNM = "https://raw.githubusercontent.com/google/GNM/b59175f5fb5bac72da2c0a030c780913c1c433f1/gnm/"
_SAMPLES = _GNM + "prediction/fitter/sample_data/video/"
_FILES = {
    "selfie.tflite": (
        (
            "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
            "selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite"
        ),
        "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0",
    ),
    "glr/model.tflite": (
        _GLR + "model.tflite",
        "3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174",
    ),
    "glr/metadata.json": (
        _GLR + "metadata.json",
        "6e3426d4e9d84eeef0fc6fd29b00ed01ce7ea57d7da85e729a00c16bf41102b2",
    ),
    "gmr/model.tflite": (
        _GMR + "model.tflite",
        "6ad55f8ce0404940b7ac1da758ec7a663f7b433de20f6d3146c41506ddf7e877",
    ),
    "gmr/metadata.json": (
        _GMR + "metadata.json",
        "2f5a27643cbf29a6d534668f2228aa8b86e2d701e61c9c78d19225025dad15e8",
    ),
    "gnm_head.npz": (
        _HF + "gnm-v4/resolve/8d61589a34a9d2edbaf29a36bf280421f3aab632/v4_0/gnm_head.npz",
        "89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44",
    ),
    "yunet.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
}


def verified(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def face_detector():
    path = MODELS / "yunet.onnx"
    fetch(path, *_FILES["yunet.onnx"])
    return path


def fetch(path, url, digest, *, status=print):
    """Keep the last good copy intact until a complete download passes SHA-256."""
    if verified(path, digest):
        return
    status(f"Downloading {path.name} …")
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as out:
            count = 0
            while block := response.read(1024 * 1024):
                out.write(block)
                count += len(block)
                if count % (100 * 1024 * 1024) == 0:
                    status(f"Downloading {path.name} … {count // (1024 * 1024)} MiB")
        if not verified(partial, digest):
            raise RuntimeError(f"Checksum mismatch for {path.name}. Check the upstream revision.")
        os.replace(partial, path)
    except OSError as exc:
        raise RuntimeError(
            f"Could not download {path.name}. Check your connection and rerun Setup.cmd. {exc}"
        ) from exc
    finally:
        partial.unlink(missing_ok=True)


def prepare(status=print, *, head_only=False):
    """Use the cache offline. Public checkpoints never require a Hugging Face token."""
    from tools.expression_presets import SHA, generate

    for name, (url, digest) in _FILES.items():
        if head_only and name not in {"gnm_head.npz", "glr/metadata.json"}:
            continue
        fetch(MODELS / name, url, digest, status=status)
    decoder = MODELS / "expression_decoder_model.npz"
    fetch(
        decoder,
        _GNM + "shape/data/semantic_sampler/expression_decoder_model.npz",
        SHA,
        status=status,
    )
    presets = ROOT / "assets/expressions.npz"
    if not presets.is_file():
        presets.parent.mkdir(exist_ok=True, parents=True)
        generate(decoder, presets)
    if head_only:
        return
    fetch(
        DEMO,
        _SAMPLES + "set_01/clip_01.mp4",
        "d956a3e23cd7ead4bb032182ff119a0dbf415ed803c93e6246f96b3c85bcc9e3",
        status=status,
    )


def demo_source():
    """The second synthetic subject is used only by Avatar Demo.cmd."""
    fetch(
        ROOT / "assets/portrait.mp4",
        _SAMPLES + "set_02/clip_01.mp4",
        "69db0a093568a01890af4e23d10c3853a9cd1d22f852ec1437dd6a094f2a48b7",
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avatar-demo", action="store_true")
    args = parser.parse_args()
    prepare()
    if args.avatar_demo:
        demo_source()
    print("All model files verified.")

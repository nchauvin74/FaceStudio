"""Build the local GNM preset table from Google's Apache-2.0 decoder."""

import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np

# Order matches google/GNM gnm/shape/semantic_sampler.py, enum Expression.
LABELS = [
    "Surprise",
    "Disgust",
    "Suck",
    "CompressFace",
    "StretchFace",
    "Happy",
    "Squint",
    "Platysma",
    "Blow",
    "Funnel",
    "SmileWide",
    "CornersDown",
    "Pucker",
    "WinkLeft",
    "WinkRight",
    "MouthLeft",
    "MouthRight",
    "LipsRollIn",
    "Snarl",
    "TongueCenter",
]
SHA = "c49f8c409bb179ead7765aaea1606eaf3b7d2220064f8bdfe3db4a1b833eec4a"


def generate(decoder, output=None):
    if hashlib.sha256(decoder.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected the pinned GNM expression_decoder_model.npz")
    # Use the center of the latent distribution for reproducible poses.
    with np.load(decoder) as d:
        n = len(LABELS)
        x = np.column_stack((np.zeros((n, int(d["latent_dim"]))), np.eye(n))).astype("f")
        for i, activation in enumerate(d["activations"]):
            x = x @ d[f"kernel_{i}"] + d[f"bias_{i}"]
            if activation == "relu":
                x = np.maximum(x, 0)
    out = dict(zip(LABELS, x, strict=True))
    for name, region in [("Left", slice(0, 100)), ("Right", slice(100, 200))]:
        coeff = np.zeros(383, "f")
        coeff[region] = out["Wink" + name][region]
        out["Blink" + name] = coeff
    # Retain just the mouth region from StretchFace.
    out["MouthOpen"] = out["StretchFace"].copy()
    out["MouthOpen"][:200] = 0
    output = output or Path(__file__).resolve().parents[1] / "assets" / "expressions.npz"
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".part", delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with partial.open("wb") as stream:
            np.savez_compressed(stream, **out)
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decoder", type=Path)
    generate(parser.parse_args().decoder)

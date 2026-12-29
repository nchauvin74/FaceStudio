"""Exercise the installer with a temporary cache and no network access."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import assets, scan_setup


class AssetTests(unittest.TestCase):
    def test_missing_then_offline_then_repaired(self):
        data = b"test checkpoint"
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as directory, patch("urllib.request.urlopen") as get:
            path = Path(directory) / "models/glr/model.tflite"
            get.side_effect = [io.BytesIO(data), io.BytesIO(data)]
            assets.fetch(path, "https://example.invalid", digest, status=lambda _: None)
            assets.fetch(path, "https://example.invalid", digest, status=lambda _: None)
            get.assert_called_once()
            path.write_bytes(b"incomplete")
            assets.fetch(path, "https://example.invalid", digest, status=lambda _: None)
            self.assertEqual(get.call_count, 2)
            self.assertEqual(path.read_bytes(), data)

    def test_failed_download_preserves_previous_file_and_clears_partial(self):
        with tempfile.TemporaryDirectory() as directory, patch("urllib.request.urlopen") as get:
            path = Path(directory) / "model.onnx"
            path.write_bytes(b"previous")
            get.return_value = io.BytesIO(b"truncated")
            with self.assertRaisesRegex(RuntimeError, "Checksum mismatch"):
                assets.fetch(path, "https://example.invalid", "0" * 64, status=lambda _: None)
            self.assertEqual(path.read_bytes(), b"previous")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_incomplete_gated_voice_does_not_request_a_token(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(scan_setup, "MODELS", Path(directory)),
            patch.object(scan_setup, "pose_model"),
            patch.object(scan_setup, "synthesize"),
            patch.object(scan_setup, "download") as download,
        ):
            folder = Path(directory) / "phonon-6.8m-en"
            folder.mkdir()
            for name in (
                "config.json",
                "tokenizer.json",
                "model.q8.gguf",
                "default-voice.safetensors",
            ):
                (folder / name).write_bytes(b"unfinished")
            scan_setup.prepare_scan()
            download.assert_called_once_with("phonon-31m-en")
            scan_setup.prepare_scan(require_6m=True)
            download.assert_called_with("phonon-6.8m-en")

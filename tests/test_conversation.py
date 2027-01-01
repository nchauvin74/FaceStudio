"""No camera, audio device, model downloads or inference server required."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from pytinyasr import Commit, EndOfTurn, Partial, Replace, Word

from studio import voice_estimator, voice_match, voice_preferences
from studio.assets import ROOT
from studio.conversation import Player, Session, reply, sentences
from studio.recognition import Utterance, recognizer
from studio.speech import Clip, resample
from studio.voice_estimator import Estimate
from studio.voice_preferences import AGE_GROUPS, GENDERS, VoicePreference


class MatchingTests(unittest.TestCase):
    def test_gated_language_guides_setup_without_falling_back_to_english(self):
        with (
            patch("studio.voice_match.verified", return_value=False),
            patch("huggingface_hub.hf_hub_download", side_effect=OSError) as download,
            patch.dict("sys.modules", {"ptts": MagicMock()}),
        ):
            with self.assertRaisesRegex(RuntimeError, "phonon-40m-multilingual"):
                voice_match.phonon("fr")
            self.assertTrue(download.call_args.kwargs["token"])

    def test_gated_model_preferred_for_all_five_languages(self):
        with (
            patch.object(voice_match, "verified", return_value=True),
            patch("huggingface_hub.hf_hub_download") as download,
        ):
            for lang in ("en", "fr", "de", "es", "pt"):
                self.assertEqual(voice_match.prepare_voice(lang), "phonon-40m-multilingual")
            download.assert_not_called()

    def test_english_falls_back_when_gated_model_unavailable(self):
        with (
            patch.object(voice_match, "verified", return_value=False),
            patch("huggingface_hub.hf_hub_download", side_effect=OSError),
            patch.object(voice_match, "download") as download,
        ):
            self.assertEqual(voice_match.prepare_voice("en"), "phonon-31m-en")
            download.assert_called_once_with("phonon-31m-en")

    def test_catalog_is_pinned_and_covers_picker(self):
        data = json.loads((ROOT / "assets/phonon-voices.json").read_text("utf8"))
        self.assertEqual(set(data), set(voice_match.LANGUAGES))
        self.assertEqual(
            {lang: len(data[lang]) for lang in voice_match.MULTILINGUAL},
            {"en": 30, "fr": 15, "de": 13, "es": 25, "pt": 12},
        )
        for lang, voices in data.items():
            self.assertGreaterEqual(len(voices), 4)
            self.assertEqual(len({row[0] for row in voices}), len(voices))
            self.assertEqual(len({row[2] for row in voices}), len(voices))
            self.assertEqual({row[3] for row in voices}, set(GENDERS))
            for name, key, sha, gender, group in voices:
                self.assertIn(group, AGE_GROUPS)
                self.assertTrue(name)
                self.assertRegex(key, r"^[\w-]+$")
                self.assertRegex(sha, r"^[a-f0-9]{64}$")
            if lang not in ("en", "fr", "de", "es", "pt"):
                self.assertIn(lang, voice_match.REVISIONS)

    def test_photo_normalization(self):
        face = np.array([0, 0, 0, 0, 10, 0, 110, 0, 60, 50, 20, 90, 100, 90], dtype="f")
        self.assertAlmostEqual(voice_match.mouth_ratio(face), 0.8)
        points = face[4:].reshape(-1, 2)
        points[:] = points[:, ::-1] * [2, -2] + 20
        self.assertAlmostEqual(voice_match.mouth_ratio(face), 0.8)
        self.assertIsNone(voice_match.mouth_ratio(face * 0.1))

    def test_matching_rewards_measured_shape(self):
        p = voice_match.Articulation(np.array([0.75, 0.80, 0.85]), 0.8, None, 0.060, 3)
        small = np.array([-0.003, 0, 0.003])
        wide = small + 0.005
        self.assertLess(p.score(small), p.score(wide))
        p.target[:] += 0.08
        self.assertLess(p.score(wide), p.score(small))

    def test_calibration_stores_only_generic_offsets(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(voice_match, "MODELS", Path(temp)):
            speech = MagicMock()
            speech.model = "40M"
            motion = np.zeros((8, 383), "f")
            motion[:, 200] = np.linspace(-0.002, 0.002, 8)
            speech.synthesize.return_value.frames.expression = motion
            args = (speech, "en", "Test", "key", np.ones(182), "digest")
            expected = voice_match.calibrate(*args)
            np.testing.assert_allclose(voice_match.calibrate(*args), expected)
            self.assertEqual(speech.synthesize.call_count, 2)
            self.assertEqual(
                [call.args[0] for call in speech.synthesize.call_args_list],
                [voice_match.LANGUAGES["en"][1], voice_match.MULTILINGUAL["en"]],
            )
            files = list(Path(temp).rglob("*.json"))
            self.assertEqual(len(files), 1)
            self.assertEqual(len(json.loads(files[0].read_text())), 3)
            speech.model = "31M"
            voice_match.calibrate(*args)
            self.assertEqual(speech.synthesize.call_count, 3)
            speech.model = "40M"
            voice_match.calibrate(*args[:-1], "other-digest")
            self.assertEqual(speech.synthesize.call_count, 5)

    def test_bundled_reuben_does_not_need_a_download(self):
        with (
            patch.object(voice_match, "verified", return_value=True),
            patch.object(voice_match, "fetch") as fetch,
        ):
            voice = next(
                row
                for row in json.loads((ROOT / "assets/phonon-voices.json").read_text("utf8"))["en"]
                if row[0] == "Reuben"
            )
            path = voice_match.voice_path("en", "40M", voice[1], voice[2])
            self.assertEqual(
                path, ROOT / "models/phonon-40m-multilingual/default-voice.safetensors"
            )
            fetch.assert_not_called()

    def test_matching_uses_full_language_pool_and_skips_bad_samples(self):
        speech = MagicMock()
        speech.model = "40M"
        profile = MagicMock(photos=3)
        profile.score.side_effect = lambda sample: sample
        catalog = json.loads((ROOT / "assets/phonon-voices.json").read_text("utf8"))
        voices = catalog["fr"]
        with (
            patch.object(
                voice_match,
                "casting_profile",
                return_value=(profile, Estimate(None, None), "Articulation only"),
            ),
            patch.object(voice_match, "voice_path", return_value=Path("mock")),
            patch.object(
                voice_match,
                "calibrate",
                side_effect=[ValueError("bad voice"), *range(len(voices) - 2, -1, -1)],
            ),
        ):
            result = voice_match.audition(
                None, None, speech, "fr", lambda _: None, threading.Event()
            )
        self.assertEqual(
            (result.name, result.photos, result.tested, result.total),
            (voices[-1][0], 3, len(voices) - 1, len(voices)),
        )
        self.assertEqual(
            [call.args[0] for call in speech.tts.add_voice.call_args_list], [v[0] for v in voices]
        )

    def test_cancellation_stops_next_audition(self):
        event = threading.Event()
        with (
            patch.object(
                voice_match,
                "casting_profile",
                return_value=(MagicMock(), Estimate(None, None), "Articulation only"),
            ),
            patch.object(voice_match, "voice_path", side_effect=lambda *_: event.set()),
            patch.object(voice_match, "calibrate") as calibrate,
        ):
            self.assertIsNone(
                voice_match.audition(None, None, MagicMock(), "en", lambda _: None, event)
            )
            calibrate.assert_not_called()

    def test_missing_archive_does_not_start_detection(self):
        with (
            patch.object(voice_match, "matching_scan", return_value=None),
            patch.object(voice_match, "face_detector") as detect,
        ):
            self.assertEqual(voice_match.reference_faces(None), ([], []))
            detect.assert_not_called()


class VoiceEstimateTests(unittest.TestCase):
    def test_local_preference_is_specific_to_rig_and_inherited_by_refinements(self):
        avatar = SimpleNamespace(identity=np.arange(253, dtype="f"))
        refined = SimpleNamespace(identity=avatar.identity.copy())
        other = SimpleNamespace(identity=avatar.identity + 1)
        pref = VoicePreference("male", "Middle-age")
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(voice_preferences, "ROOT", Path(temp)),
        ):
            pref.save(avatar)
            self.assertEqual(voice_preferences.preference_for(refined), pref)
            self.assertIsNone(voice_preferences.preference_for(other))

    def test_local_preference_skips_estimation(self):
        pref = VoicePreference("male", "Middle-age")
        with (
            patch.object(voice_match, "preference_for", return_value=pref),
            patch.object(voice_match, "reference_faces", return_value=([0.76], [])) as faces,
            patch.object(voice_match.Articulation, "measure"),
            patch.object(voice_match, "estimate") as estimate,
        ):
            _, result, source = voice_match.casting_profile(None, None, lambda _: None)
            faces.assert_called_once_with(None, include_crops=False)
            estimate.assert_not_called()
            self.assertEqual((result, source), (pref, "Saved preference"))

    def test_crop_uses_original_pixels_and_rejects_clipping(self):
        image = np.full((650, 880, 3), [12, 122, 200], dtype=np.uint8)
        face = np.array([230, 125, 340, 400, 305, 250, 482, 259], dtype="f")
        crop = voice_estimator.face_crop(image, face)
        self.assertEqual(crop.shape, (224, 224, 3))
        np.testing.assert_array_equal(crop[112, 112], image[325, 400])
        face[0] = -90
        self.assertIsNone(voice_estimator.face_crop(image, face))

    def test_scan_skips_multiple_faces_and_crops_the_original_resolution(self):
        # YuNet sees the half-size preview. Only the front view is unambiguous.
        original = np.zeros((1440, 2560, 3), dtype=np.uint8)
        face = np.array(
            [[420, 180, 280, 360, 500, 250, 600, 250, 550, 310, 510, 380, 590, 380, 0.99]]
        )
        photos = [(target, original) for target in (0, 25, 60, -25, -60, "top", "chin_up", "rear")]
        detector = MagicMock()
        detector.detect.side_effect = [
            (None, face),
            (None, np.repeat(face, 2, axis=0)),
            (None, None),
        ]
        with (
            patch.object(voice_match, "matching_scan", return_value=Path("scan")),
            patch.object(voice_match, "read_photos", return_value=photos),
            patch.object(voice_match, "face_detector", return_value=Path("detector")),
            patch.object(voice_match.cv2, "FaceDetectorYN_create", return_value=detector),
            patch.object(voice_match, "face_crop") as crop,
        ):
            widths, crops = voice_match.reference_faces(None)
            self.assertEqual(widths, [0.8])
            self.assertEqual(crops, [crop.return_value])
            self.assertEqual(detector.detect.call_count, 3)
            crop.assert_called_once()
            self.assertIs(crop.call_args.args[0], original)
            np.testing.assert_allclose(crop.call_args.args[1], face[0, :14] * 2)

    def test_photo_preprocessing_mirrors_each_view_and_converts_bgr(self):
        crop = np.zeros((224, 224, 3), np.uint8)
        crop[:, 0, 2] = 255

        def predict(kind, batch):
            self.assertEqual(batch.shape, (6, 3, 224, 224))
            self.assertEqual(batch.dtype, np.float32)
            self.assertAlmostEqual(batch[0, 0, 0, 0], (1 - 0.485) / 0.229, places=5)
            np.testing.assert_array_equal(batch[1], batch[0, :, :, ::-1])
            if kind == "age":
                return np.eye(9)[[5, 6, 5]]
            return np.array([[0.16, 0.84], [0.04, 0.96], [0.13, 0.87]])

        with patch.object(voice_estimator, "_probabilities", side_effect=predict):
            self.assertEqual(voice_estimator.estimate([crop] * 3), Estimate("male", "Middle-age"))

    def test_conflicting_or_weak_hints_are_independently_ignored(self):
        self.assertIsNone(voice_estimator._gender(np.array([[0.1, 0.9], [0.8, 0.2], [0.01, 0.99]])))
        self.assertIsNone(voice_estimator._gender(np.array([[0.19, 0.81]])))
        self.assertEqual(voice_estimator._gender(np.array([[0.95, 0.05]])), "female")
        self.assertEqual(voice_estimator._age_group(np.eye(9)[[7, 8]]), "Older Adult")
        self.assertIsNone(voice_estimator._age_group(np.eye(9)[[3, 7, 7]]))
        self.assertIsNone(voice_estimator._age_group(np.eye(9)[[3, 4]]))
        self.assertEqual(voice_estimator.estimate([]), Estimate())

    def test_one_missing_model_preserves_the_other_hint(self):
        with (
            patch.object(
                voice_estimator, "_probabilities", side_effect=[OSError(), np.eye(9)[[4]]]
            ),
            self.assertLogs("studio.voice_estimator"),
        ):
            self.assertEqual(
                voice_estimator.estimate([np.zeros((224, 224, 3), "u1")]), Estimate(None, "Adult")
            )

    def test_automatic_estimate_reaches_matching_and_unavailable_photos_fall_back(self):
        with (
            patch.object(voice_match, "preference_for", return_value=None),
            patch.object(
                voice_match, "reference_faces", side_effect=[([0.76], [object()]), ValueError()]
            ),
            patch.object(voice_match.Articulation, "measure"),
            patch.object(
                voice_match, "estimate", return_value=Estimate("female", "Adult")
            ) as estimate,
        ):
            _, result, source = voice_match.casting_profile(None, None, lambda _: None)
            self.assertEqual((result, source), (Estimate("female", "Adult"), "Photo estimate"))
            _, result, source = voice_match.casting_profile(None, None, lambda _: None)
            self.assertEqual((result, source), (Estimate(), "Articulation only"))
            estimate.assert_called_once()

    def test_gender_filters_before_age_then_articulation(self):
        profile = MagicMock(photos=3)
        profile.score.side_effect = lambda sample: sample
        data = json.loads((ROOT / "assets/phonon-voices.json").read_text("utf8"))
        for lang, group in (
            ("en", "Middle-age"),
            ("fr", "Middle-age"),
            ("de", "Adult"),
            ("es", "Middle-age"),
            ("pt", "Middle-age"),
        ):
            pool = [row for row in data[lang] if row[3] == "male"]
            # Make far-away ages score better on articulation, and prefer the last tie.
            scores = [-i if row[4] == group else -100 for i, row in enumerate(pool)]
            with (
                self.subTest(lang=lang),
                patch.object(
                    voice_match,
                    "casting_profile",
                    return_value=(profile, Estimate("male", "Middle-age"), "Photo estimate"),
                ),
                patch.object(voice_match, "voice_path", return_value=Path("mock")),
                patch.object(voice_match, "calibrate", side_effect=scores),
            ):
                result = voice_match.audition(
                    None, None, MagicMock(), lang, lambda _: None, threading.Event()
                )
                self.assertEqual(result.tested, len(pool))
                self.assertEqual((result.gender, result.age_group), ("male", group))
                self.assertEqual(result.name, next(r[0] for r in reversed(pool) if r[4] == group))

    def test_unavailable_requested_gender_never_uses_an_unverified_default(self):
        with (
            patch.object(
                voice_match,
                "casting_profile",
                return_value=(MagicMock(), VoicePreference("male"), "Saved preference"),
            ),
            patch.object(voice_match, "voice_path", side_effect=OSError()),
            self.assertRaisesRegex(RuntimeError, "No male voice"),
        ):
            voice_match.audition(None, None, MagicMock(), "en", lambda _: None, threading.Event())


class RecognitionTests(unittest.TestCase):
    @patch("studio.recognition.Model.from_pretrained")
    def test_model_uses_spoken_language_and_workspace_cache(self, load):
        recognizer("fr")
        load.assert_called_once_with("fr", cache_dir=ROOT / "models" / "tinyasr", threads=4)

    def test_partials_are_revised_in_place_and_committed_once(self):
        turn = Utterance()
        word = Word("Hello", 0, 0.3)
        world = Word("world.", 0.4, 0.7)
        self.assertFalse(turn.update([Partial((), (word,))], 8000))
        self.assertFalse(turn.update([Partial((word,), (world,))], 8000))
        self.assertEqual(turn.preview, "Hello world.")
        self.assertFalse(
            turn.update([EndOfTurn(1, 0.92), Commit((word, world)), Partial((), ())], 2048)
        )
        self.assertTrue(turn.update([], 6400))
        self.assertEqual(turn.preview, "Hello world.")
        turn.update([Replace((Word("Hi!", 0, 0.7),))], 0)
        self.assertEqual(turn.preview, "Hi!")

    def test_hesitation_resumes_without_premature_submission(self):
        turn = Utterance()
        self.assertFalse(turn.update([EndOfTurn(0, 0.9)], 16000))
        self.assertFalse(
            turn.update([Partial((), (Word("And", 1, 1.5),)), EndOfTurn(2, 0.2)], 16000)
        )
        self.assertFalse(turn.update([], 12000))
        self.assertFalse(turn.update([Partial((), (Word("And then", 1, 3),))], 5000))
        self.assertFalse(turn.update([], 12000))
        self.assertTrue(turn.update([], 23 * 16000))

    def test_late_commit_does_not_wait_for_another_pause(self):
        turn = Utterance()
        self.assertTrue(turn.update([Commit((Word("Bonjour", 0, 1),))], 2 * 16000))

    def test_muting_during_recognition_discards_text(self):
        session = Session(None, "en")
        session.mic.set()
        session.recognition = MagicMock()

        def mute(*args):
            session.mic.clear()
            return "Discard"

        with patch("studio.conversation.listen", side_effect=mute):
            self.assertIsNone(session.question(threading.Event()))
            self.assertEqual(session.events.get_nowait(), ("partial", ""))


class SpeechTests(unittest.TestCase):
    def test_sentence_boundaries(self):
        self.assertEqual(
            list(sentences(["How ", "are you?", " Well", " done. Last"])),
            ["How are you?", "Well done.", "Last"],
        )
        self.assertEqual(list(sentences(["こんにちは。元気？"])), ["こんにちは。", "元気？"])
        self.assertEqual(len(list(sentences(["x" * 400]))), 3)

    def test_device_rate_and_interpolation(self):
        self.assertEqual(resample(np.ones(5645, "f"), 44100, 16000).shape, (2048,))
        frames = (np.arange(3, dtype="f").reshape(3, 1),)
        clip = Clip(np.ones(2880), 24000, frames)
        self.assertAlmostEqual(clip.pose(0.02)[0][0], 0.5)
        self.assertEqual(clip.pose(-1)[0][0], 0)
        self.assertEqual(clip.pose(100)[0][0], 2)

    @patch("sounddevice.OutputStream")
    @patch("sounddevice.query_devices", return_value={"default_samplerate": 48000})
    def test_output_follows_dac_and_cancel(self, *_):
        cancel = threading.Event()
        player = Player(cancel)
        clip = Clip(np.ones(480, "f"), 24000, None)
        player.enqueue(clip)
        block = np.zeros((960, 1), "f")
        with patch("studio.conversation.time.perf_counter", return_value=2.0):
            player.fill(
                block, len(block), SimpleNamespace(outputBufferDacTime=10.1, currentTime=10), None
            )
        self.assertTrue(np.allclose(block, 1))
        self.assertIsNone(player.pose(2.04))
        self.assertAlmostEqual(player.pose(2.11)[1], 0.01)
        self.assertIsNone(player.pose(2.13))
        player.enqueue(clip)
        cancel.set()
        player.fill(block, len(block), None, None)
        self.assertFalse(block.any())
        self.assertIsNone(player.pose(2.11))

    def test_reply_prompt_and_cloud_guard(self):
        connection = MagicMock()
        connection.getresponse.return_value.__enter__.return_value.status = 200
        response = connection.getresponse.return_value.__enter__.return_value
        response.__iter__.return_value = [b'{"message":{"content":"Bonjour."},"done":true}']
        history = [{"role": "user", "content": "Salut"}]
        tokens = list(reply(connection, "local", "fr", history, "Encore"))
        self.assertEqual(tokens, ["Bonjour."])
        payload = json.loads(connection.request.call_args.args[2])
        self.assertIn("French", payload["messages"][0]["content"])
        self.assertEqual(payload["messages"][1:], history + [{"role": "user", "content": "Encore"}])
        with self.assertRaises(ValueError):
            list(reply(connection, "other:cloud", "fr", [], "Private"))
        connection.request.assert_called_once()

    def test_cancel_during_connect_never_sends_text(self):
        connection = MagicMock()
        cancel = threading.Event()
        connection.connect.side_effect = cancel.set
        self.assertEqual(list(reply(connection, "local", "en", [], "Private", cancel)), [])
        connection.request.assert_not_called()

    @patch("studio.conversation.Player")
    def test_stalled_server_cannot_block_next_turn(self, player):
        session = Session(None, "en")
        started, release = threading.Event(), threading.Event()

        def stalled(*args):
            started.set()
            release.wait(4)
            yield "This answer arrived late."

        with patch("studio.conversation.reply", side_effect=stalled):
            worker = threading.Thread(target=session.answer, args=("Hello", session.cancel))
            worker.start()
            try:
                self.assertTrue(started.wait(1))
                session.interrupt()
                worker.join(timeout=1)
                self.assertFalse(worker.is_alive())
                player.assert_not_called()
                self.assertEqual(session.history, [])
            finally:
                release.set()
                worker.join(timeout=2)

    def test_mic_is_opt_in_and_stops(self):
        session = Session(None, "en")
        self.assertFalse(session.mic.is_set())
        with patch("studio.conversation.listen") as mic:
            session.send("Typed")
            self.assertEqual(session.question(threading.Event()), "Typed")
            mic.assert_not_called()
        session.mic.set()
        session.stop()
        self.assertFalse(session.mic.is_set())
        self.assertTrue(session.cancel.is_set())

    @patch("studio.conversation.Player")
    @patch("studio.conversation.reply", return_value=iter(["Hello."]))
    def test_interrupted_turn_does_not_play_or_enter_memory(self, _, player):
        session = Session(None, "en")
        session.speech = MagicMock()
        session.speech.synthesize.side_effect = lambda *_: session.interrupt()
        session.voice = "Test"
        session.answer("Hello", session.cancel)
        self.assertEqual(session.history, [])
        player.return_value.enqueue.assert_not_called()
        player.return_value.close.assert_called_once()

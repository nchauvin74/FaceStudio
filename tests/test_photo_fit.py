import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from studio.avatar import Avatar, View
from studio.comparison import Comparison
from studio.creator import Creator
from studio.lids import lid_mask
from studio.photo_fit import (
    comparison_sheet,
    correct_face,
    refine,
    solve,
    transfer_hair,
)
from studio.scan_archive import matching_scan


class PhotoFitTests(unittest.TestCase):
    def test_build_and_refine_passes_the_same_eight_photos_to_both_steps(self):
        creator = Mock()
        creator.views = list(self.views)
        creator.complete_scan.return_value = True
        creator.end.side_effect = lambda **kwargs: creator.views.clear()
        with (
            patch("studio.creator.FitDialog") as dialog,
            patch("studio.creator.build", return_value=self.avatar) as build,
            patch("studio.creator.refine") as compare,
            patch("studio.creator.from_scan") as replay,
        ):
            dialog.return_value.template = None
            dialog.return_value.exec.return_value = True
            Creator.refine_profile(creator, captured=True)
            task = creator.start_job.call_args.args[1]
            task(print)
            build.assert_called_once_with(self.views, print)
            compare.assert_called_once_with(self.avatar, self.views, print, template=None)
            replay.assert_not_called()

    def test_scan_match_must_be_unambiguous(self):
        avatar = SimpleNamespace(views=8, yaw_span=115.0)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shots = [
                {"target": x, "yaw": y}
                for x, y in zip(
                    [0, 25, 60, -25, -60, "top", "chin_up", "rear"],
                    [0, 23, 56, -25, -59, 1, 0, 172],
                    strict=True,
                )
            ]
            for i in (1, 2):
                folder = root / str(i)
                folder.mkdir()
                path = folder / "scan.json"
                path.write_text(json.dumps({"photos": shots, "complete": True}), encoding="utf8")
                self.assertEqual(matching_scan(avatar, root), folder if i == 1 else None)
            path.write_text("{", encoding="utf8")
            self.assertEqual(matching_scan(avatar, root), root / "1")

    def test_clipped_measurements_do_not_dominate_the_fit(self):
        x = np.ones((100, 1), "f")
        residual = np.full((100, 3), 0.035, "f")
        residual[:7] = 0.88
        np.testing.assert_allclose(solve(x, residual, [0.0001]), 0.035, atol=0.005)

    def test_preview_preserves_reference_and_mode_order(self):
        def image(value):
            return np.full((9, 9, 3), value, "u1")

        def result(n):
            return Comparison({"Mesh": [image(n)], "3DGS": [image(n + 2)]}, {})

        sheet = comparison_sheet([SimpleNamespace(rgb=image(0))], result(1), result(2), size=64)
        self.assertEqual(sheet.shape, (112, 320, 3))
        np.testing.assert_array_equal(sheet[-1, 32::64, 0], np.arange(5))

    def setUp(self):
        self.avatar = Avatar(
            np.zeros(253, "f"),
            np.zeros((1024, 1024, 3), "u1"),
            8,
            120,
            1,
            lighting=np.zeros((29, 3), "f"),
            refined=True,
            age=45,
        )
        self.views = [View(None, None, None, None, yaw, 1) for yaw in (0, 25, 60, -25, -60, 0)]
        self.views.extend([SimpleNamespace(kind="top"), SimpleNamespace(kind="rear")])

    def test_rejects_unrelated_photos_before_creating_gpu_context(self):
        with (
            patch("studio.photo_fit.Basis"),
            patch("studio.photo_fit.select_views"),
            patch("studio.photo_fit.fit", return_value=(np.ones(253, "f"), [], 1.0)),
            patch("studio.photo_fit.gl.create_standalone_context") as gpu,
        ):
            with self.assertRaisesRegex(ValueError, "do not match"):
                refine(self.avatar, self.views)
            gpu.assert_not_called()

    def test_photo_corrections_cannot_bleed_onto_clean_lids(self):
        profile = replace(self.avatar, texture=np.full_like(self.avatar.texture, 170))
        protected = lid_mask(len(profile.texture)) == 1
        y, x = np.argwhere(protected)[0]
        # Concentrate a dark residual adjacent to the protected region.
        n = 3000
        zeros = np.zeros(n, "i")
        ref = SimpleNamespace(
            face=True,
            skin_samples=(
                zeros,
                zeros,
                zeros + y - 1,
                zeros + x,
                np.ones(n, "f"),
                np.ones((n, 12), "f"),
            ),
            eye_samples=(zeros[:0], zeros[:0], np.empty((0, 15), "f")),
        )
        errors = [np.full((1, 1, 3), -25, "f")]
        fitted = correct_face(SimpleNamespace(refs=[ref]), profile, errors, 1)
        self.assertTrue(np.any(fitted.texture < profile.texture))
        np.testing.assert_array_equal(fitted.texture[protected], profile.texture[protected])

    def test_rolls_back_a_regression_in_either_renderer_and_restores_age(self):
        def scores(mesh, gs):
            return Comparison(
                {"Mesh": [], "3DGS": []}, {"Mesh": {"skin": mesh}, "3DGS": {"skin": gs}}
            )

        studio = Mock()
        studio.refs = []
        # Photos include lashes. The required cleanup may raise the initial error.
        profile = replace(self.avatar, response=np.full((3, 512, 512, 4), 90, "u1"))
        studio.measure.side_effect = [
            scores(7, 7),
            scores(10, 10),
            scores(8, 8),
            scores(5, 9),
            scores(9, 5),
        ]
        with (
            patch("studio.photo_fit.Basis"),
            patch("studio.photo_fit.select_views"),
            patch("studio.photo_fit.fit", return_value=(self.avatar.identity, [], 1.0)),
            patch("studio.photo_fit.gl.create_standalone_context") as gpu,
            patch("studio.photo_fit.Studio", return_value=studio),
            patch("studio.photo_fit.prepare", side_effect=lambda _, a: a),
            patch("studio.photo_fit.correct_face", side_effect=lambda _, a, *args: a),
            patch("studio.photo_fit.comparison_sheet"),
        ):
            result = refine(profile, self.views, rounds=3)
            self.assertEqual(result.history[1]["stage"], "Eyelid cleanup")
            self.assertTrue((result.avatar.response[:, lid_mask(512) > 0.5] == 128).all())
            self.assertEqual(result.before, {"Mesh": 7, "3DGS": 7})
            self.assertEqual(result.after, {"Mesh": 8, "3DGS": 8})
            self.assertEqual(
                [p["accepted"] for p in result.history], [True, True, True, False, False]
            )
            self.assertEqual(result.avatar.age, 45)
            self.assertTrue(all(call.args[0].age == 0 for call in studio.measure.call_args_list))
            gpu.return_value.release.assert_called_once()

    def test_hairstyle_never_copies_the_donors_face(self):
        rig = Mock()
        rig.base = np.float32([[0, 0.35, 0], [1, 0.36, 1], [1, 0.37, 2]])
        rig.neutral.return_value = (rig.base, None)
        donor = SimpleNamespace(identity=np.ones(253, "f"), hair=np.ones((7, 11), "f") * 0.3)
        with patch("studio.photo_fit.anchors", return_value=np.arange(3)):
            result = transfer_hair(rig, self.avatar, donor)
        self.assertIs(result.identity, self.avatar.identity)
        self.assertIs(result.texture, self.avatar.texture)
        self.assertIsNot(result.hair, donor.hair)
        np.testing.assert_allclose(result.hair, donor.hair, atol=1e-5)

"""Photographic materials, reversible age controls and shared guide colors."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from studio.avatar import Avatar, Basis
from studio.hair_mesh import ribbons
from studio.portrait import AgeShape, hair_tone, shapes, strand_phase
from studio.reflectance import basis, solve
from studio.splats import hair_gaussians
from studio.strand_field import GUIDE, STEPS
from studio.texture import normals
from tests.fixtures import sample_avatar


class PortraitTests(unittest.TestCase):
    def test_profile_preserves_adjustment_and_original(self):
        original = sample_avatar()
        self.assertEqual(original.age, 0)
        self.assertIsNone(original.response)
        response = np.full((3, 512, 512, 4), 128, "u1")
        response[0, 24, 28, 1] = 100
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "age.npz"
            replace(original, age=-72, response=response).save(path)
            restored = Avatar.load(path)
        self.assertEqual(restored.age, -72)
        np.testing.assert_array_equal(restored.response, response)
        np.testing.assert_array_equal(original.texture, restored.texture)
        np.testing.assert_array_equal(original.identity, restored.identity)
        for value in (101, -101, 0.5, True):
            with self.assertRaises(ValueError):
                replace(original, age=value)
        with self.assertRaises(ValueError):
            replace(original, response=response[:1])

    def test_soft_tissue_shape_tracks_rigid_rotation_and_spares_eyes(self):
        rig = Basis()
        base = rig.base
        shape = AgeShape(base)
        normal = normals(base, rig.faces)
        rotation = np.float32([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        v = base @ rotation.T
        n = normal @ rotation.T
        for age, delta in zip((-100, 100), shapes(), strict=True):
            out, shade = shape.pose(v, n, rotation, age)
            self.assertGreater(np.max(np.linalg.norm(out - v, axis=1)), 0.002)
            np.testing.assert_allclose(out, (base + delta) @ rotation.T, atol=1.0e-6)
            np.testing.assert_allclose(
                shade, normals(base + delta, rig.faces) @ rotation.T, atol=1.0e-5
            )
            protected = (rig.groups["eyes"] + rig.groups["teeth"] + rig.groups["tongue"]) > 0.5
            np.testing.assert_array_equal(out[protected], v[protected])

    def test_shared_fiber_threshold_is_constant_from_root_to_tip(self):
        hair = np.tile(
            np.float32([0.01, 0.4, 0.03, 0.17, 0.12, 0.08, 0.001, 0.85, GUIDE, 0, 0]),
            (2 * STEPS, 1),
        )
        hair[:, 0] += np.arange(len(hair)) * 0.002
        phase = strand_phase(hair)
        np.testing.assert_array_equal(phase, strand_phase(hair))
        self.assertNotEqual(phase[0], phase[-1])
        colors = ribbons(hair, phase)[2]
        np.testing.assert_array_equal(colors[:, 3], np.repeat(phase, 2))
        gs = hair_gaussians(hair, phase)
        np.testing.assert_array_equal(
            np.sort(gs[:, -1]), np.sort(phase.reshape(-1, STEPS)[:, :-1].ravel())
        )
        self.assertTrue((hair_tone(hair[:, 3:6], hair[:, :3], 100, phase) > hair[:, 3:6]).all())

    def test_only_observed_texels_gain_view_dependence(self):
        rows = [basis((x, 0, np.sqrt(1 - x * x))) for x in [-0.8, 0, 0.8]]
        residual = [np.full((2, 3), value, "f") for value in [-16, 0, 16]]
        weights = [np.float32([1, 0])] * 3
        coeff = solve(rows, residual, weights)
        self.assertGreater((rows[-1] @ coeff[0]).mean(), 10)
        self.assertLess((rows[0] @ coeff[0]).mean(), -10)
        np.testing.assert_array_equal(coeff[1], 0)
        np.testing.assert_array_equal(basis((0, 0, -1)), 0)

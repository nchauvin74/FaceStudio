"""Deterministic test data with no camera images or saved profiles."""

import numpy as np

from studio.avatar import Avatar, Basis
from studio.groom import complete


def sample_avatar(*, with_hair=False):
    identity = np.zeros(253, "f")
    identity[1:4] = [0.45, -0.6, 0.54]
    skin = np.full((1024, 1024, 3), [191, 147, 118], "u1")
    crown = np.tile(np.float32([0, 0.383, 0.086, 0.17, 0.13, 0.11, 0.001, 0.9, 0, 1, 0]), (500, 1))
    crown[:, 0] = np.linspace(-0.04, 0.04, len(crown))
    avatar = Avatar(identity, skin, 6, 96, 1.5, hair=crown)
    return complete(avatar, Basis()) if with_hair else avatar

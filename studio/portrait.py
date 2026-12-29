"""Pose-independent portrait materials and relative adult age shapes for GNM v4.

All fields are in template millimetres. The material bake runs once per
profile. Moving the slider never runs image processing or changes topology.
"""

from functools import lru_cache

import cv2
import numpy as np

from .assets import MODELS
from .texture import normals, raster


def ramp(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def bell(x):
    return np.exp(-x * x)


@lru_cache(maxsize=1)
def shapes():
    """Local displacements of the soft tissues. The skull, eyes, teeth and lips stay registered."""
    with np.load(MODELS / "gnm_head.npz") as data:
        template = data["template_vertex_positions"]
        groups = dict(zip(data["vertex_group_names"], data["vertex_groups"]))
    x, y, z = template.T * 1000
    u = abs(x)

    def oval(cx, cy, w, h):
        return bell((u - cx) / w) * bell((y - cy) / h)

    cheek = oval(39, 267, 22, 25)
    hollow = oval(49, 249, 17, 24)
    jaw = oval(40, 216, 19, 24)
    chin = oval(0, 200, 26, 16)
    nose = oval(0, 266, 11, 12) * ramp((z - 121) / 13)
    bag = oval(32, 287, 16, 5)
    temple = oval(60, 312, 13, 25)
    brow = oval(34, 319, 23, 9)
    neck = oval(17, 165, 28, 22) * ramp((z - 24) / 35)
    fold = bell((u - (19 + 0.41 * (260 - y))) / 4.6) * bell((y - 245) / 21)
    # Protect both lid rims and the wet lip margin from separation at a blink or smile.
    support = groups["skin_exterior"] * ramp((z - 17) / 55) * ramp((337 - y) / 14)
    support *= 1 - ramp((1.22 - np.hypot((u - 31) / 19, (y - 303) / 11)) / 0.4)
    support *= 1 - ramp((1.35 - np.hypot(x / 25, (y - 231) / 12)) / 0.46)

    def offset(dx, dy, dz):
        return (np.column_stack((dx * np.tanh(x / 14), dy, dz)) * support[:, None] * 0.001).astype(
            "f"
        )

    young = offset(
        0.9 * cheek + 1.7 * hollow - 2.5 * jaw + 0.8 * temple,
        2 * cheek + 3 * jaw + 1.6 * chin + 1.1 * brow + 1.3 * nose,
        3.3 * cheek + 1.1 * fold - 1.3 * chin - 1.9 * nose - 1.6 * neck + 0.7 * bag,
    )
    old = offset(
        -1.4 * cheek - 1.6 * hollow + 3.6 * jaw - 1.7 * temple,
        -3.2 * cheek - 4.7 * jaw - 1.5 * chin - 1.8 * brow - 2.1 * nose - 0.7 * bag,
        -3.1 * cheek - 1.9 * fold + 1.3 * jaw + 1.4 * nose + 1.35 * bag + 3.2 * neck,
    )
    return young, old


class AgeShape:
    def __init__(self, neutral):
        with np.load(MODELS / "gnm_head.npz") as data:
            faces = data["triangles"]
        normal = normals(neutral, faces)
        self.ends = [(d, normals(neutral + d, faces) - normal) for d in shapes()]

    def pose(self, vertices, normal, rotation, age):
        delta, dn = self.ends[age > 0]
        matrix = rotation.T * np.float32(abs(age) / 100)
        return vertices + delta @ matrix, normal + dn @ matrix


def strand_colors(hair, *, splats=False):
    """Reduce outliers at segmented roots without flattening entire locks."""
    if len(hair) < 160:
        return hair
    out = hair.copy()
    color = out[:, 3:6]
    base = np.percentile(color, 60, axis=0).astype("f")
    # Mesh ribbons are opaque. The Gaussian counterpart already blends
    # neighboring fibers, so it needs less compression of the extremes.
    color += (0.11 if splats else 0.26) * (base - color)
    # A narrow part can pick up the monitor's blue spill in a dark groom.
    # Only correct excess blue relative to the subject's own hair color.
    spill = ramp((color[:, 2] - color[:, 0] - (base[2] - base[0]) - 0.03) / 0.13)
    spill *= ramp((out[:, 1] - 0.339) / 0.045) * ramp((0.31 - base.mean()) / 0.16)
    color += (1.4 * base - color) * (0.69 * spill[:, None])
    return out


def strand_phase(hair):
    """Give every segment of a lock the same greying threshold in both renderers."""
    from .strand_field import STEPS

    guides = np.linalg.norm(hair[:, 8:], axis=1) > 1.73
    phase = np.full(len(hair), 0.5, "f")
    count = int(guides.sum())
    if count and not count % STEPS:
        rng = np.random.default_rng(7301)
        phase[guides] = np.repeat(rng.random(count // STEPS, dtype="f"), STEPS)
    return phase


def hair_tone(rgb, position, age, phase):
    """Preserve differences between strands, bringing silver in at the temples first."""
    intensity = rgb @ np.float32([0.27, 0.58, 0.15])
    silver = ramp((abs(position[:, 0]) - 0.031) / 0.048)
    gray = 0.49 + 0.24 * silver + 0.63 * (phase - 0.5)
    target = np.clip(0.18 + 1.77 * intensity, 0.19, 0.88)
    return (
        rgb
        + ramp((max(age, 0) / 100 * gray - 0.04) / 0.88)[:, None] * (target[:, None] - rgb)
        + min(age, 0) / 100 * 0.23 * rgb
    )


HAIR_TONE = """
uniform float age;
in float phase;
vec3 hairTone(vec3 c, vec3 p){
    float value=dot(c,vec3(.27,.58,.15));
    float gray=.49+.24*smoothstep(.031,.079,abs(p.x))+.63*(phase-.5);
    float silver=clamp(.18+1.77*value,.19,.88);
    return mix(c,vec3(silver),smoothstep(.04,.92,max(age,0.)*gray)) + min(age,0.)*.23*c;
}
"""


def creases(x, y, grain):
    """Folds in anatomical coordinates, with soft shoulders on the lit side."""
    u = abs(x)
    wobble = 0.23 * np.sin(0.6 * x + 0.19 * y) + 0.14 * grain

    def line(d, width):
        return 0.46 * bell((d - 1.4 * width) / (width * 1.27)) - bell(d / width)

    relief = np.zeros_like(x)
    for h, w, phase in [(331, 24, 0.1), (336, 38, 1.4), (344, 32, 2.6), (350, 22, 3.3)]:
        d = y - h + (0.0025 * x * x) + 0.72 * np.sin(x * 0.18 + phase) + wobble
        relief += 21 * line(d, 0.67) * bell((x / w) ** 2) * (0.67 + 0.33 * np.sin(x * 0.32 + phase))
    # Glabella, under-eye arc and lateral canthus.
    relief += 19 * line(u - 4 - 0.014 * (y - 317) ** 2 + wobble, 0.93) * bell((y - 319) / 9)
    relief += 21 * line(y - 286 - 0.020 * (u - 32) ** 2 + wobble, 0.95) * bell((u - 33) / 14)
    for slope in (-0.66, -0.31, 0.03, 0.35):
        d = y - 302 - slope * (u - 46) + wobble + 0.43 * np.sin(0.81 * u + slope)
        relief += 24 * line(d, 0.62) * bell((u - 54) / 7)
    # Nasolabial groove, corners of the mouth, and soft neck bands.
    d = u - 19 - 0.49 * (260 - y) + 0.004 * (249 - y) ** 2 + wobble
    relief += 29 * line(d, 1.65) * bell((y - 246) / 19)
    relief += 21 * line(u - 25 - 0.31 * (231 - y) + wobble, 1.3) * bell((y - 219) / 13)
    relief += 13 * line(y - 155 - 0.003 * x * x + wobble, 1.4) * bell(x / 33)
    return relief


def bake(avatar):
    """Attach measured detail, roughness and two signed age corrections to the photo atlas."""
    with np.load(MODELS / "gnm_head.npz") as data:
        groups = dict(zip(data["vertex_group_names"], data["vertex_groups"]))
        faces = data["triangles"]
        skin = groups["skin"][faces[:, 0]] > 0.5
        uv = data["triangle_uvs"][skin].copy()
        uv[:, :, 1] = 1 - uv[:, :, 1]
        faces = faces[skin]
        base = data["template_vertex_positions"] * 1000
    photo = avatar.texture
    size = len(photo)
    result = photo.copy()
    # R/G: younger and older luminance offsets, B: sebum/reflectance, A: skin mask.
    material = np.empty((size, size, 4), "u1")
    material[:] = (128, 128, 0, 0)
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype("f")
    fine = gray - cv2.GaussianBlur(gray, (0, 0), size / 1350)
    medium = gray - fine - cv2.GaussianBlur(gray, (0, 0), size / 275)
    rng = np.random.default_rng(2816)

    def field(scale):
        a = rng.standard_normal((size // scale, size // scale), dtype="f")
        return cv2.resize(a, (size, size), interpolation=cv2.INTER_CUBIC)

    pores, blotches = field(2), field(13)
    hair = avatar.hair
    crown = hair[(hair[:, 1] > 0.36) & (abs(hair[:, 0]) < 0.06)]
    root = np.median(crown[:, 3:6], axis=0) * 228 if len(crown) > 160 else None
    for iy, ix, tri, weights in raster(uv * size - 0.5, size, size):
        ids = faces[tri]
        x, y, z = np.einsum("ij,ijk->ik", weights, base[ids]).T
        u = abs(x)
        outside = np.einsum("ij,ij->i", weights, groups["skin_exterior"][ids])
        valid = outside * ramp((z - 19) / 60) * ramp((y - 129) / 49) * ramp((375 - y) / 26)
        eye = ramp((np.hypot((u - 31) / 18, (y - 303) / 10) - 0.82) / 0.55)
        brow = 1 - 0.94 * bell((y - 317) / 6) * bell((u - 31) / 21)
        lip = ramp((np.hypot(x / 26, (y - 231) / 11) - 0.86) / 0.36)
        mask = valid * eye * lip * brow
        t = gray[iy, ix]
        grain = pores[iy, ix]
        low = blotches[iy, ix]
        micro = fine[iy, ix]
        mid = medium[iy, ix]
        # Recover fine facial hair and eyebrow texture without boosting dark creases.
        high = np.clip(0.37 * micro + 0.11 * mid, -6, 6) * valid
        variation = (1.55 * grain + 0.60 * low) * mask
        color = photo[iy, ix].astype("f") + (high + variation)[:, None]
        # The jaw casts a soft occlusion band across the front of the neck.
        neck = ramp((203 - y) / 23) * ramp((102 - z) / 34) * ramp((z + 12) / 57) * outside
        color *= 1 - (neck * (0.044 + 0.080 * bell((y - 180) / 19)))[:, None]
        if root is not None:
            # Cap only the scalp behind the hairline. Forehead height varies
            # widely between fitted subjects, so never darken exposed skin.
            part = ramp((y - 378) / 15) * ramp((64 - u) / 27) * outside
            part *= 1 - ramp((t - 74) / 58)
            color += (root * (1 + 0.052 * grain[:, None]) - color) * part[:, None] * 0.84
        result[iy, ix] = np.clip(color + 0.5, 0, 255)
        trough = bell((u - 31) / 17) * bell((y - 285) / 8)
        fold = bell((u - 20 - 0.4 * (260 - y)) / 5) * bell((y - 246) / 18)
        # Retain real pore contrast in the younger endpoint. Reduce deeper
        # lines and the beard shadow more than the finest spatial frequencies.
        beard = ramp((261 - y) / 46) * ramp((y - 173) / 26)
        young = (
            -np.clip(0.46 * micro + 0.73 * mid, -24, 24)
            + 11 * trough
            + 8 * fold
            + beard * ramp((166 - t) / 75) * 15
        )
        old = (
            creases(x, y, grain)
            + np.clip(0.70 * micro + 0.26 * mid, -10, 10)
            - 10 * trough
            - 6 * fold
        )
        old += 1.7 * grain + 1.9 * low - 12 * ramp((low - 1.38) * 1.95)
        oil = (
            0.26
            + 0.4 * bell(x / 17) * bell((y - 276) / 27)
            + 0.28 * bell(x / 39) * bell((y - 338) / 22)
        )
        oil += 0.14 * bell((u - 41) / 15) * bell((y - 276) / 14)
        material[iy, ix] = np.clip(
            np.column_stack(
                (
                    128 + 2 * mask * young,
                    128 + 2 * mask * old,
                    255 * oil * mask * np.clip(1 + 0.038 * micro + 0.095 * grain, 0.32, 1.64),
                    255 * mask,
                )
            )
            + 0.5,
            0,
            255,
        )
    return result, material


def export_texture(avatar):
    color, material = avatar.surface
    if not avatar.age:
        return color
    offset = (material[:, :, int(avatar.age > 0)].astype("f") - 128) * 0.5
    rgb = color.astype("f") + (offset * (abs(avatar.age) / 100))[:, :, None]
    rgb += (material[:, :, 3].astype("f") * (avatar.age / 25500))[:, :, None] * np.float32(
        [-4, -1, 1]
    )
    return np.clip(rgb + 0.5, 0, 255).astype("u1")


SKIN_FINISH = """
uniform sampler2D skinMaterial;
uniform float age;
vec3 finishTone(vec3 base, vec4 m) {
    float change=dot(m.rg-vec2(128./255.),vec2(max(-age,0.),max(age,0.)));
    return base + .5*change + age*m.a*vec3(-4.,-1.,1.)/255.;
}
// Broad rough reflection plus a more concentrated surface highlight.
float skinLobes(vec3 n, vec3 point) {
    vec3 v=normalize(vec3(0.,0.,.95238)-point);
    vec3 h=normalize(v+vec3(-.48,.59,.74));
    float d=max(0.,dot(n,h));
    float a=d*d;
    a*=a; a*=a; a*=a;
    float b=a*a; b*=b; b*=b;
    return .025*a+.045*b;
}
"""

"""Render a private, camera-free pose sheet through the same OpenGL scene as Face Studio."""

import argparse
import subprocess
import threading
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import cv2
import moderngl as gl
import numpy as np

from studio.assets import ROOT, prepare
from studio.avatar import Avatar, Basis
from studio.creator import rest_mesh
from studio.dlss_view import DlssPass
from studio.metrics import FrameTiming
from studio.renderer import BACKGROUND_VERT, HeadRenderer
from studio.texture import normals

POSES = [
    (0, {}),
    (68, {}),
    (180, {}),
    (-120, {}),
    (-32, {"SmileWide": 1}),
    (5, {"BlinkLeft": 1, "BlinkRight": 1}),
    (0, {"MouthOpen": 1}),
    (22, {"Pucker": 1}),
]


def turntable(fps):
    """Full orbit, followed by a series of rig expressions."""
    for tick in range(10 * fps):
        t = tick / fps
        progress = min(t / 6, 1)
        angle = 360 * (progress - np.sin(2 * np.pi * progress) / (2 * np.pi))

        def pulse(center, width, t=t):
            return 0.5 + 0.5 * np.cos(np.pi * min(abs(t - center) / width, 1))

        blink = pulse(6.27, 0.145) + pulse(8.66, 0.145)
        yield (
            angle + 12 * pulse(7.25, 1.1) - 14 * pulse(9.0, 0.91),
            {
                "BlinkLeft": blink,
                "BlinkRight": blink,
                "SmileWide": pulse(7.2, 0.86),
                "MouthOpen": 0.49 * pulse(8.25, 0.43),
                "Pucker": 0.74 * pulse(9.23, 0.61),
            },
        )


class OfflineWorker:
    """No drops for QA, with the same processing and display passes as the viewer."""

    def __init__(self, processor):
        self.processor = processor
        self.result = None

    def take(self):
        result, self.result = self.result, None
        return result

    def available(self):
        return self.result is None

    def offer(self, frame):
        self.result = self.processor.process(frame)
        return True


def frames(avatar, height, poses, *, dlss=False):
    if dlss:
        from studio.dlss import DlssProcessor

        with closing(DlssProcessor(print, threading.Event(), native=dlss == "native")) as processor:
            yield from render_poses(avatar, height, poses, OfflineWorker(processor), dlss=dlss)
    else:
        yield from render_poses(avatar, height, poses, None)


def guide_sheet(source, result, velocity, depth):
    """Keep annotations in the diagnostic export, outside neural inputs."""
    tiles = []
    for frame, name in [
        (source, "Gaussian splats"),
        (result, "DLSS 5  /  Native motion"),
        (velocity, "Velocity  /  Current to previous"),
        (depth, "Depth  /  Near to far"),
    ]:
        tile = np.ascontiguousarray(frame)
        h = tile.shape[0]
        cv2.putText(
            tile,
            name,
            (int(h * 0.04), int(h * 0.066)),
            cv2.FONT_HERSHEY_SIMPLEX,
            h / 845,
            (228, 232, 235),
            max(1, round(h / 480)),
            cv2.LINE_AA,
        )
        tiles.append(tile)
    return np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))


def render_poses(avatar, height, poses, worker, *, dlss=False):
    ctx = gl.create_standalone_context(require=330)
    scene = HeadRenderer()
    scene.configure()
    scene.initialize_buffers(ctx)
    if worker:
        post = DlssPass(ctx, BACKGROUND_VERT, native=dlss == "native")
    width = round(height * 0.44) * 2
    fb = ctx.simple_framebuffer((width, height), components=3)
    rest = rest_mesh(avatar)
    scene.set_avatar(avatar, True, rest)
    rig = Basis()
    with np.load(ROOT / "assets" / "expressions.npz") as presets:
        offsets = {
            name: np.einsum("i,ivc->vc", presets[name], rig.expr) * np.float32([1, -1, -1])
            for name in presets.files
        }
        last = None
        for i, (angle, expression) in enumerate(poses):
            mesh = rest
            if any(expression.values()):
                v = rest.vertices + sum(offsets[k] * w for k, w in expression.items() if w)
                v = v.astype("f")
                mesh = SimpleNamespace(vertices=v, normals=normals(v, rig.faces))
            if mesh is not last:
                scene.submit(mesh)
                last = mesh
            scene.yaw = np.deg2rad(angle)

            def read():
                pixels = np.frombuffer(fb.read(components=3, alignment=1), np.uint8)
                return pixels.reshape(height, width, 3)[::-1, :, ::-1]

            scene.draw(fb)
            if worker:
                before = read()
                scene.pending_timing = FrameTiming(i, i / 30, (0.0, 0.0, 0.0))
                post.draw(scene, fb, worker, 1.0)
                if post.draw(scene, fb, worker, 1.0) is None:
                    raise RuntimeError("No processed frame received")
                after = read()
                if dlss == "native":
                    post.display(scene, fb, 1.0, 1)
                    velocity = read()
                    post.display(scene, fb, 1.0, 2)
                    yield guide_sheet(before, after, velocity, read())
                else:
                    yield np.hstack((before, after))
            else:
                yield read()
    print(
        ctx.info["GL_RENDERER"],
        scene.cloud.cloud.vertices,
        "skin",
        len(avatar.hair),
        "hair",
    )
    fb.release()
    ctx.release()


def age_sheet(avatar, height):
    """Two live render paths at three age settings with a common neutral pose."""
    ctx = gl.create_standalone_context(require=330)
    try:
        scene = HeadRenderer()
        scene.configure()
        scene.initialize_buffers(ctx)
        rest = rest_mesh(avatar)
        width = round(height * 0.42) * 2
        fb = ctx.simple_framebuffer((width, height), components=3)
        gap = max(2, height // 120)
        header = round(height * 0.095)
        sheet = np.full((2 * (height + header) + gap, 3 * width + 2 * gap, 3), (28, 23, 20), "u1")
        for row, mode in enumerate(("Mesh", "Gaussian splatting")):
            scene.set_avatar(avatar, row == 1, rest)
            scene.submit(rest)
            for column, (age, label) in enumerate(
                ((-100, "Younger"), (0, "As scanned"), (100, "Older"))
            ):
                scene.set_age(age)
                scene.draw(fb)
                pixels = np.frombuffer(fb.read(components=3, alignment=1), "u1")
                x = column * (width + gap)
                y = row * (height + header + gap)
                tile = sheet[y : y + height + header, x : x + width]
                tile[header:] = pixels.reshape(height, width, 3)[::-1, :, ::-1]
                cv2.putText(
                    tile,
                    f"{mode}   /   {label}",
                    (round(height * 0.036), round(header * 0.66)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    height / 940,
                    (211, 235, 224),
                    max(1, height // 390),
                    cv2.LINE_AA,
                )
        return sheet
    finally:
        ctx.release()


def sheet(avatar, height=480, *, dlss=False):
    if dlss == "native":
        return list(frames(avatar, height, [(0, {}), (5, {"SmileWide": 0.45})], dlss=dlss))[-1]
    images = list(frames(avatar, height, POSES, dlss=dlss))
    if dlss:
        return np.vstack([np.hstack((images[0], images[4])), np.hstack((images[5], images[6]))])
    return np.vstack((np.hstack(images[:4]), np.hstack(images[4:])))


def movie(avatar, output, height, fps=60, *, dlss=False):
    width = round(height * 0.44) * (4 if dlss else 2)
    command = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height * 2 if dlss == 'native' else height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-pix_fmt",
        "yuv420p",
        "-vcodec",
        "libx264",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        output,
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in frames(avatar, height, turntable(fps), dlss=dlss):
            encoder.stdin.write(frame.tobytes())
    if encoder.returncode:
        raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("profile")
    parser.add_argument("output")
    parser.add_argument("--height", type=int, default=480)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--age-sheet",
        action="store_true",
        help="Render younger, scanned and older variants as a PNG",
    )
    modes.add_argument(
        "--compare-dlss5",
        action="store_const",
        const="video",
        help="Show splats and community DLSS 5 side by side",
    )
    modes.add_argument(
        "--compare-dlss5-native",
        action="store_const",
        const="native",
        dest="compare_dlss5",
        help="Show splats, DLSS 5, renderer velocity and depth together",
    )
    args = parser.parse_args()
    if Path(args.output).exists() or args.height < 128 or args.height > 2048 or args.height % 2:
        parser.error("Choose a new output path and an even height between 128 and 2048")
    prepare(head_only=True)
    if args.age_sheet:
        if Path(args.output).suffix.lower() != ".png":
            parser.error("--age-sheet needs a PNG output")
        if not cv2.imwrite(args.output, age_sheet(Avatar.portrait(args.profile), args.height)):
            raise RuntimeError("Cannot write the age comparison")
    elif Path(args.output).suffix.lower() == ".mp4":
        movie(
            Avatar.portrait(args.profile),
            args.output,
            args.height,
            fps=30 if args.compare_dlss5 else 60,
            dlss=args.compare_dlss5,
        )
    elif not cv2.imwrite(
        args.output, sheet(Avatar.portrait(args.profile), args.height, dlss=args.compare_dlss5)
    ):
        raise RuntimeError("Cannot write the pose sheet")

"""Build a local Face Studio avatar from photos or a short video."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from studio.avatar import Avatar, Basis, View, build, fit, select_views
from studio.glb import export
from studio.reflectance import fit_response
from studio.scan_archive import load_views
from studio.tracking import Tracker


def frames(args):
    if args.photos:
        for path in args.photos:
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode {path}")
            yield image
        return
    video = cv2.VideoCapture(str(args.video))
    try:
        if not video.isOpened():
            raise ValueError("Could not open video")
        stride = max(1, round(video.get(cv2.CAP_PROP_FRAME_COUNT) / 32))
        for _ in range(32):
            ok, frame = video.read()
            if not ok:
                break
            yield frame
            for _ in range(stride - 1):
                if not video.grab():
                    return
    finally:
        video.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--photos", type=Path, nargs="+")
    source.add_argument(
        "--scan", type=Path, help="Folder with eight full-resolution PNGs and scan.json"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New profile path ending in .npz"
    )
    parser.add_argument("--glb", type=Path, help="Also export a new Blender-compatible .glb")
    parser.add_argument(
        "--refine",
        type=Path,
        help="Fit view-dependent light from the original --scan to this existing avatar",
    )
    parser.add_argument(
        "--photo-fit",
        action="store_true",
        help="Compare renders to all eight scan views and write a PNG and JSON beside the result",
    )
    parser.add_argument(
        "--hair-template", type=Path, help="Try a saved hairstyle during --photo-fit"
    )
    args = parser.parse_args()
    if (args.refine or args.photo_fit) and not args.scan:
        parser.error("--refine and --photo-fit require the original --scan folder")
    if args.hair_template and not args.photo_fit:
        parser.error("--hair-template requires --photo-fit")
    if args.photo_fit and any(args.output.with_suffix(ext).exists() for ext in (".png", ".json")):
        parser.error("Choose a new output name for the comparison PNG and JSON")
    for path, suffix in [(args.output, ".npz"), (args.glb, ".glb")]:
        if path and (path.exists() or path.suffix.lower() != suffix):
            parser.error(f"Choose an unused {suffix} filename for {path}")
    if args.photos and not 3 <= len(args.photos) <= 32:
        parser.error("Provide 3 to 32 photos of the same person")
    tracker = Tracker(status=print)
    views = list(load_views(args.scan, tracker)) if args.scan else []
    for frame in () if args.scan else frames(args):
        if args.photos:
            tracker.reset()
            tracker.landmarks(frame)
        p = tracker.predict(frame, smoothing=False)
        try:
            views.append(View.take(frame, p))
        except ValueError as exc:
            print(f"Skipped view. {exc}")
    avatar = Avatar.portrait(args.refine) if args.refine else build(views, print)
    if args.photo_fit:
        from studio.photo_fit import refine

        template = Avatar.load(args.hair_template) if args.hair_template else None
        result = refine(avatar, views, print, template=template)
        avatar = result.avatar
        print("Comparison error", result.summary)
        ok, png = cv2.imencode(".png", cv2.cvtColor(result.sheet, cv2.COLOR_RGB2BGR))
        if not ok:
            raise OSError("Could not encode comparison sheet")
        with args.output.with_suffix(".png").open("xb") as image:
            image.write(png)
        with args.output.with_suffix(".json").open("x", encoding="utf8") as log:
            json.dump(result.history, log, indent=2, allow_nan=False)
    elif args.refine:
        from studio.lids import clean_profile_lids

        avatar = clean_profile_lids(avatar)
        rig = Basis()
        faces = select_views([view for view in views if isinstance(view, View)])
        _, observations, _ = fit(rig, faces)
        avatar = fit_response(avatar, rig, observations, print)
        if avatar.response is None:
            parser.error("The scan needs three distinct angles spanning at least 30 degrees")
    print(
        f"{avatar.views} views, {avatar.yaw_span:.1f} degrees, median reprojection error {avatar.error_px:.2f} px"
    )
    avatar.save(args.output)
    if args.glb:
        export(avatar, args.glb)


if __name__ == "__main__":
    main()

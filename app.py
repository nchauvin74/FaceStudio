"""Face Studio — live webcam GNM v4 tracking."""

import argparse
import sys

from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication, QMessageBox

from studio.assets import prepare
from studio.scan_setup import prepare_scan
from studio.ui import Window
from studio.video import RENDER_MODES


def create_app(multisampling=4):
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSwapInterval(0)
    fmt.setSamples(multisampling)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QApplication([sys.argv[0]])
    try:
        # The renderer can need the head before the tracking worker starts.
        # The worker also verifies and repairs the remaining checkpoints.
        prepare(head_only=True)
        if sys.platform == "win32":
            prepare_scan()
    except (OSError, RuntimeError) as exc:
        QMessageBox.critical(None, "Model setup failed", str(exc))
        raise SystemExit(1) from exc
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--demo", action="store_true", help="Play Google's synthetic sample")
    source.add_argument("--camera", type=int, help="Preferred camera index")
    source.add_argument(
        "--conversation", action="store_true", help="Talk to a saved avatar without camera tracking"
    )
    parser.add_argument("--avatar", help="Open a saved Face Studio .npz avatar")
    parser.add_argument(
        "--age", type=int, help="Relative age effect from -100 to +100, 0 for the scan"
    )
    parser.add_argument(
        "--render",
        choices=tuple(RENDER_MODES),
        default="splats",
        help="Initial output for a saved avatar",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    if args.age is not None and (not args.avatar or not -100 <= args.age <= 100):
        parser.error("--age requires --avatar and a value between -100 and 100")
    if args.render != "splats" and not args.avatar:
        parser.error(f"--render {args.render} requires --avatar")
    app = create_app(multisampling=0 if args.avatar else 4)
    window = Window(args)
    if args.avatar:
        window.creator.open_profile(args.avatar)
        window.landmark_toggle.setChecked(False)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

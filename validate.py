"""Compare the GPU execution path with the official LiteRT models on a real crop."""

import cv2
import numpy as np

from studio.assets import DEMO, MODELS
from studio.head import Parameters
from studio.tracking import LiteModel, Tracker


def main():
    gpu = Tracker("cuda", print)
    ref_glr = LiteModel(MODELS / "glr/model.tflite", "serving_default")
    ref_gmr = LiteModel(MODELS / "gmr/model.tflite", "inference_with_camera_to_image")
    clip = cv2.VideoCapture(str(DEMO))
    errors = []
    try:
        for i in (0, 32, 64, 96):
            clip.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = clip.read()
            if not ok:
                raise RuntimeError("Missing test frame")
            # Exercise detection with a smaller, off-center face in a 720p frame.
            frame = np.full((720, 1280, 3), 65, np.uint8)
            frame[120:600, 320:704] = img
            gpu.reset()
            roi = gpu.locate(frame)
            assert roi is not None
            p = gpu.predict(frame, smoothing=False)
            assert p is not None
            assert p.points.shape == (729, 2) and p.vertices.shape == (17821, 3)
            glr = ref_glr(image=roi.extract(frame, 448, cv2.BORDER_CONSTANT))
            xy = roi.map(glr["landmarks_pixel"][0])
            err = np.linalg.norm(p.points - xy, axis=1).mean()
            inputs = {
                "color_image": p.crop.extract(frame, 252, cv2.BORDER_REPLICATE),
                "camera_to_image": p.crop.intrinsics(1280, 720),
            }
            cpu = Parameters.decode(ref_gmr(**inputs))
            difference = gpu.head(cpu) - p.vertices
            mm = 1000 * np.linalg.norm(difference, axis=1).mean()
            rot = np.max(abs(p.raw.rotations - cpu.rotations))
            print(
                f"Frame {i:2d}   mean landmark delta {err:.3f} px   "
                f"mean vertex delta {mm:.3f} mm   max rotation entry delta {rot:.5f}"
            )
            errors.append((err, mm, rot))
            assert gpu.predict(np.zeros_like(frame)) is None
            assert gpu.roi is None and gpu.pose is None
    finally:
        clip.release()
    assert np.all(np.max(errors, axis=0) < [0.5, 2.0, 0.01]), "GPU output deviates from LiteRT"
    print("Passed GPU parity, tracking loss and reacquisition checks.")


if __name__ == "__main__":
    main()

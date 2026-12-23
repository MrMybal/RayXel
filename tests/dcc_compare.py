"""Compare the paired HDR-lit viewport captures from build-ue.ps1 -Courtyard -Panel.

Run with python tests/dcc_compare.py [5.5]. Metrics are display RGB code
values, not errors in scene-linear radiance. Requires NumPy and Pillow.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def pair(folder, names):
    def load(stem):
        with Image.open(folder / (stem + ".png")) as image:
            return np.asarray(image.convert("RGB"), dtype=np.float32)

    ref, result = map(load, names)
    if ref.shape != result.shape:
        raise ValueError(f"{names}: mismatched viewports {ref.shape} / {result.shape}")
    mae = np.abs(ref - result).mean()
    print(f"{names[0]} vs {names[1]}: {mae:.2f} / 255 mean absolute RGB error")
    if mae > 25 or min(ref.std(), result.std()) < 12:
        raise AssertionError(f"Check exposure, environment, material and camera alignment for {names}")
    return ref, result


def stone(ref, result):
    # Horizontal FOV is fixed in RayXelLab. The reference composition was
    # measured at 871 x 690. Avoid the edges, ground seams and animated FX.
    height, width = ref.shape[:2]
    scale = width / 871
    for name, rect in (("shadow", (40, 284, 156, 365)), ("sun", (580, 282, 710, 353))):
        x0, y0, x1, y1 = rect
        left, right = round(x0 * scale), round(x1 * scale)
        top, bottom = (round(height / 2 + (y - 345) * scale) for y in (y0, y1))
        if not (0 <= top < bottom <= height and 0 <= left < right <= width):
            raise ValueError("Courtyard inspection windows are outside the viewport")
        a, b = (frame[top:bottom, left:right].mean(axis=-1).ravel() for frame in (ref, result))
        if min(a.std(), b.std()) < 3:
            raise AssertionError(f"Uniform procedural stone in {name}")
        correlation = np.corrcoef(a, b)[0, 1]
        print(f"Courtyard stone in {name}: mean RGB pattern correlation {correlation:.3f}")
        if not correlation > .75:
            raise AssertionError(f"Wrong world projection in {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", nargs="?", default="5.5")
    args = parser.parse_args()
    saved = Path(__file__).resolve().parents[1] / "build" / ("ue-" + args.version) / "Saved"
    stone(*pair(saved, ("CourtyardUnreal", "CourtyardRayXel")))
    pair(saved, ("RayXelOutdoorPT", "RayXelViewport"))

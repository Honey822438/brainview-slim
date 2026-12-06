"""
test_position.py — does the dot view keep the object where it is?  (left / centre / right)

Test A (renderer, real pictures): mirroring a real picture must mirror the dot view (the dots really follow the user's picture).
Test B (whole pipeline = what the app does): the SAME real object is placed at 20% / 50% / 80% of the width (examples/banana_*.jpg).
         For each placement and each grid size we check
           1. the scene step reports the right position word (left / centre / right),
           2. the centre of the part of the dot view that differs from the background (measured at the electrode centres, i.e. where
              the dots are) is within 8% of the width of the object's true centre,
           3. the dot-view centre moves left -> centre -> right in the right order,
           4. the object is found again in the recommended version (box IoU >= 0.5). Only REQUIRED at 64x64: at 32x32 the detector
              often cannot re-find a small object in the blurry version (also seen in the 200-picture experiment, mean IoU 0.40),
              so there the IoU is printed for information.
Note on measuring: the rendered dots leave dim gaps between them, so a plain background looks like a regular ripple; taking the
brightness centre over all pixels would be pulled towards the middle. Hence the measurement at the electrode centres.
Run:  python -m src.test_position          (needs the GPU models, about 1 minute)
"""
import sys

import numpy as np
from PIL import Image, ImageOps

from src import config, phosphenes, pipeline, simplify
from src.scene import interpret

EXAMPLES = config.ROOT / "examples"
TOLERANCE = 0.08
EXPECTED = {"left": 0.2, "centre": 0.5, "right": 0.8}


def dot_centre(phos: Image.Image, n: int) -> float:
    """Horizontal centre (0..1) of what differs from the background, read at the n x n electrode centres of the dot view."""
    b = np.asarray(phos.convert("L"), dtype=np.float32) / 255
    idx = ((np.arange(n) + 0.5) * b.shape[0] / n).astype(int)
    return phosphenes.centroid(b[np.ix_(idx, idx)])[0]


def test_a() -> bool:
    print("Test A: mirror a real picture -> the dot view must mirror too")
    ok = True
    for name in ("gopher", "rooster", "station_wagon"):
        img = Image.open(EXAMPLES / f"{name}.jpg").convert("RGB")
        for n in (32, 64):
            a = np.asarray(phosphenes.render(img, n).convert("L"), dtype=float)
            b = np.asarray(phosphenes.render(ImageOps.mirror(img), n).convert("L"), dtype=float)[:, ::-1]
            corr = np.corrcoef(a.ravel(), b.ravel())[0, 1]
            cx = dot_centre(phosphenes.render(img, n), n) + dot_centre(phosphenes.render(ImageOps.mirror(img), n), n)
            good = corr > 0.99 and abs(cx - 1) < 0.01
            ok &= good
            print(f"   {name:<14} {n}x{n}: view(mirrored picture) vs mirrored view: correlation {corr:.4f}, centres add up to {cx:.3f} (want 1.000) {'OK' if good else 'FAIL'}")
    return ok


def test_b() -> bool:
    print("Test B: same real object at left / centre / right through the whole pipeline")
    ok = True
    for grid in (32, 64):
        centres = {}
        for label, true_x in EXPECTED.items():
            img = Image.open(EXAMPLES / f"banana_{label}.jpg").convert("RGB")
            res = pipeline.analyse(img, "sub-01", grid)
            sc, rec = res["scene"], res["methods"]["Brain-guided"]
            mask = res["mask"]
            obj_x = float(np.where(mask)[1].mean() / mask.shape[1]) if mask is not None else float("nan")
            dx = dot_centre(res["phosphene"], grid)
            centres[label] = dx
            checks = {"position word": sc["position"] == label, f"dots within {TOLERANCE:.0%} of the object": abs(dx - obj_x) < TOLERANCE}
            if grid >= 64:  # see the docstring: required only where the detector is expected to work
                checks["object found in recommended version (IoU>=0.5)"] = bool(rec["found_share"] >= 0.5)  # single banana: its one object is re-found
            ok &= all(checks.values())
            print(f"   {grid}x{grid} {label:<6}: scene says '{sc['position']}' ({sc['label']} {sc['score']:.0%}); object centre x={obj_x:.2f}, "
                  f"dot-view centre x={dx:.2f}, recommended='{res['recommended_style']}', IoU={rec['iou']:.2f} -> "
                  + ("OK" if all(checks.values()) else "FAIL: " + ", ".join(k for k, v in checks.items() if not v)))
        ordered = centres["left"] < centres["centre"] < centres["right"]
        ok &= ordered
        print(f"   {grid}x{grid} dot-view centres left/centre/right = {centres['left']:.2f} / {centres['centre']:.2f} / {centres['right']:.2f} "
              f"{'OK (moves left to right)' if ordered else 'FAIL (wrong order)'}")
    return ok


if __name__ == "__main__":
    good = test_a() & test_b()
    print("ALL POSITION TESTS PASSED" if good else "SOME POSITION TESTS FAILED")
    sys.exit(0 if good else 1)

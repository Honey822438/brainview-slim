"""
scene_check.py — figure for the scene step. One row per picture:
   [boxes: COCO detector only] [boxes + open-vocabulary pass] [No background, 32x32] [implant view] [implant view, objects brighter]
The title of the first column also says which object the OLD rule ("most confident, no size") would have picked.
Usage:  python -m src.scene_check results/scene_v3_figure.png
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src import phosphenes, simplify
from src.pipeline import prepare_image
from src.scene import SURFACES, draw, interpret, solid_objects

EX = Path(__file__).resolve().parents[1] / "examples"
PICS = ["football", "street_bus", "room_living", "room_desk", "cat_partly_hidden", "baton",
        "banana_left", "banana_centre", "banana_right", "bonnet"]


def old_rule_main(sc) -> str:
    """What the first version would have chosen: the most confident non-surface detection >= 0.5."""
    c = [o for o in sc["objects"] if o["score"] >= 0.5 and o["label"] not in SURFACES] or [o for o in sc["objects"] if o["score"] >= 0.5]
    return max(c, key=lambda o: o["score"])["label"] if c else "none"


def main(out):
    fig, axes = plt.subplots(len(PICS), 5, figsize=(17, 3.4 * len(PICS)))
    for row, name in zip(axes, PICS):
        img, _ = prepare_image(Image.open(EX / f"{name}.jpg"))
        sc = interpret(img)
        t = time.time(); sv = interpret(img, open_vocab=True); dt = time.time() - t
        extra = [o["label"] for o in sv["objects"] if o["source"] == "open-vocab"]
        nb = simplify.baselines(img, sv, 32)["No background"]
        row[0].imshow(draw(img, sc)); row[0].set_title(f"{name}: {len(solid_objects(sc)) if sc['detected'] else 0} objects (all kept)\n(the first version would have kept only: {old_rule_main(sc)})", fontsize=8)
        row[1].imshow(draw(img, sv)); row[1].set_title(f"+ open-vocab: {len(extra)} new {extra[:3]} ({dt:.1f} s)", fontsize=8)
        row[2].imshow(nb); row[2].set_title("No background (32x32, all objects)", fontsize=8)
        row[3].imshow(phosphenes.render(nb, 32)); row[3].set_title("implant view", fontsize=8)
        row[4].imshow(phosphenes.render(phosphenes.emphasise(nb, sv["all_mask"]), 32)); row[4].set_title("implant view, objects brighter", fontsize=8)
        for a in row: a.axis("off")
    fig.tight_layout(); fig.savefig(out, dpi=75)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])

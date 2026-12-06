"""
scene_compare.py — before/after figure for 'scene step v4' (COCO threshold 0.6, merged same-class duplicates, OWLv2 broad
vocabulary on by default, uncertain flag). 'Before' panels were saved by the previous code in results/scene_v4_before/.
Usage: python -m src.scene_compare results/scene_v4_figure.png
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from src.pipeline import prepare_image
from src.scene import draw, interpret, solid_objects

ROOT = Path(__file__).resolve().parents[1]
PICS = ["property", "football", "cat_partly_hidden", "street_bus", "banana_left", "banana_centre", "banana_right"]


def main(out):
    before = json.loads((ROOT / "results/scene_v4_before/objects.json").read_text())
    fig, axes = plt.subplots(len(PICS), 2, figsize=(11, 5.2 * len(PICS)))
    for row, n in zip(axes, PICS):
        img, _ = prepare_image(Image.open(ROOT / f"examples/{n}.jpg"))
        t = time.time(); sc = interpret(img); dt = time.time() - t
        objs = solid_objects(sc) if sc["detected"] else []
        row[0].imshow(Image.open(ROOT / f"results/scene_v4_before/{n}.png"))
        row[0].set_title(f"{n}: BEFORE ({len(before[n])} objects; COCO >= 0.4, no OWLv2)", fontsize=9)
        row[1].imshow(draw(img, sc))
        txt = ", ".join(f"{o['label']}{'?' if o['uncertain'] else ''} {o['score']:.0%}" for o in objs)
        row[1].set_title(f"AFTER ({len(objs)} objects, {dt:.1f} s): {txt}"[:170], fontsize=8)
        for a in row: a.axis("off")
        print(f"{n:18} before {len(before[n]):2d}: {[f'{l} {s}' for l, s in before[n]][:9]}\n{'':18} after  {len(objs):2d}: {[(o['label'] + ('?' if o['uncertain'] else ''), round(o['score'], 2), o['source'][:1]) for o in objs]}")
    fig.tight_layout(); fig.savefig(out, dpi=70)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])

"""
make_examples.py — creates the small demo pictures in examples/ (run once, needs the raw test images).

    banana_left / banana_centre / banana_right : the SAME real banana (cut out with the Mask R-CNN outline) pasted on a plain grey
                                                 background at 20% / 50% / 80% of the width: for demonstrating that positions are kept
    gopher, rooster, station_wagon             : three real test pictures (animal, bird, car)
    bonnet                                     : a real test picture whose object is NOT among the detector's 80 categories
                                                 (shows the "whole picture" fallback)
Pictures come from THINGS (Hebart et al., 2019), the image set of THINGS-EEG2; they are only used as demo inputs.

Run:  python -m src.make_examples
"""
from pathlib import Path

import numpy as np
from PIL import Image

from src import config
from src.data import concept_name, image_paths, load_metadata
from src.scene import interpret

OUT = config.ROOT / "examples"
S = 480  # size of the synthetic square pictures


def paste_at(cutout: Image.Image, mask: Image.Image, cx: float) -> Image.Image:
    canvas = Image.new("RGB", (S, S), (128, 128, 128))
    k = min(0.40 * S / cutout.width, 0.60 * S / cutout.height)
    size = (max(1, round(cutout.width * k)), max(1, round(cutout.height * k)))
    c, m = cutout.resize(size, Image.LANCZOS), mask.resize(size, Image.LANCZOS)
    canvas.paste(c, (round(cx * S - size[0] / 2), round(0.5 * S - size[1] / 2)), m)
    return canvas


def main():
    OUT.mkdir(exist_ok=True)
    paths = image_paths("test")
    names = [concept_name(c) for c in load_metadata()["test_img_concepts"]]
    for concept in ("gopher", "rooster", "station_wagon", "bonnet"):
        im = Image.open(paths[names.index(concept)]).convert("RGB").resize((400, 400), Image.LANCZOS)
        im.save(OUT / f"{concept}.jpg", quality=90)
    img = Image.open(paths[names.index("banana")]).convert("RGB")
    scene = interpret(img)
    mask = scene["mask"]
    ys, xs = np.where(mask)
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    cutout, m = img.crop(box), Image.fromarray((mask * 255).astype(np.uint8)).crop(box)
    for label, cx in (("left", 0.2), ("centre", 0.5), ("right", 0.8)):
        paste_at(cutout, m, cx).save(OUT / f"banana_{label}.jpg", quality=92)
    print("saved", sorted(p.name for p in OUT.glob("*.jpg")))


if __name__ == "__main__":
    main()

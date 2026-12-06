"""slide_assets.py — extra pictures for the slides (made from the real pipeline pieces; no result changes).
Writes report/figures/dots_strip.png, candidates_strip.png, scene_house_crop.png, implant_football.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from src import phosphenes, simplify
from src.pipeline import prepare_image
from src.scene import interpret

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report/figures"


def strip(images, titles, name, h=3.2):
    fig, axes = plt.subplots(1, len(images), figsize=(h * len(images) * 0.95, h + 0.5))
    for ax, im, t in zip(axes, images, titles):
        ax.imshow(im); ax.set_title(t, fontsize=13, pad=6); ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT / name, dpi=110, facecolor="white"); plt.close(fig)


def main():
    img, _ = prepare_image(Image.open(ROOT / "examples/football.jpg"))
    sc = interpret(img)
    g = lambda n: phosphenes.render(simplify.equalise(simplify.pixelate(img, n), img), n)
    strip([img, g(16), g(32), g(64)], ["Photo", "16 x 16 electrodes", "32 x 32 electrodes", "64 x 64 electrodes"], "dots_strip.png")
    c = simplify.candidates(img, sc, 64)
    strip([img, c["Pixelated"], c["Scene, bg 60%"], c["Scene, bg 30%"]], ["Original", "Pixelated", "Scene, background 60%", "Scene, background 30%"], "candidates_strip.png")
    Image.fromarray(__import__("numpy").asarray(g(64))).save(OUT / "implant_football.png")
    im = Image.open(OUT / "scene_before_after.png"); w, h = im.size
    im.crop((0, 0, w, int(h * 0.255))).save(OUT / "scene_house_crop.png")
    print("ok")


if __name__ == "__main__":
    main()

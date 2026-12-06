"""
phosphene_figure.py — report/slides figure: the same real object at left / centre / right and what the simulated implant shows.

Columns: the picture | the recommended version (brain-guided, 32x32) | dots at 16x16 | dots at 32x32 | dots at 64x64.
Run:  python -m src.phosphene_figure   ->  results/phosphene_position_demo.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from src import config, phosphenes, pipeline
from src.scene import draw

EX = config.ROOT / "examples"


def main():
    rows = [("banana_left", "left"), ("banana_centre", "centre"), ("banana_right", "right")]
    fig, axes = plt.subplots(len(rows), 5, figsize=(15, 3.2 * len(rows)))
    for row, (name, side) in zip(axes, rows):
        img = Image.open(EX / f"{name}.jpg").convert("RGB")
        res32 = pipeline.analyse(img, "sub-01", 32)
        sc = res32["scene"]
        row[0].imshow(draw(res32["image"], sc))
        row[0].set_title(f"Picture: object on the {side}\n(scene step says '{sc['position']}')", fontsize=10)
        row[1].imshow(res32["methods"]["Brain-guided"]["image"])
        row[1].set_title(f"Recommended version\n({res32['recommended_style']}, 32x32)", fontsize=10)
        for ax, g in zip(row[2:], (16, 32, 64)):
            res = res32 if g == 32 else pipeline.analyse(img, "sub-01", g)
            ax.imshow(phosphenes.render(res["methods"]["Brain-guided"]["image"], g))
            # the judge may recommend a different style at each grid, which changes the relative brightness of the object
            ax.set_title(f"Implant view, {g}x{g} dots\n(recommended: {res['recommended_style']})", fontsize=10)
        for ax in row:
            ax.axis("off")
    fig.suptitle("Simulated implant view keeps the object's position (same real banana, three places)", fontsize=13)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "phosphene_position_demo.png", dpi=110)
    print("saved results/phosphene_position_demo.png")


if __name__ == "__main__":
    main()

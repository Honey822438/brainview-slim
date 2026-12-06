"""video_stills.py — still frames of the example clip for the report/slides: original, recommended dots, plain-pixelation dots.
(Made by the same video pipeline as the app's Video mode; not a screenshot.)  Usage: python -m src.video_stills"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import video

ROOT = Path(__file__).resolve().parents[1]


def main(grid: int = 32, subject: str = "sub-01", picks=(0, 4, 8, 12, 16, 19)):
    v = video.read_video((ROOT / "examples/banana_moving.mp4").read_bytes())
    r = video.process(v, subject, grid)
    fig, axes = plt.subplots(3, len(picks), figsize=(2.3 * len(picks), 2.3 * 3 + 0.4))
    rows = [("Original video", [v["frames"][i] for i in picks]), ("Implant view, recommended", [r["dots"][i] for i in picks]),
            ("Implant view, plain pixelation", [r["dots_pixelated"][i] for i in picks])]
    for ri, (name, ims) in enumerate(rows):
        for ci, (ax, im) in enumerate(zip(axes[ri], ims)):
            ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)
            if ri == 0: ax.set_title(f"{v['times'][picks[ci]]:.1f} s", fontsize=12)
            if ci == 0: ax.set_ylabel(name, fontsize=11)
            if ri == 1: ax.set_xlabel(r["style"][picks[ci]], fontsize=9, color="#555")
    fig.tight_layout(); fig.savefig(ROOT / "report/figures/video_stills.png", dpi=110, facecolor="white")
    print("saved; styles:", [r["style"][i] for i in picks], "| pct:", [round(r["pct"][i]) for i in picks], f"| {r['seconds']:.1f}s")


if __name__ == "__main__":
    main()

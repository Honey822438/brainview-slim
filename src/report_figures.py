"""
report_figures.py — two figures made only for the report and slides (nothing here changes any result):
  report/figures/pipeline_diagram.png   the pipeline (boxes and arrows)
  report/figures/example_output_<name>.png   real output of the app pipeline for one picture (NOT a screenshot of the app)
Usage: python -m src.report_figures
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report/figures"
BLUE, GREEN, ORANGE, GREY, DARK = "#257de0", "#008a17", "#e8710a", "#f2f4f7", "#1d2733"


def box(ax, x, y, w, h, title, sub, colour, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=colour, lw=2.2))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=11.5, fontweight="bold", color=DARK)
    ax.text(x + w / 2, y + h - 0.62, sub, ha="center", va="top", fontsize=8.8, color="#3a4654", linespacing=1.35)


def arrow(ax, p, q, colour=DARK, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=16, lw=1.8, color=colour, connectionstyle=f"arc3,rad={rad}", ls=ls))


def pipeline_diagram():
    fig, ax = plt.subplots(figsize=(13, 6.6))
    ax.set_xlim(0, 13); ax.set_ylim(-0.25, 6.6); ax.axis("off")
    # row 1: photo -> scene -> versions
    box(ax, 0.2, 4.3, 2.0, 1.9, "Photo", "any picture:\nupload or example", GREY and DARK, GREY)
    box(ax, 2.9, 4.3, 3.1, 1.9, "[A] Scene step", "Mask R-CNN (80 COCO types)\n+ OWLv2 (about 100 more names)\nall objects: name, outline,\nposition, size, confidence", BLUE)
    box(ax, 6.7, 4.3, 3.1, 1.9, "[B] Simplifier", "same electrode grid for all:\nPixelated, Edges, No background\n+ brain-guided candidates\n(Pixelated, Scene bg 60% / 30%)", BLUE)
    box(ax, 10.5, 4.3, 2.3, 1.9, "[D] Checks", "independent of the\nbrain model: is the object\nstill recognised?\nstill in place?", ORANGE)
    arrow(ax, (2.2, 5.25), (2.9, 5.25)); arrow(ax, (6.0, 5.25), (6.7, 5.25)); arrow(ax, (9.8, 5.25), (10.5, 5.25))
    # row 2: brain model + judge
    box(ax, 0.2, 1.5, 3.4, 2.1, "Image features", "3 pretrained networks\n(not trained by us):\nResNet50 (layers 1-4),\nCLIP ViT-B/32, DINOv2 ViT-B/14", GREEN)
    box(ax, 4.3, 1.5, 3.6, 2.1, "[C] OUR brain model", "regression: features -> predicted EEG\n17 electrodes x 100 time points\nRidge + 3 MLPs per feature set,\ntrained on THINGS-EEG2 (sighted people)", GREEN)
    box(ax, 8.6, 1.5, 4.2, 2.1, "Brain judge", "score = correlation between the predicted\nEEG of a version and of the original photo\n(picture-specific part, 250-500 ms)\nBrain-guided = best candidate by score", GREEN)
    arrow(ax, (3.6, 2.55), (4.3, 2.55)); arrow(ax, (7.9, 2.55), (8.6, 2.55))
    arrow(ax, (8.25, 4.3), (3.0, 3.6), rad=0.25, ls="--")           # versions -> features
    ax.text(5.1, 4.02, "photo + every version", fontsize=8.5, color="#3a4654", ha="center", rotation=-8)
    # row 3: output
    box(ax, 2.5, 0.0, 4.2, 1.05, "[E] Simulated implant view", "one soft dot per electrode (our own renderer)", ORANGE)
    box(ax, 7.4, 0.0, 5.4, 1.05, "Streamlit app: recommendation card", "version + 3 scores, predicted brain signal, implant view", ORANGE)
    arrow(ax, (10.7, 1.5), (10.1, 1.05)); arrow(ax, (7.4, 0.52), (6.7, 0.52))
    ax.text(0.2, 0.55, "EEG is from sighted\nvolunteers; the implant\nview is a simulation.", fontsize=8.6, color="#a33", va="center")
    fig.savefig(OUT / "pipeline_diagram.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def example_output(name: str, grid: int, subject: str = "sub-01"):
    import io
    from src import pipeline
    from src.scene import draw
    from src import phosphenes
    img_bytes = (ROOT / f"examples/{name}.jpg").read_bytes()
    res = pipeline.analyse(Image.open(io.BytesIO(img_bytes)), subject, grid)
    M = res["methods"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.2))
    axes[0, 0].imshow(draw(res["image"], res["scene"])); axes[0, 0].set_title("1  Scene: all objects found", fontsize=10.5)
    for ax, (n, label) in zip(axes[0, 1:], [("Pixelated", "Pixelated"), ("Edges", "Edges"), ("No background", "No background")]):
        m = M[n]
        ax.imshow(m["image"]); ax.set_title(f"{label}\nbrain similarity {m['judge_pct']:.0f}%", fontsize=10)
    bg = M["Brain-guided"]
    axes[1, 0].imshow(bg["image"]); axes[1, 0].set_title(f"Brain-guided ({bg['style']})\nbrain similarity {bg['judge_pct']:.0f}%", fontsize=10)
    axes[1, 1].imshow(phosphenes.render(bg["image"], grid)); axes[1, 1].set_title(f"5  Simulated implant view, {grid}x{grid} dots\n(of the recommended version)", fontsize=10)
    import numpy as np
    meta = pipeline.meta(); t = np.array(meta["times_ms"]); k = meta["ch_names"].index("Oz")
    ax = axes[1, 2]
    ax.plot(t, res["eeg_original"][k], color="#222", lw=2, label="original photo"); ax.plot(t, res["eeg_recommended"][k], color=BLUE, lw=2, label="recommended")
    ax.set_title("4  Predicted brain signal (Oz)", fontsize=10); ax.set_xlabel("ms after the picture appears", fontsize=8.5); ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    axes[1, 3].axis("off")
    objs = res["scene"]["objects"]
    txt = "Objects found:\n" + "\n".join(f"  {o['label']}{'?' if o['uncertain'] else ''}  {o['score']:.0%}  ({o['position']}, {o['size'].split(' ')[0]})" for o in objs[:9])
    if len(objs) > 9:
        txt += f"\n  ... and {len(objs) - 9} more"
    axes[1, 3].text(0, 1, txt, va="top", fontsize=9.5, family="DejaVu Sans")
    for a in (axes[0, 0], axes[0, 1], axes[0, 2], axes[0, 3], axes[1, 0], axes[1, 1]):
        a.axis("off")
    fig.suptitle(f"Real output of the pipeline for '{name.replace('_', ' ')}' ({subject}, {grid}x{grid} electrodes). A '?' = uncertain object (below 60%).", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / f"example_output_{name}.png", dpi=110, facecolor="white"); plt.close(fig)
    print(name, "saved; brain-guided picked:", bg["style"], f"| scores: " + ", ".join(f"{k} {M[k]['judge_pct']:.0f}%" for k in M))


if __name__ == "__main__":
    pipeline_diagram()
    for n in ("property", "football"):
        example_output(n, 64)

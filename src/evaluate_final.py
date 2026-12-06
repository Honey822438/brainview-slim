"""
evaluate_final.py — Step 5 figures and numbers, REMADE with the FINAL model (cache/final2/).

The first Step-5 figures (when_where_*, examples_*, model_comparison) were made with the first Ridge/MLP models.
This script rebuilds them for the final model and puts the first models next to it, so the report can show the progress.

It also re-checks the numbers: the final model's test metrics computed here must equal results/final_model_metrics.json
(a check that the saved model, the cached test features and the figures all agree).

Run:  python -m src.evaluate_final
Output: results/final_when_where_sub0X.png, final_examples_sub0X.png, final_model_comparison.png, final_step5_metrics.json
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.brain_model import BrainModel
from src.data import concept_name, load_metadata, load_subject
from src.evaluate import COLORS, NAMES, plot_examples, plot_when_where, pointwise_r, score
from src.features import load_features
from src.improve import load_feat
from src.models import predict_eeg

R = config.RESULTS_DIR


def plot_comparison(metrics: dict, ceilings: dict, out_file):
    """Bars per subject: top-1, top-5 identification and image-specific r as a % of the noise ceiling."""
    subjects, models = list(metrics), ["generic", "ridge", "mlp", "final"]
    panels = [("top1_accuracy", "Top-1 identification (%)", 100), ("top5_accuracy", "Top-5 identification (%)", 100),
              ("pct_ceiling", "Image-specific r, % of noise ceiling", 100)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for ax, (key, title, mult) in zip(axes, panels):
        x, w = np.arange(len(subjects)), 0.2
        for k, m in enumerate(models):
            vals = [mult * (metrics[s][m]["image_specific_r"] / ceilings[s] if key == "pct_ceiling" else metrics[s][m][key]) for s in subjects]
            bars = ax.bar(x + (k - 1.5) * w, vals, width=w, color=COLORS[m], label=NAMES[m])
            ax.bar_label(bars, fmt="%.0f" if key == "pct_ceiling" else "%.1f", fontsize=7.5, padding=2)
        if key != "pct_ceiling":
            chance = 100 * metrics[subjects[0]]["ridge"]["chance_" + key.split("_")[0]]
            ax.axhline(chance, color=COLORS["chance"], linestyle="--", label=f"Chance ({chance:.1f}%)")
        ax.set_xticks(x, subjects)
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Step 5 remade: first models vs the FINAL model on the 200 unseen test images")
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def main():
    bm = BrainModel()
    feats = {f: load_feat(f, "test") for f in bm.sets}              # cached test features, same recipe as the final run
    X_old = load_features("test")                                   # ResNet50 features of the first models
    concepts = [concept_name(c) for c in load_metadata()["test_img_concepts"]]
    saved = json.loads((R / "final_model_metrics.json").read_text())["test_metrics"]
    ceil_all = json.loads((R / "noise_ceiling.json").read_text())
    metrics, ceilings, check = {}, {}, {}
    for s in config.SUBJECTS:
        _, Y_train, ch_names, times = load_subject(s, "training")
        _, Y_test, _, _ = load_subject(s, "test")
        generic = Y_train.mean(0)
        preds = {"generic": np.tile(generic, (len(Y_test), 1)), "ridge": predict_eeg("ridge", s, X_old),
                 "mlp": predict_eeg("mlp", s, X_old), "final": bm.predict(feats, s)}
        metrics[s] = {m: score(p, Y_test, generic) for m, p in preds.items()}
        ceilings[s] = ceil_all[f"{s}_test"]["ceiling_image_specific_r"]
        diff = abs(metrics[s]["final"]["image_specific_r"] - saved[s]["image_specific_r"])
        check[s] = {"image_specific_r_here": metrics[s]["final"]["image_specific_r"], "saved": saved[s]["image_specific_r"], "difference": diff}
        print(f"{s}: " + " | ".join(f"{m} r_img {v['image_specific_r']:.3f} top1 {v['top1_accuracy']:.1%} top5 {v['top5_accuracy']:.1%}"
                                    for m, v in metrics[s].items()) + f" | check vs saved final metrics: diff {diff:.1e}")
        tag = s.replace("-", "")
        rs = {"ridge": pointwise_r(preds["ridge"], Y_test), "final": pointwise_r(preds["final"], Y_test)}
        plot_when_where(rs, ch_names, times, s, R / f"final_when_where_{tag}.png")
        plot_examples({"ridge": preds["ridge"], "final": preds["final"]}, Y_test, ch_names, times, concepts, s,
                      R / f"final_examples_{tag}.png", idx=(0, 4, 11))
        r_f = rs["final"].mean(0)
        print(f"   final model: accuracy peaks at {times[r_f.argmax()] * 1000:.0f} ms; best electrode (0-800 ms): "
              f"{ch_names[int(rs['final'][:, times >= 0].mean(1).argmax())]}")
    plot_comparison(metrics, ceilings, R / "final_model_comparison.png")
    (R / "final_step5_metrics.json").write_text(json.dumps({"metrics": metrics, "noise_ceiling_image_specific_r": ceilings, "check_vs_saved": check}, indent=2))
    print("saved results/final_when_where_*.png, final_examples_*.png, final_model_comparison.png, final_step5_metrics.json")


if __name__ == "__main__":
    main()

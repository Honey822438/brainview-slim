"""
evaluate.py — how we score a model that predicts brain signals.

Two metrics (both computed on the 200 test images, whose objects were never seen in training):

1. Mean Pearson correlation: for each image, how similar is the shape of the predicted
   1700-number signal to the real one? 1 = identical shape, 0 = unrelated.
2. Identification accuracy: take one predicted signal and compare it with ALL 200 real
   signals. If the most similar real signal belongs to the right image, that is a top-1 hit
   (top-5 = the right one is among the 5 most similar). Chance level = 1/200 = 0.5% (top-1),
   5/200 = 2.5% (top-5). This answers: "can you tell WHICH image was seen from the prediction?"

Important honesty check: every image causes roughly the SAME overall brain wave (a big
response ~100-200 ms after the image appears). So even a "model" that always predicts that
average wave gets a high correlation. We therefore also report:
   - the GENERIC baseline (always predict the average training wave), and
   - image-specific r: correlation after removing that average wave from both signals,
     i.e. how well the model predicts what is DIFFERENT about each image.

Run:  python -m src.evaluate      (after training Ridge and MLP for both subjects)
Output: results/metrics.json (updated) and figures in results/.
"""
import json

import numpy as np

from src import config

METRICS_FILE = config.RESULTS_DIR / "metrics.json"


def _zscore_rows(a: np.ndarray) -> np.ndarray:
    """Make every row mean 0, std 1. Then the dot product / length = Pearson correlation."""
    a = a - a.mean(axis=1, keepdims=True)
    return a / (a.std(axis=1, keepdims=True) + 1e-8)


def correlation_matrix(pred: np.ndarray, real: np.ndarray) -> np.ndarray:
    """C[i, j] = Pearson correlation between predicted signal i and real signal j."""
    return _zscore_rows(pred) @ _zscore_rows(real).T / pred.shape[1]


def score(pred: np.ndarray, real: np.ndarray, generic: np.ndarray | None = None) -> dict:
    """
    All metrics for predictions vs real EEG, both shaped (n_images, 1700).
    generic (1700,) = the average training wave; if given, image-specific r is added.
    """
    C = correlation_matrix(pred, real)
    per_image_r = np.diag(C)  # correlation of each image with ITS OWN real signal
    # rank of the correct image: how many real signals are MORE similar than the right one
    correct = per_image_r[:, None]
    rank = (C > correct).sum(axis=1)
    n = len(pred)
    return {
        "mean_pearson_r": float(per_image_r.mean()),
        "top1_accuracy": float((rank < 1).mean()),
        "top5_accuracy": float((rank < 5).mean()),
        "chance_top1": 1 / n,
        "chance_top5": 5 / n,
        "n_test_images": n,
    } | ({} if generic is None else {
        "image_specific_r": float(np.diag(correlation_matrix(pred - generic, real - generic)).mean())
    })


def save_metrics(subject: str, model_name: str, metrics: dict) -> None:
    """Add/replace one entry in results/metrics.json without deleting the others."""
    config.RESULTS_DIR.mkdir(exist_ok=True)
    all_metrics = json.loads(METRICS_FILE.read_text()) if METRICS_FILE.exists() else {}
    # update() keeps extra info already stored (e.g. alpha, epochs) and refreshes the scores
    all_metrics.setdefault(subject, {}).setdefault(model_name, {}).update(metrics)
    METRICS_FILE.write_text(json.dumps(all_metrics, indent=2))


# ----------------------------------------------------------------------------------------
# Full evaluation (Step 5)
# ----------------------------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Fixed colours so the same model always has the same colour in every figure.
COLORS = {"real": "#222222", "ridge": "#257de0", "mlp": "#f47230", "generic": "#00b894", "chance": "#9c9c9c", "final": "#008a17"}
NAMES = {"ridge": "Ridge (baseline)", "mlp": "MLP (neural network)", "generic": "Generic wave", "chance": "Chance",
         "final": "Final model (ensemble)"}


def pointwise_r(pred: np.ndarray, real: np.ndarray) -> np.ndarray:
    """
    For every electrode and time point: correlation ACROSS the 200 test images between
    predicted and real values. High = the model knows which images make that point go up
    or down. Returns (17, 100). Uses only image-to-image differences, so the shared
    average wave cannot inflate it.
    """
    p = (pred - pred.mean(0)) / (pred.std(0) + 1e-8)
    r = (real - real.mean(0)) / (real.std(0) + 1e-8)
    return (p * r).mean(0).reshape(config.N_CHANNELS, config.N_TIMES)


def plot_when_where(rs: dict, ch_names, times, subject, out_file):
    """Left: accuracy over time (mean of all electrodes). Right: accuracy per electrode (0-800 ms)."""
    t_ms = times * 1000
    after = times >= 0
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [3, 2]})
    for name, r in rs.items():
        a1.plot(t_ms, r.mean(0), color=COLORS[name], linewidth=2, label=NAMES[name])
    a1.axvline(0, color="#9c9c9c", linestyle="--", linewidth=1)
    a1.axhline(0, color="#9c9c9c", linewidth=0.8)
    a1.set_xlabel("Time after image onset (ms)")
    a1.set_ylabel("Correlation across test images")
    a1.set_title("WHEN the model is accurate")
    a1.legend(frameon=False)
    x = np.arange(len(ch_names))
    w = 0.4
    for k, (name, r) in enumerate(rs.items()):
        a2.bar(x + (k - 0.5) * w, r[:, after].mean(1), width=w, color=COLORS[name], label=NAMES[name])
    a2.set_xticks(x, ch_names, rotation=60, fontsize=8)
    a2.set_ylabel("Mean correlation (0-800 ms)")
    a2.set_title("WHERE (which electrode)")
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{subject}: per-time-point and per-electrode accuracy on 200 unseen test images")
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def plot_examples(preds: dict, real, ch_names, times, concepts, subject, out_file, idx=(0, 1, 2)):
    """Predicted vs real signal for 3 test images, at electrode Oz (centre of the visual cortex)."""
    ch = ch_names.index("Oz")
    t_ms = times * 1000
    fig, axes = plt.subplots(1, len(idx), figsize=(5 * len(idx), 3.6), sharey=True)
    for ax, i in zip(axes, idx):
        ax.plot(t_ms, real[i].reshape(17, 100)[ch], color=COLORS["real"], linewidth=2, label="Real EEG")
        for name, p in preds.items():
            ax.plot(t_ms, p[i].reshape(17, 100)[ch], color=COLORS[name], linewidth=2, label=NAMES[name])
        ax.axvline(0, color="#9c9c9c", linestyle="--", linewidth=1)
        ax.set_title(concepts[i])
        ax.set_xlabel("Time after image onset (ms)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("EEG at Oz")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{subject}: predicted vs real brain signal for 3 unseen test images")
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def plot_comparison(all_metrics: dict, out_file):
    """Bar chart: top-1 / top-5 identification for each model and subject, plus chance."""
    subjects = list(all_metrics)
    models = ["generic", "ridge", "mlp"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, key, chance_key in zip(axes, ["top1_accuracy", "top5_accuracy"], ["chance_top1", "chance_top5"]):
        x = np.arange(len(subjects))
        w = 0.25
        for k, m in enumerate(models):
            vals = [100 * all_metrics[s][m][key] for s in subjects]
            bars = ax.bar(x + (k - 1) * w, vals, width=w, color=COLORS[m], label=NAMES[m])
            ax.bar_label(bars, fmt="%.1f%%", fontsize=8)
        chance = 100 * all_metrics[subjects[0]]["ridge"][chance_key]
        ax.axhline(chance, color=COLORS["chance"], linestyle="--", label=f"Chance ({chance:.1f}%)")
        ax.set_xticks(x, subjects)
        ax.set_title("Top-1 identification" if key == "top1_accuracy" else "Top-5 identification")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Accuracy on 200 test images (%)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def main():
    # Imports here (not at the top) so the app can import score() without loading training code.
    from src.data import concept_name, load_metadata, load_subject
    from src.features import load_features
    from src.models import predict_eeg

    X_test = load_features("test")
    concepts = [concept_name(c) for c in load_metadata()["test_img_concepts"]]
    subjects = [s for s in config.SUBJECTS
                if (config.CACHE_DIR / f"mlp_{s.replace('-', '')}.pt").exists()]
    summary = {}
    for subject in subjects:
        tag = subject.replace("-", "")
        _, Y_train, ch_names, times = load_subject(subject, "training")
        _, Y_test, _, _ = load_subject(subject, "test")
        generic = Y_train.mean(0)  # the average brain wave over all 16,540 training images

        preds = {m: predict_eeg(m, subject, X_test) for m in ["ridge", "mlp"]}
        preds_all = preds | {"generic": np.tile(generic, (len(Y_test), 1))}
        summary[subject] = {}
        print(f"[{subject}]  {'model':<9} {'mean r':>7} {'img-spec r':>10} {'top-1':>7} {'top-5':>7}")
        for name, p in preds_all.items():
            m = score(p, Y_test, generic)
            save_metrics(subject, name, m)
            summary[subject][name] = m
            print(f"           {name:<9} {m['mean_pearson_r']:7.3f} {m['image_specific_r']:10.3f} "
                  f"{m['top1_accuracy']:7.1%} {m['top5_accuracy']:7.1%}")

        rs = {m: pointwise_r(p, Y_test) for m, p in preds.items()}
        peak = {m: float(times[r.mean(0).argmax()] * 1000) for m, r in rs.items()}
        best_ch = {m: ch_names[int(r[:, times >= 0].mean(1).argmax())] for m, r in rs.items()}
        print(f"           peak accuracy time (ms): {peak}; best electrode: {best_ch}")
        for m in rs:
            save_metrics(subject, m, {"peak_time_ms": peak[m], "best_electrode": best_ch[m]})

        plot_when_where(rs, ch_names, times, subject, config.RESULTS_DIR / f"when_where_{tag}.png")
        plot_examples(preds, Y_test, ch_names, times, concepts, subject,
                      config.RESULTS_DIR / f"examples_{tag}.png")

    plot_comparison(summary, config.RESULTS_DIR / "model_comparison.png")
    print("saved figures: when_where_*.png, examples_*.png, model_comparison.png")


if __name__ == "__main__":
    main()

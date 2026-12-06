"""
judge.py — Step 7b: score simplified versions with our trained brain-response model.

    score(version) = Pearson correlation between
                     predicted EEG of the version and predicted EEG of the original photo

Two choices that make the score meaningful (both checked numerically by `python -m src.judge`):

1. The average brain wave is removed first. Every image evokes roughly the same big wave, so
   comparing raw predictions gives ~99% for ANY picture. After subtracting the person's
   average wave, only the image-specific part is compared: "does this version make the brain
   respond like the original does?"
2. Only 50-300 ms after the image appears is compared. That is where the visual response is
   strongest (our model's accuracy peaks at 110-130 ms), the later part is weaker and noisier.

The percentage shown in the app is max(correlation, 0) x 100.

Run:  python -m src.judge   -> prints a sanity check and saves results/step7_examples.png
"""
from functools import lru_cache

import numpy as np

from src import config, simplify

WINDOW_MS = (50, 300)


@lru_cache(maxsize=1)
def brain_model():
    from src.brain_model import BrainModel  # heavy to load: build it only once
    return BrainModel()


def _window(times_ms=np.arange(-200, 800, 10)):
    return (times_ms >= WINDOW_MS[0]) & (times_ms <= WINDOW_MS[1])


def generic_wave(subject: str) -> np.ndarray:
    """This person's average wave over all training images, shape (17, 100). Typical viewer: the mean of both volunteers' waves."""
    bm = brain_model()
    if subject == config.TYPICAL:
        return np.mean([generic_wave(s) for s in bm.subjects], axis=0)
    return bm.ridge[bm.sets[0]][3][subject].reshape(config.N_CHANNELS, config.N_TIMES)


def predict(images, subject: str) -> np.ndarray:
    """Predicted EEG for a list of PIL images, shape (n, 17, 100)."""
    return brain_model().predict_images(images, subject).reshape(-1, config.N_CHANNELS, config.N_TIMES)


def _specific(eeg: np.ndarray, subject: str, remove_average=True, window=True) -> np.ndarray:
    """Flatten the part of the signal that is compared."""
    x = eeg - generic_wave(subject) if remove_average else eeg
    return (x[..., _window()] if window else x).reshape(len(x), -1)


def correlate(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation of every row of a with the single row b."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean()
    return (a @ b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b) + 1e-12)


def scores_from_eeg(eeg: np.ndarray, subject: str, remove_average=True, window=True) -> np.ndarray:
    """Judge scores from predicted EEG (n+1, 17, 100): row 0 = original photo, rows 1.. = versions."""
    flat = _specific(eeg, subject, remove_average, window)
    return correlate(flat[1:], flat[0])


def score_versions(original, versions: dict, subject: str, remove_average=True, window=True):
    """
    Judge scores of named versions against the original photo.
    Returns (scores {name: r}, eeg {name: (17, 100)}, original_eeg (17, 100)).
    """
    names = list(versions)
    eeg = predict([original] + [versions[n] for n in names], subject)
    r = scores_from_eeg(eeg, subject, remove_average, window)
    return dict(zip(names, map(float, r))), dict(zip(names, eeg[1:])), eeg[0]


def brain_guided(original, scene: dict, subject: str, grid: int = simplify.DEFAULT_GRID):
    """
    OUR METHOD: score every candidate (all at the same electrode grid), return the best one.
    Returns (best_name, best_image, scores {name: r} for all candidates).
    """
    cands = simplify.candidates(original, scene, grid)
    scores, _, _ = score_versions(original, cands, subject)
    best = max(scores, key=scores.get)
    return best, cands[best], scores


def percent(r: float) -> int:
    return int(round(100 * max(r, 0.0)))


# ---------------------------------------------------------------------------------------
# Sanity check + example figure
# ---------------------------------------------------------------------------------------
def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from src.data import concept_name, image_paths, load_metadata
    from src.scene import interpret

    subject = "sub-01"
    paths = image_paths("test")
    concepts = [concept_name(c) for c in load_metadata()["test_img_concepts"]]

    # --- Check 1: why we remove the average wave and use a window --------------------------
    imgs = [Image.open(p).convert("RGB") for p in paths[:30]]
    eeg = predict(imgs, subject)
    print("Check 1: judge score between two DIFFERENT images (should be low if the judge is meaningful)")
    for label, rm, win in [("raw signals, all times      ", False, False),
                           ("average wave removed        ", True, False),
                           ("removed + 50-300 ms (used)  ", True, True)]:
        flat = _specific(eeg, subject, rm, win)
        c = np.corrcoef(flat)
        diff = c[~np.eye(len(c), dtype=bool)]
        print(f"  {label}: different images r = {diff.mean():+.3f} (min {diff.min():+.2f}, max {diff.max():+.2f})")

    # --- Check 2: spread of the 12 candidate scores on a few images ----------------------
    rows = []
    idx = [0, 4, 11, 13, 20, 33]
    fig, axes = plt.subplots(len(idx), 5, figsize=(13, 2.7 * len(idx)))
    for row, i in zip(axes, idx):
        img = imgs[i] if i < len(imgs) else Image.open(paths[i]).convert("RGB")
        scene = interpret(img)
        base = simplify.baselines(img, scene, simplify.DEFAULT_GRID)
        b_scores, _, _ = score_versions(img, base, subject)
        best, best_img, c_scores = brain_guided(img, scene, subject)
        print(f"\n{concepts[i]} (object: {scene['label']}, ImageNet: {scene['imagenet'][0][0]})")
        print("  baselines:", {k: round(v, 2) for k, v in b_scores.items()})
        ranked = sorted(c_scores.items(), key=lambda kv: -kv[1])
        print("  candidates best->worst:", ", ".join(f"{k} {v:+.2f}" for k, v in ranked))
        shown = [("Original", img, None)] + [(k, v, b_scores[k]) for k, v in base.items()] \
                + [(f"Brain-guided\n({best})", best_img, c_scores[best])]
        for ax, (name, im, r) in zip(row, shown):
            ax.imshow(im)
            ax.set_title(name if r is None else f"{name}: {percent(r)}%", fontsize=8)
            ax.axis("off")
        rows.append((concepts[i], b_scores, c_scores))
    fig.suptitle(f"Step 7 examples: judge score = brain similarity to the original ({subject})")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "step7_examples.png", dpi=120)
    print("\nsaved results/step7_examples.png")


if __name__ == "__main__":
    main()

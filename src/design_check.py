"""
design_check.py — the design-time checks behind the Step 7 choices (for the report).

Uses 60 images from HELD-OUT VALIDATION CONCEPTS (first image of 60 concepts), never the 200 test
images, so the Step 8 comparison on the test set stays untouched.
(Caveat: the Ridge part of the brain model was refitted on all training images, validation ones
 included, so the original's predicted EEG is slightly better than for a brand-new image.
 This does not matter for design choices, which only compare versions of the same image.)

Two versions of this check exist:
    v1 (results/step7_design_check.json)    : 11 candidates, no brightness/contrast equalisation.
    v2 (results/step7_design_check_v2.json) : THIS script. Every version is equalised to the original's
                                              brightness/contrast, and plain pixelation is a candidate.

Reported per setting (grid 32 and 64, smooth up-scaling):
    judge r      : brain similarity to the original (judge.py)
    recognise    : overlap of the ImageNet top-5 of the version with that of the original (independent
                   of the EEG model)
    BG - Pixel.  : paired difference "brain-guided minus pixelated" in recognition, with a 95%
                   bootstrap interval. If the interval contains 0, the two are not distinguishable.

Run:  python -m src.design_check
"""
import json

import numpy as np
import torch
from PIL import Image

from src import config, judge, simplify
from src.data import concept_val_split, image_paths, load_metadata
from src.scene import DEVICE, classifier, interpret

N_IMAGES = 60
GRIDS = (32, 64)
V1_FILE = config.RESULTS_DIR / "step7_design_check.json"
V2_FILE = config.RESULTS_DIR / "step7_design_check_v2.json"


def design_images():
    _, va = concept_val_split()
    concepts = np.asarray(load_metadata()["train_img_concepts"])
    seen, idx = set(), []
    for i in va:
        if concepts[i] not in seen:
            seen.add(concepts[i])
            idx.append(i)
        if len(idx) == N_IMAGES:
            break
    paths = image_paths("training")
    return [Image.open(paths[i]).convert("RGB") for i in idx]


def bootstrap_ci(x: np.ndarray, n: int = 5000, seed: int = config.SEED):
    """95% interval for the mean of x (resampling the images with replacement)."""
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return [round(float(v), 4) for v in np.percentile(means, [2.5, 97.5])]


def main():
    subject = "sub-01"
    model, tf, _ = classifier()
    imgs = design_images()
    scenes = [interpret(im) for im in imgs]
    with torch.no_grad():
        top5 = [model(tf(im).unsqueeze(0).to(DEVICE)).topk(5, 1).indices[0].cpu().numpy() for im in imgs]

    @torch.no_grad()
    def overlap(versions, ref):
        top = model(torch.stack([tf(v) for v in versions]).to(DEVICE)).topk(5, 1).indices.cpu().numpy()
        return np.array([len(set(t) & set(ref)) / 5 for t in top])

    old = json.loads(V1_FILE.read_text())["settings"] if V1_FILE.exists() else {}
    out = {"n_images": len(imgs), "subject": subject, "settings": {}}
    for grid in GRIDS:
        R, C, std_ratio, names = [], [], [], None
        for im, sc, ref in zip(imgs, scenes, top5):
            vers = simplify.baselines(im, sc, grid) | simplify.candidates(im, sc, grid)
            names = list(vers)  # Pixelated, Edges, No background, then the other 11 candidates
            r, _, _ = judge.score_versions(im, vers, subject)
            R.append([r[k] for k in names])
            C.append(overlap([vers[k] for k in names], ref))
            o = np.asarray(im.convert("L"), dtype=float)
            std_ratio.append(np.mean([np.asarray(v.convert("L"), dtype=float).std() / o.std() for v in vers.values()]))
        R, C = np.array(R), np.array(C)
        cand = [0] + list(range(3, len(names)))  # candidates = Pixelated + the 11 styles
        pick = R[:, cand].argmax(1)
        bg_rec = np.array([C[i, cand[pick[i]]] for i in range(len(R))])
        diff = bg_rec - C[:, 0]
        rand = C[:, cand].mean(1)
        res = {"judge_r": dict(zip(names, R.mean(0).round(4).tolist())),
               "recognise": dict(zip(names, C.mean(0).round(4).tolist())),
               "brain_guided_judge_r": round(float(R[:, cand].max(1).mean()), 4),
               "brain_guided_recognise": round(float(bg_rec.mean()), 4),
               "random_candidate_recognise": round(float(rand.mean()), 4),
               "brain_guided_minus_pixelated_recognise": {"mean": round(float(diff.mean()), 4), "ci95": bootstrap_ci(diff)},
               "brain_guided_minus_random_recognise": {"mean": round(float((bg_rec - rand).mean()), 4),
                                                        "ci95": bootstrap_ci(bg_rec - rand)},
               "images_where_judge_picks_pixelated": int((pick == 0).sum()),
               "judge_pick_counts": {names[cand[j]]: int((pick == j).sum()) for j in range(len(cand))},
               "mean_std_ratio_vs_original": round(float(np.mean(std_ratio)), 3)}
        out["settings"][f"smooth, grid {grid}"] = res
        o = old.get(f"smooth, grid {grid}", {})
        print(f"\n=== grid {grid}x{grid}, {len(imgs)} validation images ===")
        print(f"  contrast check: mean spread of versions / spread of original = {res['mean_std_ratio_vs_original']}")
        print(f"  {'':<26} {'judge r':>8} {'recognition':>12}")
        print(f"  {'Pixelated':<26} {res['judge_r']['Pixelated']:+8.3f} {res['recognise']['Pixelated']:12.3f}")
        if o:
            print(f"  {'Brain-guided, OLD (v1)':<26} {o['brain_guided_judge_r']:+8.3f} {o['brain_guided_recognise']:12.3f}")
        print(f"  {'Brain-guided, NEW (v2)':<26} {res['brain_guided_judge_r']:+8.3f} {res['brain_guided_recognise']:12.3f}")
        print(f"  {'Random candidate (v2)':<26} {'':>8} {res['random_candidate_recognise']:12.3f}")
        d, dr = res["brain_guided_minus_pixelated_recognise"], res["brain_guided_minus_random_recognise"]
        print(f"  brain-guided minus pixelated: {d['mean']:+.3f}  95% interval {d['ci95']}")
        print(f"  brain-guided minus random   : {dr['mean']:+.3f}  95% interval {dr['ci95']}")
        print("  judge's picks:", ", ".join(f"{k} {v}" for k, v in sorted(res["judge_pick_counts"].items(), key=lambda kv: -kv[1]) if v))
    V2_FILE.write_text(json.dumps(out, indent=2))
    print(f"\nsaved {V2_FILE.name}")


if __name__ == "__main__":
    main()

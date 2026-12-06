"""
app_prep.py — one-time preparation of the small files the app needs (run it once, with the raw data present).

Writes cache/app/:
    judge_final_config.json : copy of the frozen judge configuration (the app reads it from cache/)
    meta.json               : electrode names and time axis of the predicted EEG
    judge_null.json         : for every subject and electrode grid, the distribution of judge scores of UNRELATED pictures
                              (a version of picture B against the original of picture A). The median is the "0% similarity" level
                              of the percentage shown in the app.
Run:  python -m src.app_prep
      python -m src.app_prep --typical-only   (adds only the "typical viewer" entries; existing numbers stay as they are)
"""
import json
import shutil
import sys

import numpy as np
from PIL import Image

from src import config, judge, judge_lab, simplify
from src.data import image_paths, load_subject
from src.pipeline import APP_DIR
from src.scene import interpret

GRIDS = (16, 24, 32, 48, 64)
N_IMAGES = 100          # validation pictures (one per concept) used to measure the score scale
PAIRS_PER_IMAGE = 20    # unrelated partners per picture


def main(typical_only: bool = False):
    APP_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(judge_lab.FINAL_CFG.read_text())
    if not typical_only:
        shutil.copy(judge_lab.FINAL_CFG, APP_DIR / "judge_final_config.json")
        _, _, ch_names, times = load_subject("sub-01", "test")
        (APP_DIR / "meta.json").write_text(json.dumps({"ch_names": ch_names, "times_ms": (times * 1000).round().astype(int).tolist()}))

    items, seen = [], set()
    for it in judge_lab.design_set():          # validation concepts only, never the test images
        if it["concept"] not in seen:
            seen.add(it["concept"]); items.append(it)
        if len(items) == N_IMAGES:
            break
    paths = image_paths("training")
    bm, w = judge.brain_model(), judge_lab.window_weights(*cfg["scoring"]["window_ms"])
    subjects = (config.TYPICAL,) if typical_only else ("sub-01", "sub-02", config.TYPICAL)
    shown = ["Pixelated", "Edges", "No background"] + [n for n in cfg["candidates"] if n != "Pixelated"]
    # E[(subject, grid)][predictor] = (originals (N,17,100), versions (N, len(shown), 17,100))
    store = {(s, g): {p: ([], []) for p in cfg["predictors"]} for s in subjects for g in GRIDS}
    for k, it in enumerate(items):
        img = Image.open(paths[it["index"]]).convert("RGB")
        scene = interpret(img)
        for g in GRIDS:
            vers = simplify.baselines(img, scene, g) | simplify.candidates(img, scene, g)
            feats = bm.features([img] + [vers[n] for n in shown])
            for s in subjects:
                E = judge_lab.predict_specific(bm, feats, s, wanted=cfg["predictors"])
                for p in cfg["predictors"]:
                    store[(s, g)][p][0].append(E[p][0]); store[(s, g)][p][1].append(E[p][1:])
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(items)} pictures", flush=True)

    # same seed and same pairs as for the volunteers (the random draws do not depend on the subjects)
    rng = np.random.default_rng(config.SEED)
    out, n = (json.loads((APP_DIR / "judge_null.json").read_text()) if typical_only else {}), len(items)
    i_idx = np.repeat(np.arange(n), PAIRS_PER_IMAGE * len(shown))
    j_idx = (i_idx + rng.integers(1, n, size=len(i_idx))) % n          # a different picture (never the same one)
    v_idx = rng.integers(0, len(shown), size=len(i_idx))
    for (s, g), d in store.items():
        def scores(i, j, v):
            return np.mean([judge_lab.weighted_corr(np.stack([np.array(d[p][0])[i], np.array(d[p][1])[j, v]], axis=1), w)[:, 0]
                            for p in cfg["predictors"]], axis=0)
        null = scores(i_idx, j_idx, v_idx)
        matched = scores(np.repeat(np.arange(n), len(shown)), np.repeat(np.arange(n), len(shown)), np.tile(np.arange(len(shown)), n))
        out[f"{s}_{g}"] = {"median": float(np.median(null)), "mean": float(null.mean()), "std": float(null.std()),
                           "p95": float(np.percentile(null, 95)), "matched_mean": float(matched.mean())}
        print(f"  {s} {g:>2}x{g:<2}: unrelated pictures median {out[f'{s}_{g}']['median']:+.3f} (std {null.std():.2f}, 95th pct {out[f'{s}_{g}']['p95']:+.2f})"
              f" | same picture, any version: mean {matched.mean():+.3f}")
    (APP_DIR / "judge_null.json").write_text(json.dumps(out, indent=2))
    print("saved cache/app/")


if __name__ == "__main__":
    main(typical_only="--typical-only" in sys.argv)

"""
judge_lab.py — tuning the brain judge on VALIDATION images only (Thu 3 Dec deadline: 2 pm).

Goal: make the brain-guided method pick versions that stay recognisable, WITHOUT ever putting the
recognition classifier inside the judge. The judge only ever uses predicted EEG.

How the classifier is (and is not) used
    * Inside the judge at run time: NEVER.
    * As a model-selection signal on validation images (design time): YES, that is how we decide which
      judge setting is better. Consequence: our choices are shaped by that classifier's taste (ResNet50).
      Two safeguards: (1) a CONFIRM set of fresh validation concepts that is not used for any choice,
      (2) on the final test run a second, different classifier (ConvNeXt) that is never used in tuning.

Design data (all from the held-out VALIDATION concepts, never the 200 test images)
    165 concepts x 2 images.  TUNE   = the 60 concepts used in earlier design checks + 40 more (100 concepts)
                              CONFIRM = the 65 remaining concepts, never used for any decision before.
    Everything is evaluated at 32x32 and 64x64 electrodes; the criterion is the mean over both grids.

Pre-registered decision rules (written before the results were seen)
    R1  Pick the setting with the highest mean recognition of the brain-guided choice on TUNE.
        Change the current default only if it wins by at least MARGIN = 0.005 (otherwise keep the default).
    R2  Items run in this order and each uses the winners of the earlier ones:
        1 time window -> 2 reliability weights -> 3 feature-level judge -> 4 candidate pruning.
    R3  Candidate pruning (item 4): remove a candidate if the judge picks it in >= 5% of TUNE cases AND its own mean
        recognition is below the average over all 12 candidates. Pixelated is never removed.
    R4  Confidence intervals: 95% bootstrap over CONCEPTS (the 2 images of a concept are not independent).
    R3 turned out to remove NOTHING (the 12-candidate average is dragged down by candidates the judge never picks).
    Added afterwards and labelled EXPLORATORY (variants defined after seeing per-candidate recognition, but the
    decision rule below was fixed BEFORE their results were computed):
    R5  Compare 4 candidate sets V0-V3. Adopt the set with the best TUNE recognition only if it beats V0 (all 12) by
        >= MARGIN on TUNE AND does not lose to V0 on CONFIRM; otherwise keep V0.
    Warning (also for the report): pruning candidates by the classifier's recognition is tuning towards that classifier.
    Pushed to the end (only Pixelated left) brain-guided simply becomes Pixelated and the judge no longer matters.

Commands:  python -m src.judge_lab ridge      train the two Ridge-only judges (texture / meaning)
           python -m src.judge_lab cache      compute predictions + recognition for all design images (~10 min)
           python -m src.judge_lab analyze    the four tables, the final choice -> results/judge_tuning.json,
                                              results/judge_final_config.json
"""
import argparse
import collections
import json
import pickle

import numpy as np
from PIL import Image

from src import config, judge, simplify
from src.data import concept_val_split, image_paths, load_metadata

LAB_DIR = config.CACHE_DIR / "judge_lab"
TUNING_FILE = config.RESULTS_DIR / "judge_tuning.json"
FINAL_CFG = config.RESULTS_DIR / "judge_final_config.json"
SUBJECT = "sub-01"                 # tuning is done with this person's judge; sub-02 replicates at test time
GRIDS = (32, 64)
N_PER_CONCEPT = 2
TIMES_MS = np.arange(-200, 800, 10)
PREDICTORS = ("full", "mix", "clip", "dino", "ridge_resnet", "ridge_clip")
CAND = [0] + list(range(3, 14))    # positions of the 12 candidates among the 14 version names
MARGIN = 0.005
DEFAULT_WINDOW = (50, 300)
WINDOWS = [(50, 300), (0, 200), (100, 250), (150, 300), (150, 400), (200, 400), (150, 500), (250, 500),
           (50, 500), (0, 790)]
EXPLAIN = {
    "full": "final model (3 feature sets stitched by time window)",
    "mix": "ResNet-multi + CLIP features together",
    "clip": "CLIP only (object meaning)",
    "dino": "DINOv2 only (visual structure)",
    "ridge_resnet": "ResNet multi-layer only, Ridge (texture / early)",
    "ridge_clip": "CLIP only, Ridge (meaning)",
}


# =========================================================================================
# Predictors (what the judge compares). All return the IMAGE-SPECIFIC part (average wave removed).
# =========================================================================================
_RIDGE = {}


def ridge_specific(name: str, block: np.ndarray) -> np.ndarray:
    """Ridge-only judge: (features - mean)/std @ W, i.e. the image-dependent part of the prediction."""
    if name not in _RIDGE:
        _RIDGE[name] = np.load(LAB_DIR / f"ridge_{name}.npz")
    r = _RIDGE[name]
    return (((block - r["mx"]) / r["sx"]) @ r["W"]).reshape(-1, config.N_CHANNELS, config.N_TIMES)


def predict_specific(bm, feats: dict, subject: str, wanted=PREDICTORS) -> dict:
    """{predictor name: (n, 17, 100)} image-specific predicted EEG for a batch of images.
    `wanted` limits the work to the predictors that are needed (the app only needs 'clip' and 'dino')."""
    wave = judge.generic_wave(subject)
    sets = bm.predict_sets(feats, subject)
    makers = {"full": lambda: bm.stitch(sets) - wave,
              "mix": lambda: sets["resnet_multi+clip_b32"] - wave,
              "clip": lambda: sets["clip_b32"] - wave,
              "dino": lambda: sets["dinov2_b14"] - wave,
              # ResNet part = first 2048 columns of the combined feature set
              "ridge_resnet": lambda: ridge_specific("resnet_multi", feats["resnet_multi+clip_b32"][:, :2048]),
              "ridge_clip": lambda: ridge_specific("clip_b32", feats["clip_b32"])}
    return {p: makers[p]() for p in wanted}


def train_ridge_judges():
    """Two Ridge models trained exactly alike (6 people averaged, alpha chosen on validation), one per feature type."""
    from src.improve import ALPHAS, RidgePath, load_feat, mean_isr, own_offset, subject_data
    subs = [f"sub-0{i}" for i in range(1, 7)]
    Ys = {s: subject_data(s)[0] for s in subs}
    _, tr, va, _ = subject_data(subs[0])
    Yavg = np.mean([Ys[s] for s in subs], axis=0)
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("resnet_multi", "clip_b32"):
        X = load_feat(name)
        path = RidgePath().fit(X[tr], Yavg[tr])
        alpha = float(max(ALPHAS, key=lambda a: mean_isr(
            {s: own_offset(path.predict(X[va], a), Yavg[tr], Ys[s][tr]) for s in config.SUBJECTS})))
        full = RidgePath().fit(X, Yavg)  # refit on all training images, like the final model
        np.savez(LAB_DIR / f"ridge_{name}.npz", mx=full.mx, sx=full.sx, W=full.weights(alpha).astype(np.float32))
        print(f"  Ridge judge on {name}: alpha {alpha:g}")


# =========================================================================================
# Scoring rules
# =========================================================================================
def window_weights(lo: int, hi: int) -> np.ndarray:
    m = (TIMES_MS >= lo) & (TIMES_MS <= hi)
    return np.broadcast_to(m, (config.N_CHANNELS, config.N_TIMES)).astype(float)


def reliability(subject: str) -> np.ndarray:
    """
    (17, 100) how well the final model predicts each electrode/time point on VALIDATION images:
    correlation across images between predicted and real EEG. Uses predictions of models trained WITHOUT those
    images (cached in cache/improve_preds) and never the test set.
    """
    from src import improve2 as i2
    from src.evaluate import pointwise_r
    from src.improve import subject_data
    st = i2.load2()
    preds = {f: {subject: {"ensemble": np.load(i2.PRED_DIR / f"{i2.pkey(f, st['train_subjects'], st['seeds'], subject, 'ensemble')}.npy")}}
             for f in dict.fromkeys(st["windows"])}
    stitched = i2.combine(preds, st["windows"], subject)
    Y, _, va, _ = subject_data(subject)
    return pointwise_r(stitched, Y[va])


def weights_from_r(r: np.ndarray, kind: str) -> np.ndarray:
    pos = np.clip(r, 0, None)
    return {"r+": pos, "r+^2": pos ** 2,
            "top25%": (r >= np.percentile(r, 75)).astype(float),
            "top50%": (r >= np.percentile(r, 50)).astype(float)}[kind]


def weighted_corr(E: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Weighted Pearson correlation of every version with the original.
    E (..., n+1, 17, 100): row 0 = original, rows 1.. = versions. w (17, 100) >= 0. Returns (..., n).
    """
    wf = w.reshape(-1)
    keep = wf > 0
    a = E.reshape(*E.shape[:-2], -1)[..., keep].astype(np.float64)
    wn = wf[keep] / wf[keep].sum()
    a = a - (a * wn).sum(-1, keepdims=True)
    cov = (a[..., 1:, :] * a[..., :1, :] * wn).sum(-1)
    var = (a * a * wn).sum(-1)
    return cov / np.sqrt(var[..., 1:] * var[..., :1] + 1e-24)


def make_scorer(cfg: dict, subject: str):
    """The final judge as a function: {predictor: (n+1, 17, 100)} -> scores (n,)."""
    sc = cfg["scoring"]
    w = window_weights(*sc["window_ms"]) if sc["type"] == "window" else weights_from_r(reliability(subject), sc["kind"])
    return lambda E: np.mean([weighted_corr(E[p], w) for p in cfg["predictors"]], axis=0)


# =========================================================================================
# Design set and cache
# =========================================================================================
def design_set() -> list:
    _, va = concept_val_split()
    concepts = np.asarray(load_metadata()["train_img_concepts"])
    order, per = [], {}
    for i in va:
        c = str(concepts[i])
        if c not in per:
            per[c], order = [], order + [c]
        per[c].append(int(i))
    old60, fresh = order[:60], order[60:]  # the first 60 concepts were already used by earlier design checks
    extra = set(np.random.default_rng(config.SEED).choice(np.array(fresh), 40, replace=False).tolist())
    tune = old60 + [c for c in fresh if c in extra]
    confirm = [c for c in fresh if c not in extra]
    return [{"split": sp, "concept": c, "index": i} for sp, cs in (("tune", tune), ("confirm", confirm))
            for c in cs for i in per[c][:N_PER_CONCEPT]]


def compute_cache():
    from src.experiment import top5_ids
    from src.scene import interpret
    items = design_set()
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    bm, paths = judge.brain_model(), image_paths("training")
    for k, it in enumerate(items):
        f = LAB_DIR / f"img_{k:03d}.pkl"
        if f.exists():
            continue
        img = Image.open(paths[it["index"]]).convert("RGB")
        scene = interpret(img)
        ref5 = top5_ids([img])[0]
        rec = {"item": it, "grids": {}}
        for g in GRIDS:
            vers = simplify.baselines(img, scene, g) | simplify.candidates(img, scene, g)
            names, ims = list(vers), list(vers.values())
            E = predict_specific(bm, bm.features([img] + ims), SUBJECT)
            t5 = top5_ids(ims)
            rec["grids"][g] = {"names": names, "E": {p: v.astype(np.float32) for p, v in E.items()},
                               "rec": np.array([len(set(t) & set(ref5)) / 5 for t in t5]),
                               "t1": np.array([float(ref5[0] in t) for t in t5])}
        pickle.dump(rec, open(f, "wb"))
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(items)} design images done", flush=True)


class Data:
    """All cached design data as arrays. n images x 2 grids x (15 rows: original + 14 versions)."""

    def __init__(self):
        recs = [pickle.load(open(f, "rb")) for f in sorted(LAB_DIR.glob("img_*.pkl"))]
        self.names = recs[0]["grids"][GRIDS[0]]["names"]
        self.E = {p: np.stack([[r["grids"][g]["E"][p] for g in GRIDS] for r in recs]) for p in PREDICTORS}
        self.R = np.stack([[r["grids"][g]["rec"] for g in GRIDS] for r in recs])    # (n, 2, 14) recognition
        self.T1 = np.stack([[r["grids"][g]["t1"] for g in GRIDS] for r in recs])    # (n, 2, 14) original top-1 kept
        self.split = np.array([r["item"]["split"] for r in recs])
        self.concept = np.array([r["item"]["concept"] for r in recs])


# =========================================================================================
# Evaluation
# =========================================================================================
def cluster_ci(x: np.ndarray, groups: np.ndarray, n: int = 3000, seed: int = config.SEED):
    """95% interval of the mean of x, resampling whole concepts."""
    means = np.array([x[groups == g].mean() for g in np.unique(groups)])
    boots = np.random.default_rng(seed).choice(means, size=(n, len(means))).mean(1)
    return [float(v) for v in np.percentile(boots, [2.5, 97.5])]


def summarize(d: Data, scores: np.ndarray, split: str, cand=CAND) -> dict:
    """Recognition of what the judge picks, vs Pixelated and vs a blind choice, on one split."""
    m = d.split == split
    s, R, T1, con = scores[m][..., cand], d.R[m], d.T1[m], d.concept[m]
    pick = np.take(cand, s.argmax(-1))                       # version position chosen per (image, grid)
    take = lambda A: np.take_along_axis(A, pick[..., None], -1)[..., 0]
    bg, pix, rnd = take(R), R[..., 0], R[..., cand].mean(-1)
    diff, diff_rnd = (bg - pix).mean(1), (bg - rnd).mean(1)
    return {"bg": bg.mean(0).round(4).tolist(), "pix": pix.mean(0).round(4).tolist(), "rnd": rnd.mean(0).round(4).tolist(),
            "bg_mean": float(bg.mean()), "pix_mean": float(pix.mean()), "rnd_mean": float(rnd.mean()),
            "diff_pix": float(diff.mean()), "diff_pix_ci": cluster_ci(diff, con),
            "diff_rnd": float(diff_rnd.mean()), "diff_rnd_ci": cluster_ci(diff_rnd, con),
            "top1_bg": float(take(T1).mean()), "top1_pix": float(T1[..., 0].mean()),
            "pix_share": float((pick == 0).mean()),
            "picks": dict(collections.Counter(d.names[j] for j in pick.reshape(-1)).most_common())}


def row(label: str, r: dict, extra: str = "") -> str:
    ci = r["diff_pix_ci"]
    return (f"  {label:<44} {r['bg'][0]:.3f} {r['bg'][1]:.3f} | mean {r['bg_mean']:.3f} | vs Pixelated {r['diff_pix']:+.3f} "
            f"[{ci[0]:+.3f},{ci[1]:+.3f}] | picks Pixelated {r['pix_share']:.0%}{extra}")


def header(title: str, d: Data, split: str) -> None:
    r = summarize(d, scores_for(d, window_weights(*DEFAULT_WINDOW), "full"), split)
    print(f"\n=== {title} ===")
    print(f"  reference on {split} (mean of 32x32 / 64x64):  Pixelated {r['pix'][0]:.3f} / {r['pix'][1]:.3f} (mean {r['pix_mean']:.3f})"
          f"   random candidate {r['rnd'][0]:.3f} / {r['rnd'][1]:.3f} (mean {r['rnd_mean']:.3f})")
    print(f"  {'setting':<44} {'BG@32':<5} {'BG@64':<5} | recognition of the judge's pick")


def scores_for(d: Data, w: np.ndarray, predictors) -> np.ndarray:
    preds = [predictors] if isinstance(predictors, str) else list(predictors)
    return np.mean([weighted_corr(d.E[p], w) for p in preds], axis=0)


def choose(rows: list, default_index: int = 0):
    """Rule R1: best mean recognition on TUNE; keep the default unless the winner beats it by MARGIN."""
    best = max(range(len(rows)), key=lambda i: rows[i][1]["bg_mean"])
    return best if rows[best][1]["bg_mean"] - rows[default_index][1]["bg_mean"] >= MARGIN else default_index


# =========================================================================================
# The four items
# =========================================================================================
def analyze():
    d = Data()
    print(f"design data: {len(d.split)} images ({(d.split == 'tune').sum()} tune / {(d.split == 'confirm').sum()} confirm), "
          f"{len(np.unique(d.concept))} concepts, versions: {d.names}")
    log = {"n_tune": int((d.split == "tune").sum()), "n_confirm": int((d.split == "confirm").sum())}

    # ---- 1. time window -------------------------------------------------------------------
    header("TRY 1: time window of the judge (TUNE images)", d, "tune")
    rows = []
    for w in WINDOWS:
        r = summarize(d, scores_for(d, window_weights(*w), "full"), "tune")
        rows.append((w, r))
        print(row(f"{w[0]}-{w[1]} ms" + ("  (current)" if w == DEFAULT_WINDOW else ""), r))
    i1 = choose(rows)
    best_window = rows[i1][0]
    print(f"  -> rule R1 picks window {best_window[0]}-{best_window[1]} ms")
    log["try1_windows"] = [{"window_ms": list(w), **r} for w, r in rows]
    log["try1_choice"] = list(best_window)

    # ---- 2. reliability weighting -----------------------------------------------------------
    rel = reliability(SUBJECT)
    kinds = ["r+", "r+^2", "top50%", "top25%"]
    header("TRY 2: weight electrodes/time points by how reliably the model predicts them (TUNE)", d, "tune")
    rows = [(f"window {best_window[0]}-{best_window[1]} ms (from try 1)", window_weights(*best_window), None)]
    rows += [(f"reliability weights '{k}'", weights_from_r(rel, k), k) for k in kinds]
    res2 = []
    for label, w, k in rows:
        r = summarize(d, scores_for(d, w, "full"), "tune")
        res2.append((label, r))
        print(row(label, r))
    i2 = choose(res2)
    w_star = rows[i2][1]
    rule = ({"type": "window", "window_ms": list(best_window)} if rows[i2][2] is None
            else {"type": "weights", "kind": rows[i2][2]})
    print(f"  -> rule R1 picks: {res2[i2][0]}")
    log["try2_weights"] = [{"setting": l, **r} for l, r in res2]
    log["try2_choice"] = rule

    # ---- 3. feature-level judge -------------------------------------------------------------
    header(f"TRY 3: which part of the model should the judge listen to? (TUNE, scoring rule from tries 1-2)", d, "tune")
    options = [([p], f"{p}: {EXPLAIN[p]}") for p in PREDICTORS] + [
        (["clip", "ridge_resnet"], "average of the CLIP judge and the ResNet judge"),
        (["clip", "dino"], "average of the CLIP judge and the DINOv2 judge")]
    res3 = []
    for preds, label in options:
        r = summarize(d, scores_for(d, w_star, preds), "tune")
        res3.append((preds, r))
        print(row(label, r))
    i3 = choose(res3)  # index 0 = 'full' = default
    predictors = res3[i3][0]
    print(f"  -> rule R1 picks predictor(s): {predictors}")
    log["try3_predictors"] = [{"predictors": p, "label": options[j][1], **r} for j, (p, r) in enumerate(res3)]
    log["try3_choice"] = predictors

    # ---- 4. candidate pruning -----------------------------------------------------------------
    s_star = scores_for(d, w_star, predictors)
    base = summarize(d, s_star, "tune")
    tune = d.split == "tune"
    own = d.R[tune][..., CAND].mean((0, 1))                    # each candidate's own mean recognition
    share = np.array([base["picks"].get(d.names[j], 0) for j in CAND]) / (tune.sum() * len(GRIDS))
    avg = own.mean()
    print(f"\n=== TRY 4: remove candidates the judge likes but that are not recognisable (TUNE) ===")
    print(f"  average recognition over the 12 candidates = {avg:.3f}")
    print(f"  {'candidate':<18} {'picked by judge':>15} {'own recognition':>16}  decision")
    removed = []
    for pos, j in enumerate(CAND):
        drop = j != 0 and share[pos] >= 0.05 and own[pos] < avg  # rule R3
        if drop:
            removed.append(d.names[j])
        print(f"  {d.names[j]:<18} {share[pos]:>14.0%} {own[pos]:>16.3f}  {'REMOVE' if drop else ''}")
    print(f"  rule R3 removes: {removed if removed else 'nothing'}")
    pos = {d.names[j]: j for j in CAND}
    variants = {
        "V0 all 12 candidates": [d.names[j] for j in CAND],
        "V1 without 'Scene, contrast'": [d.names[j] for j in CAND if d.names[j] != "Scene, contrast"],
        "V2 without 'Scene, contrast' and 'Scene + outline'": [d.names[j] for j in CAND if d.names[j] not in ("Scene, contrast", "Scene + outline")],
        "V3 only Pixelated + 'Scene, bg 60%' + 'Scene, bg 30%'": ["Pixelated", "Scene, bg 60%", "Scene, bg 30%"],
    }
    print("\n=== TRY 4b (exploratory, rule R5): candidate sets, judge from tries 1-3 ===")
    vres = {}
    for label, names in variants.items():
        cand = [pos[n] for n in names]
        vres[label] = {sp: summarize(d, s_star, sp, cand=cand) for sp in ("tune", "confirm")}
        for sp in ("tune", "confirm"):
            r = vres[label][sp]
            print(row(f"{sp:<7} {label}", r, f" | blind choice in this set {r['rnd_mean']:.3f}"))
    v0 = vres["V0 all 12 candidates"]
    best = max(vres, key=lambda k: vres[k]["tune"]["bg_mean"])
    adopt = (best != "V0 all 12 candidates" and vres[best]["tune"]["bg_mean"] - v0["tune"]["bg_mean"] >= MARGIN
             and vres[best]["confirm"]["bg_mean"] >= v0["confirm"]["bg_mean"])
    chosen = best if adopt else "V0 all 12 candidates"
    print(f"  -> rule R5: best on TUNE is '{best}'; adopted: '{chosen}'")
    kept = [pos[n] for n in variants[chosen]]
    log["try4"] = {"R3_removed": removed, "share_picked": dict(zip([d.names[j] for j in CAND], share.round(3).tolist())),
                   "own_recognition": dict(zip([d.names[j] for j in CAND], own.round(4).tolist())),
                   "variants": {k: {sp: v[sp] for sp in v} for k, v in vres.items()}, "chosen_variant": chosen}

    # ---- final check on the CONFIRM concepts (never used for any choice) ---------------------------
    print("\n=== CONFIRMATION on 65 fresh validation concepts (no choice was made on these) ===")
    old = summarize(d, scores_for(d, window_weights(*DEFAULT_WINDOW), "full"), "confirm")
    new_all = summarize(d, s_star, "confirm")
    new_pruned = summarize(d, s_star, "confirm", cand=kept)
    print(f"  Pixelated {old['pix'][0]:.3f} / {old['pix'][1]:.3f} (mean {old['pix_mean']:.3f}) | random candidate (12) {old['rnd_mean']:.3f}")
    print(row("old judge, all 12 candidates", old))
    print(row("tuned judge, all 12 candidates", new_all))
    print(row("tuned judge, pruned candidates", new_pruned))
    print(f"  vs random (12 candidates): old {old['diff_rnd']:+.3f} {old['diff_rnd_ci']} | tuned+pruned "
          f"{new_pruned['diff_rnd']:+.3f} {new_pruned['diff_rnd_ci']}")
    log["confirm"] = {"old_judge_all12": old, "tuned_all12": new_all, "tuned_pruned": new_pruned}

    cfg = {"predictors": predictors, "scoring": rule, "candidates": [d.names[j] for j in kept], "subject_tuned": SUBJECT}
    FINAL_CFG.write_text(json.dumps(cfg, indent=2))
    TUNING_FILE.write_text(json.dumps(log, indent=2, default=float))
    print(f"\nfinal judge configuration saved to {FINAL_CFG.name}: {json.dumps(cfg)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["ridge", "cache", "analyze"])
    cmd = ap.parse_args().command
    {"ridge": train_ridge_judges, "cache": compute_cache, "analyze": analyze}[cmd]()

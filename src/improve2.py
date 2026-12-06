"""
improve2.py — second improvement round (same rules as improve.py: choose on validation only,
test once at the end, log everything in results/improvement_log.json).

Every experiment runs the FULL current best setup: a shared Ridge (average EEG of the training
subjects + each person's own basic wave) and a shared MLP (one output block per subject),
averaged into an ensemble. Scores are reported for sub-01 and sub-02 (the people in the app).

Commands:
    python -m src.improve2 features   # A. stronger image features (DINOv2, CLIP L/14, combos)
    python -m src.improve2 time       # B. different features for early vs late time points
    python -m src.improve2 seeds      # C. average several MLPs trained with different seeds
    python -m src.improve2 subjects   # D. more people in the shared model (needs sub-03..06 data)
"""
import argparse
import json

import numpy as np

from src import config
from src.improve import (ALPHAS, PRED_DIR, RidgePath, load_state, log_row, make_inputs, mean_isr,
                         own_offset, subject_data, train_mlp, val_score)

EVAL = config.SUBJECTS                   # sub-01, sub-02: judged in every experiment
STATE2 = config.CACHE_DIR / "improve2_state.json"
WINDOW = 5                               # time points per window = 50 ms


def load2() -> dict:
    if STATE2.exists():
        return json.loads(STATE2.read_text())
    st = load_state()  # start from round 1's winner
    return {"features": [st["features"]], "train_subjects": list(EVAL), "seeds": [config.SEED],
            "cfg": st["cfg"]["joint"], "windows": None}


def save2(**kw):
    STATE2.write_text(json.dumps(load2() | kw, indent=2))


def pkey(features, train_subjects, seeds, s, part):
    """File name for cached validation predictions of one configuration."""
    return f"r2_{features.replace('+', '-')}_{len(train_subjects)}subj_{len(seeds)}seed_{s}_{part}"


def shared_val(features: str, train_subjects, seeds, cfg) -> dict:
    """
    Validation predictions of the shared ensemble for one feature set.
    Returns {subject: {"ridge": ..., "mlp": ..., "ensemble": ...}} for sub-01 and sub-02.
    Cached on disk, so later experiments reuse them instead of retraining.
    """
    parts = ("ridge", "mlp", "ensemble")
    files = {(s, p): PRED_DIR / f"{pkey(features, train_subjects, seeds, s, p)}.npy" for s in EVAL for p in parts}
    if all(f.exists() for f in files.values()):
        return {s: {p: np.load(files[s, p]) for p in parts} for s in EVAL}

    Xtr, Xva, rows = make_inputs(features)
    _, _, va, _ = subject_data(EVAL[0])
    Ys = {s: subject_data(s)[0] for s in train_subjects}

    # Ridge on the average EEG of all training subjects, each person's own wave added back.
    Yavg = np.mean([Ys[s][rows] for s in train_subjects], axis=0)
    path = RidgePath().fit(Xtr, Yavg)
    alpha = max(ALPHAS, key=lambda a: mean_isr({s: own_offset(path.predict(Xva, a), Yavg, Ys[s][rows])
                                                for s in EVAL}))
    ridge = {s: own_offset(path.predict(Xva, alpha), Yavg, Ys[s][rows]) for s in EVAL}

    # MLP with one output block per training subject; several seeds are averaged.
    Ytr = np.concatenate([Ys[s][rows] for s in train_subjects], axis=1)
    Yva = np.concatenate([Ys[s][va] for s in train_subjects], axis=1)
    runs = []
    for seed in seeds:
        p, info, _ = train_mlp(Xtr, Ytr, Xva, Yva, cfg, seed=seed)
        runs.append(p)
        print(f"      MLP seed {seed}: {info['epochs_run']} epochs (best {info['best_epoch']})")
    p = np.mean(runs, axis=0)
    out = {}
    for s in EVAL:
        k = train_subjects.index(s)
        mlp = p[:, k * config.N_TARGETS:(k + 1) * config.N_TARGETS]
        out[s] = {"ridge": ridge[s], "mlp": mlp, "ensemble": (ridge[s] + mlp) / 2}
        for part in parts:
            PRED_DIR.mkdir(parents=True, exist_ok=True)
            np.save(files[s, part], out[s][part].astype(np.float32))
    print(f"      Ridge alpha {alpha:g}")
    return out


def log_ensemble(stage, label, preds, **extra):
    """Log the ensemble score per subject (+ Ridge/MLP alone as extra columns)."""
    for s in EVAL:
        log_row(stage, label, s, val_score(s, preds[s]["ensemble"]),
                ridge_image_specific_r=round(val_score(s, preds[s]["ridge"])["image_specific_r"], 4),
                mlp_image_specific_r=round(val_score(s, preds[s]["mlp"])["image_specific_r"], 4), **extra)
    return float(np.mean([val_score(s, preds[s]["ensemble"])["image_specific_r"] for s in EVAL]))


# ----------------------------------------------------------------------------------------
# Time windows: one feature set per 50 ms window
# ----------------------------------------------------------------------------------------
def combine(preds_by_set: dict, windows: list, s: str) -> np.ndarray:
    """Build one prediction where window w comes from feature set windows[w]."""
    out = np.empty_like(next(iter(preds_by_set.values()))[s]["ensemble"]).reshape(-1, 17, 100)
    for w, name in enumerate(windows):
        sl = slice(w * WINDOW, (w + 1) * WINDOW)
        out[:, :, sl] = preds_by_set[name][s]["ensemble"].reshape(-1, 17, 100)[:, :, sl]
    return out.reshape(len(out), -1)


def choose_windows(preds_by_set: dict, rows: np.ndarray) -> list:
    """For each 50 ms window pick the feature set with the lowest error (both subjects), on `rows`."""
    chosen = []
    for w in range(100 // WINDOW):
        sl = slice(w * WINDOW, (w + 1) * WINDOW)
        err = {}
        for name, P in preds_by_set.items():
            err[name] = sum(np.mean((P[s]["ensemble"].reshape(-1, 17, 100)[rows][:, :, sl]
                                     - Yva_of(s)[rows][:, :, sl]) ** 2) for s in EVAL)
        chosen.append(min(err, key=err.get))
    return chosen


def Yva_of(s):
    Y, _, va, _ = subject_data(s)
    return Y[va].reshape(-1, 17, 100)


def concept_halves():
    """Split the validation images into two halves BY CONCEPT (for honest cross-fitting)."""
    from src.data import load_metadata
    _, _, va, _ = subject_data(EVAL[0])
    concepts = np.asarray(load_metadata()["train_img_concepts"])[va]
    uniq = np.unique(concepts)
    rng = np.random.default_rng(config.SEED)
    half_a = set(rng.choice(uniq, len(uniq) // 2, replace=False))
    a = np.array([c in half_a for c in concepts])
    return np.where(a)[0], np.where(~a)[0]


# ----------------------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------------------
CANDIDATES = ["resnet_multi+clip_b32", "dinov2_b14", "clip_l14", "resnet_multi+dinov2_b14",
              "resnet_multi+clip_l14", "resnet_multi+clip_b32+dinov2_b14"]


def cmd_features():
    st = load2()
    print(f"A. FEATURES (shared ensemble, trained on {st['train_subjects']})")
    scores = {}
    for f in CANDIDATES:
        print(f"    {f}")
        preds = shared_val(f, st["train_subjects"], st["seeds"], st["cfg"])
        scores[f] = log_ensemble("8_features", f"Shared ensemble on {f}", preds, features=f)
    best = max(scores, key=scores.get)
    print(f"  mean img-spec r: " + ", ".join(f"{k} {v:.4f}" for k, v in scores.items()))
    print(f"  -> best: {best}")
    save2(features=[best], feature_scores=scores, best_val_isr=scores[best])


def cmd_time():
    st = load2()
    sets = ["resnet_multi", "dinov2_b14", "clip_b32", st["features"][0]]
    sets = list(dict.fromkeys(sets))  # remove duplicates, keep order
    print(f"B. TIME WINDOWS: pick one of {sets} per 50 ms window")
    preds = {}
    for f in sets:
        print(f"    {f}")
        preds[f] = shared_val(f, st["train_subjects"], st["seeds"], st["cfg"])
    # Honest score: choose windows on half A, predict half B with that choice, and vice versa.
    A, B = concept_halves()
    choice_A, choice_B = choose_windows(preds, A), choose_windows(preds, B)
    combo = {}
    for s in EVAL:
        a, b = combine(preds, choice_A, s), combine(preds, choice_B, s)
        c = a.copy()
        c[A] = b[A]   # half A predicted with the choice made on half B
        c[B] = a[B]   # half B predicted with the choice made on half A
        combo[s] = {"ensemble": c,
                    "ridge": c, "mlp": c}  # (ridge/mlp columns not meaningful here)
    full_choice = choose_windows(preds, np.arange(len(A) + len(B)))
    times = np.arange(-200, 800, 10)
    readable = [f"{times[w * WINDOW]}..{times[w * WINDOW + WINDOW - 1]} ms: {n}" for w, n in enumerate(full_choice)]
    print("  chosen on all validation data:\n    " + "\n    ".join(readable))
    score = float(np.mean([val_score(s, combo[s]["ensemble"])["image_specific_r"] for s in EVAL]))
    for s in EVAL:
        log_row("9_time", f"Per-50ms-window feature choice from {len(sets)} sets (cross-fitted)", s,
                val_score(s, combo[s]["ensemble"]), windows=full_choice)
    print(f"  mean img-spec r: time-window combo {score:.4f} vs single best {st['best_val_isr']:.4f}")
    if score > st["best_val_isr"]:
        print("  -> time-window combo wins")
        save2(windows=full_choice, window_sets=sets, best_val_isr=score)
    else:
        print("  -> single feature set stays")
        save2(windows=None)


def cmd_seeds():
    st = load2()
    # only the feature sets the time windows actually use need training
    sets = list(dict.fromkeys(st["windows"])) if st.get("windows") else st["features"]
    print(f"C. SEEDS: average several MLPs (feature sets {sets})")
    best_n, best_score = 1, st["best_val_isr"]
    for n in [3, 5]:
        seeds = [config.SEED + i for i in range(n)]
        preds = {f: shared_val(f, st["train_subjects"], seeds, st["cfg"]) for f in sets}
        if st.get("windows"):
            p = {s: {"ensemble": combine(preds, st["windows"], s)} for s in EVAL}
            p = {s: p[s] | {"ridge": p[s]["ensemble"], "mlp": p[s]["ensemble"]} for s in EVAL}
        else:
            p = preds[sets[0]]
        sc = log_ensemble("10_seeds", f"Shared ensemble with {n} MLP seeds averaged", p, n_seeds=n)
        print(f"  {n} seeds: mean img-spec r {sc:.4f}")
        if sc > best_score:
            best_n, best_score = n, sc
    print(f"  -> best: {best_n} seed(s)")
    save2(seeds=[config.SEED + i for i in range(best_n)], best_val_isr=best_score)


def cmd_subjects():
    st = load2()
    extra = [s for s in ["sub-03", "sub-04", "sub-05", "sub-06"] if config.eeg_file(s, "training").exists()]
    if not extra:
        raise SystemExit("no extra subjects found in data/ yet")
    sets = list(dict.fromkeys(st["windows"])) if st.get("windows") else st["features"]
    best_subj, best_score = st["train_subjects"], st["best_val_isr"]
    for n in range(2, len(extra) + 1, 2) if len(extra) >= 2 else [len(extra)]:
        subj = list(EVAL) + extra[:n]
        print(f"D. MORE PEOPLE: shared model trained on {subj}")
        preds = {f: shared_val(f, subj, st["seeds"], st["cfg"]) for f in sets}
        if st.get("windows"):
            p = {s: {"ensemble": combine(preds, st["windows"], s)} for s in EVAL}
            p = {s: p[s] | {"ridge": p[s]["ensemble"], "mlp": p[s]["ensemble"]} for s in EVAL}
        else:
            p = preds[sets[0]]
        sc = log_ensemble("11_subjects", f"Shared ensemble trained on {len(subj)} subjects", p,
                          train_subjects=subj)
        print(f"  {len(subj)} subjects: mean img-spec r {sc:.4f} (2 subjects: {st['best_val_isr']:.4f})")
        if sc > best_score:
            best_subj, best_score = subj, sc
    save2(train_subjects=best_subj, best_val_isr=best_score)


FINAL2_DIR = config.CACHE_DIR / "final2"


def cmd_final():
    """Train the round-2 winner, check the 200 test images ONCE, save it for the app."""
    import torch
    from src import train_mlp as tm
    from src.data import load_subject
    from src.evaluate import score
    from src.improve import load_feat, own_offset
    st = load2()
    windows = st["windows"] or [st["features"][0]] * (100 // WINDOW)
    sets = list(dict.fromkeys(windows))
    subj, seeds, cfg = st["train_subjects"], st["seeds"], st["cfg"]
    print(f"FINAL (round 2): sets {sets}, {len(seeds)} MLP seeds, trained on {subj}")
    Ys = {s: subject_data(s)[0] for s in subj}
    _, tr, va, _ = subject_data(EVAL[0])
    FINAL2_DIR.mkdir(exist_ok=True)
    test_preds, saved = {f: {} for f in sets}, {}
    for f in sets:
        X, X_test = load_feat(f), load_feat(f, "test")
        # Ridge: alpha chosen on validation (same rule as before), then refit on ALL training images.
        Yavg_tr = np.mean([Ys[s][tr] for s in subj], axis=0)
        path = RidgePath().fit(X[tr], Yavg_tr)
        alpha = float(max(ALPHAS, key=lambda a: mean_isr({s: own_offset(path.predict(X[va], a), Yavg_tr, Ys[s][tr])
                                                         for s in EVAL})))
        Yavg = np.mean([Ys[s] for s in subj], axis=0)
        ridge = RidgePath().fit(X, Yavg)
        np.savez(FINAL2_DIR / f"ridge_{f}.npz", mx=ridge.mx, sx=ridge.sx, W=ridge.weights(alpha).astype(np.float32),
                 **{f"mean_{s}": Ys[s].mean(0) for s in EVAL})
        # MLPs: one per seed, early stopping on validation concepts.
        Ytr = np.concatenate([Ys[s][tr] for s in subj], axis=1)
        Yva = np.concatenate([Ys[s][va] for s in subj], axis=1)
        mlp_test, infos = [], []
        for seed in seeds:
            _, info, (model, xs, ys) = train_mlp(X[tr], Ytr, X[va], Yva, cfg, seed=seed)
            infos.append(info)
            mlp_test.append(tm.predict(model, xs, ys, X_test, torch.device("cuda" if torch.cuda.is_available() else "cpu")))
            torch.save({"state_dict": model.state_dict(), "x_mean": xs.mean, "x_std": xs.std,
                        "y_mean": ys.mean, "y_std": ys.std}, FINAL2_DIR / f"mlp_{f}_seed{seed}.pt")
        mlp_avg = np.mean(mlp_test, axis=0)
        for s in EVAL:
            k = subj.index(s)
            r = own_offset(ridge.predict(X_test, alpha), Yavg, Ys[s])
            m = mlp_avg[:, k * config.N_TARGETS:(k + 1) * config.N_TARGETS]
            test_preds[f][s] = {"ensemble": (r + m) / 2}
        n_params = tm.count_parameters(model)
        saved[f] = {"alpha": alpha, "mlp_parameters_each": n_params,
                    "mlp_epochs": [(i["epochs_run"], i["best_epoch"]) for i in infos]}
        print(f"  {f}: alpha {alpha:g}; {len(seeds)} MLPs x {n_params:,} parameters; "
              f"epochs run (best) = {[(i['epochs_run'], i['best_epoch']) for i in infos]}")

    ceiling = json.loads((config.RESULTS_DIR / "noise_ceiling.json").read_text())
    before = json.loads((config.RESULTS_DIR / "final_model_metrics.json").read_text())["test_metrics"]
    metrics = {}
    print("  TEST SET (200 unseen concepts), checked once:")
    for s in EVAL:
        _, Y_test, _, _ = load_subject(s, "test")
        ceil = ceiling[f"{s}_test"]["ceiling_image_specific_r"]
        b = before[s]
        log_row("12_final2", "BEFORE: round-1 final model", s, b, split="test",
                pct_of_ceiling=round(b["image_specific_r"] / ceil, 3))
        m = score(combine(test_preds, windows, s), Y_test, Ys[s].mean(0))
        m["pct_of_ceiling"] = m["image_specific_r"] / ceil
        log_row("12_final2", "FINAL round 2: time windows + 3 MLP seeds"
                + (f" + {len(subj)} subjects" if len(subj) > 2 else ""), s, m, split="test",
                pct_of_ceiling=round(m["pct_of_ceiling"], 3))
        metrics[s] = m | {"noise_ceiling_image_specific_r": ceil}
        print(f"    {s}: {m['pct_of_ceiling']:.0%} of the noise ceiling (round 1: {b['image_specific_r'] / ceil:.0%})")
    setup = {"windows": windows, "window_ms": WINDOW * 10, "sets": sets, "eval_subjects": list(EVAL),
             "train_subjects": subj, "seeds": seeds, "mlp_config": cfg, "per_set": saved, "test_metrics": metrics}
    (FINAL2_DIR / "setup.json").write_text(json.dumps(setup, indent=2))
    (config.RESULTS_DIR / "final_model_metrics.json").write_text(json.dumps(setup, indent=2))

    # Check: the app path (photo -> prediction) must reproduce these numbers.
    from PIL import Image
    from src.brain_model import BrainModel
    from src.data import image_paths
    bm = BrainModel()
    pr = bm.predict_images([Image.open(image_paths("test")[0])], EVAL[0])
    ref = combine(test_preds, windows, EVAL[0])[0]
    print(f"  check app prediction vs test pipeline: max difference {np.abs(pr[0] - ref).max():.1e}")


COMMANDS = {"features": cmd_features, "time": cmd_time, "seeds": cmd_seeds, "subjects": cmd_subjects, "final": cmd_final}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=COMMANDS)
    COMMANDS[parser.parse_args().command]()

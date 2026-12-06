"""
training_history.py — rebuilds the per-epoch TRAINING HISTORY of every MLP as CSV files + one figure.

Why this exists: the original runs printed the losses to the console and saved only plots and the final numbers, so the per-epoch values
were not stored. This script re-runs the SAME training loop (same data, split, seeds, settings, early stopping: it is a copy of
`train_mlp.train` that additionally records every epoch) and checks that each re-run reproduces the epoch counts recorded in the
original run. It never overwrites a trained model, a result file or a figure of the project; it writes only to
cache/training_history/ (one json per model), results/training_epochs.csv, results/training_summary.csv, results/all_loss_curves.png.

Models:  first MLP (lr 1e-3, overfitted)  |  tuned MLP sub-01  |  tuned MLP sub-02  |  final shared MLPs (3 feature sets x 3 seeds, 6 people)
Usage:   python -u -m src.training_history run first|tuned|final   (resumable; GPU)
         python -m src.training_history csv                       (builds the CSV files and the figure from the saved histories)
"""
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src import config
from src import train_mlp as tm
from src.data import concept_val_split, load_subject
from src.evaluate import score
from src.features import load_features
from src.improve import RidgePath, load_feat, own_offset, subject_data

HIST_DIR = config.CACHE_DIR / "training_history"
RES = config.RESULTS_DIR
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FIRST_CFG = {"lr": 1e-3, "weight_decay": 1e-2, "in_dropout": 0.0, "dropout": 0.4}   # the first attempt (see train_mlp.py comment)
FINAL = json.loads((config.CACHE_DIR / "final2/setup.json").read_text())


def pearson_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-12)


def val_correlations(pred_std, real_orig, y_mean, y_std, n_blocks):
    """Mean Pearson r over validation images (raw, and with the training average wave removed), averaged over the output blocks (people)."""
    pred = pred_std * y_std + y_mean
    raw, spec = [], []
    for k in range(n_blocks):
        sl = slice(k * config.N_TARGETS, (k + 1) * config.N_TARGETS)
        raw.append(pearson_rows(pred[:, sl], real_orig[:, sl]).mean().item())
        spec.append(pearson_rows(pred[:, sl] - y_mean[sl], real_orig[:, sl] - y_mean[sl]).mean().item())
    return float(np.mean(raw)), float(np.mean(spec))


def train_recorded(Xtr_raw, Ytr_raw, Xva_raw, Yva_raw, cfg, seed, log=print):
    """Copy of train_mlp.train (same operations in the same order, so the same random numbers) that records every epoch."""
    xs, ys = tm.Standardizer().fit(Xtr_raw), tm.Standardizer().fit(Ytr_raw)
    f32 = lambda a: a.astype(np.float32)
    X_tr, Y_tr = f32(xs.transform(Xtr_raw)), f32(ys.transform(Ytr_raw))
    X_va, Y_va = f32(xs.transform(Xva_raw)), f32(ys.transform(Yva_raw))
    torch.manual_seed(seed)
    model = tm.EEGNet(cfg["in_dropout"], cfg["dropout"], in_dim=X_tr.shape[1], out_dim=Y_tr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.MSELoss()
    Xtr, Ytr = torch.tensor(X_tr, device=DEVICE), torch.tensor(Y_tr, device=DEVICE)
    Xva, Yva = torch.tensor(X_va, device=DEVICE), torch.tensor(Y_va, device=DEVICE)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    real_orig = torch.tensor(f32(Yva_raw), device=DEVICE)
    y_mean, y_std = torch.tensor(f32(ys.mean), device=DEVICE), torch.tensor(f32(ys.std), device=DEVICE)
    n_blocks = Y_tr.shape[1] // config.N_TARGETS

    rows, best_val, best_state, bad = [], np.inf, None, 0
    for epoch in range(1, tm.MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(Xtr), generator=gen).to(DEVICE)
        total = 0.0
        for start in range(0, len(Xtr), tm.BATCH):
            idx = order[start:start + tm.BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), Ytr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        train_loss = total / len(Xtr)
        model.eval()
        with torch.no_grad():
            out = model(Xva)
            val_loss = loss_fn(out, Yva).item()
            val_r, val_isr = val_correlations(out, real_orig, y_mean, y_std, n_blocks)
        rows.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_r": val_r, "val_image_specific_r": val_isr})
        if val_loss < best_val:
            best_val, best_state, bad = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= tm.PATIENCE:
                break
    model.load_state_dict(best_state)
    best_epoch = int(np.argmin([r["val_loss"] for r in rows])) + 1
    return rows, best_epoch, model, xs, ys, tm.count_parameters(model)


def save_hist(name, **kw):
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    (HIST_DIR / f"{name}.json").write_text(json.dumps({"name": name} | kw, indent=1))


def done(name):
    return (HIST_DIR / f"{name}.json").exists()


# --------------------------------------------------------------------------------------------------------------------
def run_first_and_tuned():
    X_train, X_test = load_features("training"), load_features("test")
    tr, va = concept_val_split()
    metrics = json.loads((RES / "metrics.json").read_text())
    for sub in config.SUBJECTS:
        _, Y_train, _, _ = load_subject(sub, "training")
        _, Y_test, _, _ = load_subject(sub, "test")
        jobs = [("tuned_mlp_" + sub, metrics[sub]["mlp"]["config"], metrics[sub]["mlp"]["epochs_run"], metrics[sub]["mlp"]["best_epoch"], "tuned (grid-search winner)")]
        if sub == "sub-01":
            jobs.insert(0, ("first_mlp_" + sub, FIRST_CFG, 11, 1, "first attempt, lr 1e-3 (overfitted at once)"))
        for name, cfg, orig_total, orig_best, note in jobs:
            if done(name):
                continue
            t0 = time.time()
            rows, best, model, xs, ys, n_par = train_recorded(X_train[tr], Y_train[tr], X_train[va], Y_train[va], cfg, config.SEED)
            test = score(tm.predict(model, xs, ys, X_test, DEVICE), Y_test, Y_train.mean(0))  # same "average wave" as evaluate.py: all 16,540 training images
            print(f"{name}: {len(rows)} epochs (original {orig_total}), best {best} (original {orig_best}), params {n_par:,}, "
                  f"test mean r {test['mean_pearson_r']:.4f}, top-1 {test['top1_accuracy']:.1%}, {time.time() - t0:.0f}s", flush=True)
            save_hist(name, subjects=[sub], features="resnet50_last_layer", params=n_par, cfg=cfg, seed=config.SEED, batch_size=tm.BATCH, history=rows,
                      total_epochs=len(rows), best_epoch=best, original_total=orig_total, original_best=orig_best, note=note,
                      test={"image_specific_r": test.get("image_specific_r"), "mean_r": test["mean_pearson_r"], "top1": test["top1_accuracy"], "top5": test["top5_accuracy"]})


def run_final():
    subj, seeds, cfg = FINAL["train_subjects"], FINAL["seeds"], FINAL["mlp_config"]
    Ys = {s: subject_data(s)[0] for s in subj}
    _, tr, va, _ = subject_data(config.SUBJECTS[0])
    for f in FINAL["sets"]:
        X = load_feat(f)
        Ytr = np.concatenate([Ys[s][tr] for s in subj], axis=1)
        Yva = np.concatenate([Ys[s][va] for s in subj], axis=1)
        orig = FINAL["per_set"][f]["mlp_epochs"]
        for seed, (ot, ob) in zip(seeds, orig):
            name = f"final_shared_mlp_{f}_seed{seed}"
            if done(name):
                continue
            t0 = time.time()
            rows, best, model, xs, ys, n_par = train_recorded(X[tr], Ytr, X[va], Yva, cfg, seed)
            print(f"{name}: {len(rows)} epochs (original {ot}), best {best} (original {ob}), params {n_par:,}, {time.time() - t0:.0f}s", flush=True)
            save_hist(name, subjects=subj, features=f, params=n_par, cfg=cfg, seed=seed, batch_size=tm.BATCH, history=rows, total_epochs=len(rows),
                      best_epoch=best, original_total=ot, original_best=ob, note="shared MLP, one output block per person (6 people)")


# --------------------------------------------------------------------------------------------------------------------
# CSV files and figure
# --------------------------------------------------------------------------------------------------------------------
def final_mlp_test(name, f, seed):
    """Test metrics of one SAVED final MLP (from its checkpoint), mean over the two evaluated people (sub-01, sub-02)."""
    ck = torch.load(config.CACHE_DIR / f"final2/mlp_{f}_seed{seed}.pt", map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    net = tm.EEGNet(in_dim=sd["net.1.weight"].shape[1], out_dim=sd["net.4.weight"].shape[0])
    net.load_state_dict(sd); net.to(DEVICE).eval()
    xs, ys = tm.Standardizer(), tm.Standardizer()
    xs.mean, xs.std, ys.mean, ys.std = ck["x_mean"], ck["x_std"], ck["y_mean"], ck["y_std"]
    pred = tm.predict(net, xs, ys, load_feat(f, "test"), DEVICE)
    out = []
    for s in config.SUBJECTS:
        k = FINAL["train_subjects"].index(s)
        _, Y_test, _, _ = load_subject(s, "test")
        out.append(score(pred[:, k * config.N_TARGETS:(k + 1) * config.N_TARGETS], Y_test, subject_data(s)[0].mean(0)))
    return {m: float(np.mean([o[m] for o in out])) for m in ("image_specific_r", "top1_accuracy", "top5_accuracy")}


def ridge_rows():
    """Validation r (train-only fit, as in the model selection) and test metrics of the Ridge models. Returns a list of summary dicts."""
    rows = []
    metrics = json.loads((RES / "metrics.json").read_text())
    X_train = load_features("training")
    tr, va = concept_val_split()
    for sub in config.SUBJECTS:
        _, Y_train, _, _ = load_subject(sub, "training")
        alpha = metrics[sub]["ridge"]["alpha"]
        pred = RidgePath().fit(X_train[tr], Y_train[tr]).predict(X_train[va], alpha)
        val = score(pred, Y_train[va], Y_train[tr].mean(0))
        n_par = X_train.shape[1] * config.N_TARGETS + config.N_TARGETS
        m = metrics[sub]["ridge"]
        rows.append(dict(model=f"first_ridge_{sub}", subjects=sub, features="resnet50_last_layer", trainable_parameters=n_par, total_epochs_run="", best_epoch="",
                         learning_rate="", weight_decay="", input_dropout="", hidden_dropout="", batch_size="", ridge_alpha=alpha, val_r=val["mean_pearson_r"],
                         test_image_specific_r=m["image_specific_r"], test_top1=m["top1_accuracy"], test_top5=m["top5_accuracy"],
                         notes="Ridge on ResNet50 last layer, one model per person; val_r = fit on training concepts only, raw mean Pearson r on the validation concepts"))
    subj = FINAL["train_subjects"]
    Ys = {s: subject_data(s)[0] for s in subj}
    for f in FINAL["sets"]:
        X, X_test = load_feat(f), load_feat(f, "test")
        Yavg_tr = np.mean([Ys[s][tr] for s in subj], axis=0)
        alpha = FINAL["per_set"][f]["alpha"]
        vr, test = [], []
        path = RidgePath().fit(X[tr], Yavg_tr)
        npz = np.load(config.CACHE_DIR / f"final2/ridge_{f}.npz")
        for s in config.SUBJECTS:
            vr.append(score(own_offset(path.predict(X[va], alpha), Yavg_tr, Ys[s][tr]), Ys[s][va], subject_data(s)[0].mean(0))["mean_pearson_r"])
            pred = ((X_test - npz["mx"]) / npz["sx"]) @ npz["W"] + npz[f"mean_{s}"]
            _, Y_test, _, _ = load_subject(s, "test")
            test.append(score(pred, Y_test, Ys[s].mean(0)))
        rows.append(dict(model=f"final_shared_ridge_{f}", subjects="+".join(subj), features=f, trainable_parameters=int(npz["W"].size + config.N_TARGETS), total_epochs_run="",
                         best_epoch="", learning_rate="", weight_decay="", input_dropout="", hidden_dropout="", batch_size="", ridge_alpha=alpha,
                         val_r=float(np.mean(vr)), test_image_specific_r=float(np.mean([t["image_specific_r"] for t in test])),
                         test_top1=float(np.mean([t["top1_accuracy"] for t in test])), test_top5=float(np.mean([t["top5_accuracy"] for t in test])),
                         notes="shared Ridge on the average EEG of 6 people + each person's own mean; val_r and test values = mean over sub-01 and sub-02"))
    return rows


def build():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hists = [json.loads(p.read_text()) for p in sorted(HIST_DIR.glob("*.json"))]
    order = {"first": 0, "tuned": 1, "final": 2}
    hists.sort(key=lambda h: (order[h["name"].split("_")[0]], h["name"]))
    # ---- 1. per-epoch CSV
    with open(RES / "training_epochs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "subjects", "epoch", "train_loss", "val_loss", "val_r", "learning_rate", "is_best_epoch", "val_image_specific_r"])
        for h in hists:
            for r in h["history"]:
                w.writerow([h["name"], "+".join(h["subjects"]), r["epoch"], f"{r['train_loss']:.6f}", f"{r['val_loss']:.6f}", f"{r['val_r']:.6f}", h["cfg"]["lr"],
                            int(r["epoch"] == h["best_epoch"]), f"{r['val_image_specific_r']:.6f}"])
    # ---- 2. summary CSV
    cols = ["model", "subjects", "features", "trainable_parameters", "total_epochs_run", "best_epoch", "learning_rate", "weight_decay", "input_dropout", "hidden_dropout",
            "batch_size", "ridge_alpha", "val_r", "test_image_specific_r", "test_top1", "test_top5", "notes"]
    summary = []
    for h in hists:
        best = h["history"][h["best_epoch"] - 1]
        if h["name"].startswith("final"):
            f, seed = h["features"], h["seed"]
            t = final_mlp_test(h["name"], f, seed)
            test = dict(test_image_specific_r=t["image_specific_r"], test_top1=t["top1_accuracy"], test_top5=t["top5_accuracy"])
            tnote = "test values = the saved MLP alone, mean over sub-01 and sub-02; val_r = mean over the 6 output blocks"
        else:
            test = dict(test_image_specific_r=h["test"]["image_specific_r"], test_top1=h["test"]["top1"], test_top5=h["test"]["top5"])
            tnote = "test values of this MLP alone (200 unseen concepts)"
        repro = "reproduces the original epoch counts" if (h["total_epochs"], h["best_epoch"]) == (h["original_total"], h["original_best"]) else \
            f"RE-RUN DIFFERS from the original ({h['original_total']} epochs, best {h['original_best']})"
        summary.append(dict(model=h["name"], subjects="+".join(h["subjects"]), features=h["features"], trainable_parameters=h["params"], total_epochs_run=h["total_epochs"],
                            best_epoch=h["best_epoch"], learning_rate=h["cfg"]["lr"], weight_decay=h["cfg"]["weight_decay"], input_dropout=h["cfg"]["in_dropout"],
                            hidden_dropout=h["cfg"]["dropout"], batch_size=h["batch_size"], ridge_alpha="", val_r=best["val_r"], **test,
                            notes=f"{h['note']}; {tnote}; per-epoch history re-run: {repro}"))
    summary += ridge_rows()
    with open(RES / "training_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in summary:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    # ---- 3. figure
    n = len(hists); ncol = 4; nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.3 * nrow))
    colours = {"first": "#d62728", "tuned": "#1f77b4", "final": "#2ca02c"}
    for ax, h in zip(axes.flat, hists):
        ep = [r["epoch"] for r in h["history"]]
        tr_, va_ = [r["train_loss"] for r in h["history"]], [r["val_loss"] for r in h["history"]]
        ax.plot(ep, tr_, color="#888", lw=1.4, label="training loss"); ax.plot(ep, va_, color=colours[h["name"].split("_")[0]], lw=1.8, label="validation loss")
        b = h["best_epoch"]
        ax.axvline(b, color="k", ls="--", lw=1); ax.plot([b], [va_[b - 1]], "o", color="k", ms=5, zorder=5)
        short = h["name"].replace("final_shared_mlp_", "final ").replace("tuned_mlp_", "tuned ").replace("first_mlp_", "first MLP ").replace("resnet_multi+clip_b32", "ResNet+CLIP").replace("_seed", " seed ").replace("clip_b32", "CLIP").replace("dinov2_b14", "DINOv2")
        ax.set_title(f"{short}\nbest epoch {b} of {h['total_epochs']}", fontsize=9.5)
        ax.set_xlabel("epoch", fontsize=8); ax.tick_params(labelsize=8); ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].set_ylabel("MSE (standardised EEG)", fontsize=8)
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Training and validation loss of every MLP (dashed line and dot = best epoch, whose weights were kept). Each panel has its own scale.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(RES / "all_loss_curves.png", dpi=130, facecolor="white")
    print(f"saved training_epochs.csv ({sum(len(h['history']) for h in hists)} rows), training_summary.csv ({len(summary)} rows), all_loss_curves.png")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        {"first": run_first_and_tuned, "tuned": run_first_and_tuned, "final": run_final}[sys.argv[2]]()
    elif cmd == "csv":
        build()

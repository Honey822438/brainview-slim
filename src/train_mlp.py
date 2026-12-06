"""
train_mlp.py — Step 4: the MAIN model, a small neural network (MLP).

    2048 image features -> 1024 hidden units (ReLU, Dropout) -> 1700 brain-signal values

Supervised regression: the target is a continuous signal, so the loss is MSE
(mean squared error between predicted and real EEG).

Run:  python -m src.train_mlp --subject sub-01
Output: cache/mlp_sub01.pt, results/mlp_loss_sub01.png, entry in results/metrics.json
"""
import argparse
import copy
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from src import config
from src.data import concept_val_split, load_subject
from src.evaluate import save_metrics, score
from src.features import FEATURE_DIM, load_features

HIDDEN = 1024
BATCH = 256

# Settings we try (chosen on VALIDATION concepts only, never on the test set).
# The first attempt (lr 1e-3, weight decay 1e-2, dropout 0.4) overfitted after 1 epoch, because
# EEG is very noisy; Ridge also needed its strongest penalty. So the grid moves towards
# slower learning and much stronger regularisation.
#   lr           : learning rate, how big each weight update is
#   weight_decay : AdamW penalty that keeps weights small (same idea as Ridge's alpha)
#   in_dropout   : randomly hide some of the 2048 input features while training
#   dropout      : randomly switch off hidden units while training
# Both dropouts force the network to not rely on any single number -> less memorising.
GRID = [
    {"lr": lr, "weight_decay": wd, "in_dropout": ind, "dropout": 0.5}
    for lr in [1e-4, 1e-5]
    for wd in [1e-2, 1e-1, 1.0]
    for ind in [0.0, 0.5]
]
MAX_EPOCHS = 200    # upper limit; early stopping usually ends much sooner
PATIENCE = 10       # stop if validation loss has not improved for 10 epochs in a row


class EEGNet(nn.Module):
    def __init__(self, in_dropout: float = 0.0, dropout: float = 0.5,
                 in_dim: int = FEATURE_DIM, out_dim: int = config.N_TARGETS):
        # in_dim : size of the image feature vector (2048 for ResNet50, 768 for CLIP ViT-L/14, ...)
        # out_dim: 1700 for one person; 3400 = two people predicted at once from one shared hidden layer
        super().__init__()
        # Dropout layers have no weights, so the saved model works with any dropout setting.
        self.net = nn.Sequential(
            nn.Dropout(in_dropout),
            nn.Linear(in_dim, HIDDEN),
            nn.ReLU(),            # non-linearity: lets the network learn curved relationships
            nn.Dropout(dropout),
            nn.Linear(HIDDEN, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable numbers (weights + biases) in the network."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class Standardizer:
    """Mean/std scaling learned from training data only, applied to any data later."""

    def fit(self, a):
        self.mean, self.std = a.mean(0), a.std(0) + 1e-8
        return self

    def transform(self, a):
        return (a - self.mean) / self.std

    def inverse(self, a):
        return a * self.std + self.mean


def train(X_tr, Y_tr, X_va, Y_va, device, cfg, log=print, seed=config.SEED):
    """Train with early stopping. Returns the best model (by validation loss) and the loss history.
    seed sets the random start weights and batch order (different seeds -> slightly different MLPs)."""
    torch.manual_seed(seed)
    model = EEGNet(cfg["in_dropout"], cfg["dropout"], in_dim=X_tr.shape[1], out_dim=Y_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.MSELoss()

    Xtr, Ytr = torch.tensor(X_tr, device=device), torch.tensor(Y_tr, device=device)
    Xva, Yva = torch.tensor(X_va, device=device), torch.tensor(Y_va, device=device)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    history = {"train": [], "val": []}
    best_val, best_state, bad_epochs = np.inf, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        # --- one epoch = one pass over all training images, in shuffled mini-batches ---
        model.train()
        order = torch.randperm(len(Xtr), generator=gen).to(device)
        total = 0.0
        for start in range(0, len(Xtr), BATCH):
            idx = order[start:start + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), Ytr[idx])
            loss.backward()   # compute how each weight should change
            opt.step()        # change the weights a little
            total += loss.item() * len(idx)
        train_loss = total / len(Xtr)

        # --- check on validation concepts (no learning here) ---
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva), Yva).item()
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        log(f"  epoch {epoch:3d}: train loss {train_loss:.4f} | val loss {val_loss:.4f}")

        # --- early stopping: keep the best weights, stop when no progress for PATIENCE epochs ---
        if val_loss < best_val:
            best_val, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                log(f"  early stopping at epoch {epoch} (best epoch = {epoch - PATIENCE})")
                break
    model.load_state_dict(best_state)
    return model, history


def predict(model, x_scaler, y_scaler, X, device) -> np.ndarray:
    """Raw features in -> EEG (original units) out."""
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(x_scaler.transform(X), dtype=torch.float32, device=device)).cpu().numpy()
    return y_scaler.inverse(out)


def plot_history(history, out_file, subject):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, len(history["train"]) + 1), history["train"], label="training loss")
    ax.plot(range(1, len(history["val"]) + 1), history["val"], label="validation loss (unseen concepts)")
    best = int(np.argmin(history["val"])) + 1
    ax.axvline(best, color="grey", linestyle="--", label=f"best epoch ({best})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (standardised EEG)")
    ax.set_title(f"MLP training curve — {subject}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", default="sub-01", choices=config.SUBJECTS)
    args = parser.parse_args()
    np.random.seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.subject.replace("-", "")

    X_train, X_test = load_features("training"), load_features("test")
    _, Y_train, _, _ = load_subject(args.subject, "training")
    _, Y_test, _, _ = load_subject(args.subject, "test")
    tr, va = concept_val_split()

    # Scale inputs AND targets using training rows only (no information from validation/test leaks in).
    # Scaling the targets gives every electrode/time point equal weight in the loss.
    x_scaler = Standardizer().fit(X_train[tr])
    y_scaler = Standardizer().fit(Y_train[tr])
    f32 = lambda a: a.astype(np.float32)

    data = (f32(x_scaler.transform(X_train[tr])), f32(y_scaler.transform(Y_train[tr])),
            f32(x_scaler.transform(X_train[va])), f32(y_scaler.transform(Y_train[va])))

    n_params = count_parameters(EEGNet())
    print(f"[{args.subject}] MLP {FEATURE_DIM} -> {HIDDEN} -> {config.N_TARGETS} on {device}")
    print(f"  trainable parameters: {n_params:,}")
    print(f"  {len(tr)} train / {len(va)} validation images, max {MAX_EPOCHS} epochs, patience {PATIENCE}")

    # 1) Tuning: train once per setting, judge each on validation mean correlation
    #    (the same yardstick used to pick Ridge's alpha).
    print(f"  TUNING STARTED: {len(GRID)} settings")
    tuning = []
    for cfg in GRID:
        m, h = train(*data, device, cfg, log=lambda *_: None)  # silent: one summary line per setting
        val_r = score(predict(m, x_scaler, y_scaler, X_train[va], device), Y_train[va])["mean_pearson_r"]
        tuning.append({**cfg, "val_r": val_r, "epochs_run": len(h["val"]),
                       "best_epoch": int(np.argmin(h["val"])) + 1})
        print(f"    {cfg} -> val r {val_r:.4f}, epochs {len(h['val'])} (best {tuning[-1]['best_epoch']})")
    best_cfg = {k: v for k, v in max(tuning, key=lambda t: t["val_r"]).items() if k in GRID[0]}
    print(f"  best setting: {best_cfg}")

    # 2) Final training run with the chosen setting (printed epoch by epoch).
    print("  TRAINING STARTED (final model)")
    model, history = train(*data, device, best_cfg)
    epochs_run, best_epoch = len(history["val"]), int(np.argmin(history["val"])) + 1
    print(f"  TRAINING FINISHED: {epochs_run} epochs run, best epoch {best_epoch}")

    # Test once on the 200 unseen-concept images.
    metrics = score(predict(model, x_scaler, y_scaler, X_test, device), Y_test)
    metrics.update({"n_parameters": n_params, "epochs_run": epochs_run, "best_epoch": best_epoch,
                    "config": best_cfg})
    print(f"  TEST: mean r = {metrics['mean_pearson_r']:.4f}, "
          f"top-1 = {metrics['top1_accuracy']:.1%}, top-5 = {metrics['top5_accuracy']:.1%}")

    # Save the weights together with both scalers: the app needs all three to make a prediction.
    out = config.CACHE_DIR / f"mlp_{tag}.pt"
    torch.save({"state_dict": model.state_dict(), "config": best_cfg,
                "x_mean": x_scaler.mean, "x_std": x_scaler.std,
                "y_mean": y_scaler.mean, "y_std": y_scaler.std}, out)
    plot_history(history, config.RESULTS_DIR / f"mlp_loss_{tag}.png", args.subject)
    save_metrics(args.subject, "mlp", metrics)
    (config.RESULTS_DIR / f"mlp_tuning_{tag}.json").write_text(json.dumps(tuning, indent=2))
    print(f"  saved {out} and results/mlp_loss_{tag}.png")


if __name__ == "__main__":
    main()

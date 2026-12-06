"""
improve.py — experiments to improve the brain-signal model (between Step 5 and Step 6).

Golden rule: every choice is made on VALIDATION data (165 held-out training concepts = 1,650
images). The 200 test images are used ONCE, in the 'final' command, with the chosen setup.

Commands (run in this order, each one builds on the choices saved by the previous ones):
    python -m src.improve features   # extract CLIP + multi-layer ResNet50 features (+ mirrored images)
    python -m src.improve stage1     # 1. which image features are best?
    python -m src.improve stage2     # 2. retune Ridge and the MLP on those features
    python -m src.improve stage3     # 3. ensemble: average of Ridge and MLP
    python -m src.improve stage4     # 4. one model trained on both subjects together
    python -m src.improve stage5     # 5. test-time augmentation (image + mirrored image)
    python -m src.improve ceiling    # 6. noise ceiling: best score any model could reach
    python -m src.improve final      # train the best setup, check the test set once, save it

Every result is appended to results/improvement_log.json.
Choices between stages are stored in cache/improve_state.json.

Selection criterion: "image-specific r" (correlation after removing the average brain wave
that every image produces). Plain r is dominated by that shared wave (~0.9 even for a model
that ignores the image), so it cannot tell good models apart.
"""
import argparse
import json
import time
from functools import lru_cache

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src import config
from src import train_mlp as tm
from src.data import concept_val_split, image_paths, load_subject
from src.evaluate import score

FEAT_DIR = config.CACHE_DIR / "feats"
PRED_DIR = config.CACHE_DIR / "improve_preds"
LOG_FILE = config.RESULTS_DIR / "improvement_log.json"
STATE_FILE = config.CACHE_DIR / "improve_state.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Ridge penalty grid: 10 ... 10,000,000 in half-decade steps. Wider than before because the
# best penalty depends on how many features there are.
ALPHAS = np.logspace(1, 7, 13)

# MLP settings tried in stage 2 (earlier tuning showed weight decay hardly matters, while a
# low learning rate and input dropout matter a lot, so the grid focuses on those).
MLP_GRID = [{"lr": lr, "weight_decay": 1.0, "in_dropout": ind, "dropout": 0.5}
            for lr in [1e-4, 3e-5, 1e-5] for ind in [0.5, 0.7]]

SINGLE_FEATURES = ["resnet_last", "clip_b32", "clip_l14", "resnet_multi"]
RESNET_LAYERS = {"layer1": 4, "layer2": 4, "layer3": 2, "layer4": 1}  # layer -> pooling grid (g x g)
PCA_DIM = 512  # numbers kept per ResNet layer after PCA


# =========================================================================================
# Logging and saved choices
# =========================================================================================
def log_row(stage: str, experiment: str, subject: str, m: dict, **extra) -> None:
    """Print one result line and append it to results/improvement_log.json."""
    rows = json.loads(LOG_FILE.read_text()) if LOG_FILE.exists() else []
    rows.append({"stage": stage, "experiment": experiment, "subject": subject,
                 "split": extra.pop("split", "validation"),
                 "r": round(m["mean_pearson_r"], 4), "image_specific_r": round(m["image_specific_r"], 4),
                 "top1": round(m["top1_accuracy"], 4), "top5": round(m["top5_accuracy"], 4),
                 "chance_top1": round(m["chance_top1"], 5), "chance_top5": round(m["chance_top5"], 5),
                 **extra, "time": time.strftime("%Y-%m-%d %H:%M")})
    config.RESULTS_DIR.mkdir(exist_ok=True)
    LOG_FILE.write_text(json.dumps(rows, indent=2))
    print(f"  {experiment:<42} {subject}  r {m['mean_pearson_r']:.3f} | img-spec r {m['image_specific_r']:.3f}"
          f" | top-1 {m['top1_accuracy']:6.2%} | top-5 {m['top5_accuracy']:6.2%}")


def load_state() -> dict:
    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}


def save_state(**kw) -> None:
    STATE_FILE.write_text(json.dumps(load_state() | kw, indent=2))


def save_pred(key: str, pred: np.ndarray) -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(PRED_DIR / f"{key}.npy", pred.astype(np.float32))


def load_pred(key: str) -> np.ndarray:
    return np.load(PRED_DIR / f"{key}.npy")


# =========================================================================================
# Feature extraction
# =========================================================================================
class PathDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB"))


def clip_extractor(arch: str):
    """CLIP image encoder. CLIP learned images together with their text captions, so its
    features describe object MEANING well (the later part of the brain response)."""
    import open_clip
    # force_quick_gelu=True: the original OpenAI weights were trained with the "QuickGELU"
    # activation; without this flag open_clip uses plain GELU and the features come out wrong.
    model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained="openai", device=DEVICE,
                                                                 force_quick_gelu=True)
    model.eval()
    return preprocess, lambda x: model.encode_image(x)


def dino_extractor():
    """DINOv2 ViT-B/14: learned from 142 million images WITHOUT labels or captions, so its
    features describe visual structure (shape, parts, layout) rather than word meaning."""
    import timm
    model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
    model.eval().to(DEVICE)
    # 224 x 224 like the other networks (DINOv2 was first trained at 224 before a 518 fine-tune).
    cfg = timm.data.resolve_data_config({"input_size": (3, 224, 224), "crop_pct": 0.875}, model=model)
    return timm.data.create_transform(**cfg), lambda x: model(x)


def resnet_layers_extractor():
    """ResNet50 features from 4 depths. Early layers = edges/simple patterns (early EEG,
    ~100 ms), late layers = object parts and categories (later EEG)."""
    from torchvision.models import ResNet50_Weights, resnet50
    from torchvision.models.feature_extraction import create_feature_extractor
    weights = ResNet50_Weights.DEFAULT
    net = create_feature_extractor(resnet50(weights=weights), return_nodes={k: k for k in RESNET_LAYERS})
    net.eval().to(DEVICE)

    def run(x):
        out = net(x)
        # Average pooling to a small g x g grid keeps rough WHERE-information for early layers
        # (useful for early visual responses) while shrinking the numbers a lot.
        return {k: F.adaptive_avg_pool2d(out[k], g).flatten(1) for k, g in RESNET_LAYERS.items()}
    return weights.transforms(), run


@torch.no_grad()
def extract(transform, fn, split: str):
    """Run fn over all images of a split. Returns {name: (normal, mirrored)} arrays."""
    loader = DataLoader(PathDataset(image_paths(split), transform), batch_size=64, shuffle=False,
                        num_workers=4, pin_memory=True)
    out = {}
    for x in tqdm(loader, desc=split):
        x = x.to(DEVICE)
        for flip, xx in ((False, x), (True, x.flip(-1))):  # flip(-1) = mirror left/right
            res = fn(xx)
            res = res if isinstance(res, dict) else {"_": res}
            for k, v in res.items():
                out.setdefault(k, ([], []))[flip].append(v.float().cpu().numpy())
    return {k: (np.concatenate(a), np.concatenate(b)) for k, (a, b) in out.items()}


def feat_file(name: str, split: str, flip: bool) -> "Path":
    return FEAT_DIR / f"{name}_{split}{'_flip' if flip else ''}.npy"


def cmd_features():
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    for name, make in [("clip_b32", lambda: clip_extractor("ViT-B-32")),
                       ("clip_l14", lambda: clip_extractor("ViT-L-14")),
                       ("dinov2_b14", dino_extractor)]:
        if feat_file(name, "training", True).exists():
            print(f"{name}: cached"); continue
        transform, fn = make()
        for split in ["test", "training"]:
            normal, mirrored = extract(transform, fn, split)["_"]
            np.save(feat_file(name, split, False), normal)
            np.save(feat_file(name, split, True), mirrored)
            print(f"{name} {split}: {normal.shape}")

    if not feat_file("resnet_multi", "training", True).exists():
        from sklearn.decomposition import PCA
        transform, fn = resnet_layers_extractor()
        raw = {split: extract(transform, fn, split) for split in ["test", "training"]}
        pcas, parts = {}, {s: ([], []) for s in raw}
        for layer in RESNET_LAYERS:
            # PCA = keep the 512 directions in which the layer's numbers vary most.
            # Fitted on training images only (no EEG, no test images involved).
            pca = PCA(PCA_DIM, svd_solver="randomized", random_state=config.SEED)
            pca.fit(raw["training"][layer][0])
            pcas[layer] = pca
            print(f"  PCA {layer}: {raw['training'][layer][0].shape[1]} -> {PCA_DIM} numbers, "
                  f"keeps {pca.explained_variance_ratio_.sum():.0%} of the variation")
            for s in raw:
                for flip in (0, 1):
                    parts[s][flip].append(pca.transform(raw[s][layer][flip]).astype(np.float32))
        joblib.dump(pcas, FEAT_DIR / "resnet_multi_pca.joblib")
        for s in raw:
            for flip in (0, 1):
                np.save(feat_file("resnet_multi", s, bool(flip)), np.concatenate(parts[s][flip], axis=1))
                np.save(feat_file("resnet_last", s, bool(flip)), raw[s]["layer4"][flip])  # = original features
        print(f"resnet_multi: {np.load(feat_file('resnet_multi', 'training', False)).shape}")

    # Check: the re-extracted last layer must equal the features used so far.
    diff = np.abs(np.load(feat_file("resnet_last", "test", False)) - np.load(config.CACHE_DIR / "test_feats.npy")).max()
    print(f"resnet_last vs original cached features: max difference {diff:.1e} (should be ~0)")


def load_feat(name: str, split: str = "training", flip: bool = False) -> np.ndarray:
    """Load a feature set; 'a+b' means the two sets glued side by side."""
    return np.concatenate([np.load(feat_file(n, split, flip)) for n in name.split("+")], axis=1)


# =========================================================================================
# Data and models
# =========================================================================================
@lru_cache(maxsize=None)
def subject_data(subject: str):
    """Training EEG (16540, 1700), train/validation indices, and the average wave."""
    _, Y, _, _ = load_subject(subject, "training")
    tr, va = concept_val_split()
    generic = Y[tr].mean(0)  # average brain wave of the TRAIN part only
    return Y, tr, va, generic


def val_score(subject: str, pred: np.ndarray) -> dict:
    Y, _, va, generic = subject_data(subject)
    return score(pred, Y[va], generic)


class RidgePath:
    """
    Ridge regression solved with one eigen-decomposition, so predictions for MANY penalty
    values (alphas) cost almost nothing extra. Mathematically the same as sklearn's Ridge
    on standardised features: W = (X'X + alpha*I)^-1 X'Y.
    """

    def fit(self, X, Y):
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-8
        A = ((X - self.mx) / self.sx).astype(np.float64)
        self.my = Y.mean(0)
        self.s, self.V = np.linalg.eigh(A.T @ A)          # X'X = V diag(s) V'
        self.VtAtY = self.V.T @ (A.T @ (Y - self.my))     # V' X'Y
        return self

    def weights(self, alpha):
        return self.V @ (self.VtAtY / (self.s + alpha)[:, None])

    def predict(self, X, alpha):
        B = (X - self.mx) / self.sx
        return (B @ self.weights(alpha) + self.my).astype(np.float32)


def best_alpha(subjects, Xtr, Ytrs, Xva):
    """Fit Ridge per subject; pick the alpha with the best mean validation image-specific r."""
    paths = {s: RidgePath().fit(Xtr, Ytrs[s]) for s in subjects}
    best = None
    for a in ALPHAS:
        preds = {s: paths[s].predict(Xva, a) for s in subjects}
        crit = np.mean([val_score(s, preds[s])["image_specific_r"] for s in subjects])
        if best is None or crit > best[0]:
            best = (crit, a, preds)
    return float(best[1]), best[2]


def train_mlp(Xtr, Ytr, Xva, Yva, cfg, seed=config.SEED):
    """Train the MLP (with early stopping on validation). Returns predictions for Xva + info."""
    xs, ys = tm.Standardizer().fit(Xtr), tm.Standardizer().fit(Ytr)
    f32 = lambda a: a.astype(np.float32)
    model, hist = tm.train(f32(xs.transform(Xtr)), f32(ys.transform(Ytr)),
                           f32(xs.transform(Xva)), f32(ys.transform(Yva)), DEVICE, cfg, log=lambda *_: None,
                           seed=seed)
    pred = tm.predict(model, xs, ys, Xva, DEVICE)
    info = {"epochs_run": len(hist["val"]), "best_epoch": int(np.argmin(hist["val"])) + 1}
    return pred.astype(np.float32), info, (model, xs, ys)


def make_inputs(features: str, tta: str = "none"):
    """
    Training and validation inputs for the train/validation split.
    tta = 'none'  : normal images
          'test'  : train on normal images; validate on the average of normal + mirrored features
          'both'  : train AND validate on the average of normal + mirrored features
          'aug'   : train on normal + mirrored images as extra examples; validate on the average
    Returns Xtr, Xva, row_index (which EEG row each training input belongs to).
    """
    X = load_feat(features)
    _, tr, va, _ = subject_data(config.SUBJECTS[0])
    if tta == "none":
        return X[tr], X[va], tr
    Xf = load_feat(features, flip=True)
    avg = (X + Xf) / 2
    if tta == "test":
        return X[tr], avg[va], tr
    if tta == "both":
        return avg[tr], avg[va], tr
    if tta == "aug":
        return np.concatenate([X[tr], Xf[tr]]), avg[va], np.concatenate([tr, tr])
    raise ValueError(tta)


def own_offset(pred_avg, Y_avg_train, Y_subject_train):
    """
    A shared model trained on the AVERAGE of both people predicts the average person's basic
    wave. Each person's basic wave has its own shape (different heads/electrode positions),
    so we swap the shared average wave for this person's own average wave. The image-dependent
    part of the prediction stays shared.
    """
    return (pred_avg - Y_avg_train.mean(0) + Y_subject_train.mean(0)).astype(np.float32)


def run_setup(setup: dict, tta: str = "none"):
    """
    Validation predictions {subject: (1650, 1700)} for a full setup:
      features, model ('ridge' | 'mlp' | 'ensemble'), joint (one model for both subjects),
      alpha / cfg (per subject, or under key 'joint').
    """
    subjects = config.SUBJECTS
    Xtr, Xva, rows = make_inputs(setup["features"], tta)
    _, _, va, _ = subject_data(subjects[0])
    preds, info = {s: {} for s in subjects}, {}

    if setup["model"] in ("ridge", "ensemble"):
        if setup["joint"]:
            Yj = np.mean([subject_data(s)[0][rows] for s in subjects], axis=0)
            p = RidgePath().fit(Xtr, Yj).predict(Xva, setup["alpha"]["joint"])
            for s in subjects:
                preds[s]["ridge"] = own_offset(p, Yj, subject_data(s)[0][rows])
        else:
            for s in subjects:
                preds[s]["ridge"] = RidgePath().fit(Xtr, subject_data(s)[0][rows]).predict(Xva, setup["alpha"][s])

    if setup["model"] in ("mlp", "ensemble"):
        if setup["joint"]:
            # One shared hidden layer, one 1700-number output block per subject (3400 outputs).
            Ytr = np.concatenate([subject_data(s)[0][rows] for s in subjects], axis=1)
            Yva = np.concatenate([subject_data(s)[0][va] for s in subjects], axis=1)
            p, info["joint"], _ = train_mlp(Xtr, Ytr, Xva, Yva, setup["cfg"]["joint"])
            for k, s in enumerate(subjects):
                preds[s]["mlp"] = p[:, k * config.N_TARGETS:(k + 1) * config.N_TARGETS]
        else:
            for s in subjects:
                Y = subject_data(s)[0]
                preds[s]["mlp"], info[s], _ = train_mlp(Xtr, Y[rows], Xva, Y[va], setup["cfg"][s])

    out = {s: (np.mean([preds[s]["ridge"], preds[s]["mlp"]], axis=0) if setup["model"] == "ensemble"
               else preds[s][setup["model"]]) for s in subjects}
    return out, info


def mean_isr(preds: dict) -> float:
    """Mean validation image-specific r over both subjects (the selection criterion)."""
    return float(np.mean([val_score(s, p)["image_specific_r"] for s, p in preds.items()]))


# =========================================================================================
# Stages
# =========================================================================================
def cmd_stage1():
    """Which image features predict the brain signal best? (judged with Ridge: fast and stable)"""
    print("STAGE 1: image features (Ridge, alpha tuned on validation)")
    results = {}

    def try_features(name):
        Xtr, Xva, rows = make_inputs(name)
        alpha, preds = best_alpha(config.SUBJECTS, Xtr, {s: subject_data(s)[0][rows] for s in config.SUBJECTS}, Xva)
        for s, p in preds.items():
            log_row("1_features", f"Ridge on {name} ({Xtr.shape[1]} numbers)", s, val_score(s, p),
                    features=name, alpha=alpha)
        results[name] = mean_isr(preds)

    for name in SINGLE_FEATURES:
        try_features(name)
    # Combine the best single set with each of the others (glued side by side).
    ranked = sorted(SINGLE_FEATURES, key=results.get, reverse=True)
    for other in ranked[1:]:
        try_features(f"{ranked[0]}+{other}")
    # And the best two together with the third, in case three sources help further.
    try_features("+".join(ranked[:3]))

    best = max(results, key=results.get)
    print(f"  -> best features: {best} (mean validation image-specific r {results[best]:.4f})")
    save_state(features=best, stage1_scores=results)


def cmd_stage2():
    """Retune Ridge (alpha) and the MLP (learning rate, input dropout) on the chosen features."""
    st = load_state()
    feats = st["features"]
    print(f"STAGE 2: retune Ridge and MLP on {feats}")
    Xtr, Xva, rows = make_inputs(feats)
    alphas, cfgs = {}, {}
    for s in config.SUBJECTS:
        Y, _, va, _ = subject_data(s)
        alpha, p = best_alpha([s], Xtr, {s: Y[rows]}, Xva)
        alphas[s] = alpha
        save_pred(f"ridge_{s}", p[s])
        log_row("2_retune", f"Ridge (alpha={alpha:g})", s, val_score(s, p[s]), features=feats, alpha=alpha)

        best = None
        for cfg in MLP_GRID:
            pred, info, _ = train_mlp(Xtr, Y[rows], Xva, Y[va], cfg)
            isr = val_score(s, pred)["image_specific_r"]
            print(f"    MLP {cfg} -> img-spec r {isr:.4f}, epochs {info['epochs_run']} (best {info['best_epoch']})")
            if best is None or isr > best[0]:
                best = (isr, cfg, pred, info)
        cfgs[s] = best[1]
        save_pred(f"mlp_{s}", best[2])
        log_row("2_retune", f"MLP (lr={best[1]['lr']:g}, in_dropout={best[1]['in_dropout']})", s,
                val_score(s, best[2]), features=feats, config=best[1], **best[3],
                n_parameters=tm.count_parameters(tm.EEGNet(in_dim=Xtr.shape[1])))
    save_state(alpha=alphas, cfg=cfgs)


def cmd_stage3():
    """Ensemble: average Ridge and MLP predictions."""
    st = load_state()
    print(f"STAGE 3: ensemble (features {st['features']})")
    scores = {"ridge": [], "mlp": [], "ensemble": []}
    for s in config.SUBJECTS:
        r, m = load_pred(f"ridge_{s}"), load_pred(f"mlp_{s}")
        e = (r + m) / 2
        save_pred(f"ensemble_{s}", e)
        for name, p in [("ridge", r), ("mlp", m), ("ensemble", e)]:
            sc = val_score(s, p)
            scores[name].append(sc["image_specific_r"])
            if name == "ensemble":
                log_row("3_ensemble", "Ensemble = (Ridge + MLP) / 2", s, sc, features=st["features"])
    best = max(scores, key=lambda k: np.mean(scores[k]))
    print(f"  mean img-spec r: " + ", ".join(f"{k} {np.mean(v):.4f}" for k, v in scores.items()))
    print(f"  -> best model type: {best}")
    save_state(model=best, joint=False, best_val_isr=float(np.mean(scores[best])))


def cmd_stage4():
    """One model for both subjects (they saw the same images) vs. one model per subject."""
    st = load_state()
    feats = st["features"]
    print("STAGE 4: one shared model for sub-01 + sub-02")
    Xtr, Xva, rows = make_inputs(feats)
    # Ridge on the average of both subjects' EEG (alpha retuned for this target).
    Yavg = {"joint": np.mean([subject_data(s)[0][rows] for s in config.SUBJECTS], axis=0)}
    path = RidgePath().fit(Xtr, Yavg["joint"])
    best = max(ALPHAS, key=lambda a: mean_isr({s: own_offset(path.predict(Xva, a), Yavg["joint"],
                                                             subject_data(s)[0][rows])
                                               for s in config.SUBJECTS}))
    joint_alpha = float(best)
    setup_base = {"features": feats, "joint": True,
                  "alpha": {"joint": joint_alpha}, "cfg": {"joint": st["cfg"][config.SUBJECTS[0]]}}
    variants = {}
    for model in ["ridge", "mlp", "ensemble"]:
        if model == "ensemble":
            preds = {s: (variants["ridge"][s] + variants["mlp"][s]) / 2 for s in config.SUBJECTS}
        else:
            preds, info = run_setup(setup_base | {"model": model})
        variants[model] = preds
        label = {"ridge": f"Shared Ridge, average EEG + own wave (alpha={joint_alpha:g})",
                 "mlp": "Shared MLP, 2 output heads", "ensemble": "Shared ensemble"}[model]
        for s, p in preds.items():
            log_row("4_joint", label, s, val_score(s, p), features=feats)
    scores = {m: mean_isr(p) for m, p in variants.items()}
    best_joint = max(scores, key=scores.get)
    print(f"  shared models mean img-spec r: {scores} | best per-subject setup: {st['best_val_isr']:.4f}")
    if scores[best_joint] > st["best_val_isr"]:
        print(f"  -> shared model wins: {best_joint}")
        save_state(model=best_joint, joint=True, alpha=st["alpha"] | {"joint": joint_alpha},
                   cfg=st["cfg"] | {"joint": setup_base["cfg"]["joint"]}, best_val_isr=scores[best_joint])
    else:
        print("  -> per-subject models stay")
        save_state(alpha=st["alpha"] | {"joint": joint_alpha}, cfg=st["cfg"] | {"joint": setup_base["cfg"]["joint"]})


def cmd_stage5():
    """Test-time augmentation with the mirrored image, on the best setup so far."""
    st = load_state()
    setup = {k: st[k] for k in ["features", "model", "joint", "alpha", "cfg"]}
    desc = f"{'shared' if st['joint'] else 'per-subject'} {st['model']} on {st['features']}"
    print(f"STAGE 5: mirror-image augmentation on best setup ({desc})")
    labels = {"test": "TTA: average normal+mirror at test only",
              "both": "TTA: average normal+mirror in training and test",
              "aug": "Mirrors as extra training images + TTA"}
    scores = {"none": st["best_val_isr"]}
    for tta, label in labels.items():
        preds, _ = run_setup(setup, tta)
        for s, p in preds.items():
            log_row("5_tta", label, s, val_score(s, p), features=st["features"])
        scores[tta] = mean_isr(preds)
    best = max(scores, key=scores.get)
    print(f"  mean img-spec r: {scores} -> best: {best}")
    save_state(tta=best, best_val_isr=scores[best])


def split_half(reps: np.ndarray, generic: np.ndarray, n_splits: int = 20):
    """
    Noise ceiling from repeated viewings. reps: (n_images, n_reps, 1700).
    Split the repetitions into two random halves, average each half, and see how well one
    half predicts the other. Because each half has only half the data, we correct upward
    with the Spearman-Brown formula: reliability = 2r / (1 + r). A perfect model can at most
    reach sqrt(reliability), because the real average still contains some noise.
    """
    rng = np.random.default_rng(config.SEED)
    n_rep = reps.shape[1]
    rs, isrs, t1, t5 = [], [], [], []
    for _ in range(n_splits):
        perm = rng.permutation(n_rep)
        h1, h2 = reps[:, perm[:n_rep // 2]].mean(1), reps[:, perm[n_rep // 2:]].mean(1)
        m = score(h1, h2, generic)
        rs.append(m["mean_pearson_r"]); isrs.append(m["image_specific_r"])
        t1.append(m["top1_accuracy"]); t5.append(m["top5_accuracy"])
    sb = lambda r: 2 * r / (1 + r)
    return {"half_r": float(np.mean(rs)), "half_image_specific_r": float(np.mean(isrs)),
            "ceiling_r": float(np.sqrt(sb(np.mean(rs)))),
            "ceiling_image_specific_r": float(np.sqrt(sb(np.mean(isrs)))),
            "half_top1": float(np.mean(t1)), "half_top5": float(np.mean(t5))}


def raw_reps(subject: str, split: str) -> np.ndarray:
    d = np.load(config.eeg_file(subject, split), allow_pickle=True).item()["preprocessed_eeg_data"]
    return d.reshape(d.shape[0], d.shape[1], -1).astype(np.float32)


def cmd_ceiling():
    """Noise ceiling on validation (4 repeats) and test (80 repeats). Uses no model at all."""
    print("NOISE CEILING (split-half reliability, Spearman-Brown corrected)")
    st = load_state()
    out = {}
    for s in config.SUBJECTS:
        Y, tr, va, generic = subject_data(s)
        for split, reps in [("validation", raw_reps(s, "training")[va]), ("test", raw_reps(s, "test"))]:
            c = split_half(reps, generic)
            out[f"{s}_{split}"] = c
            print(f"  {s} {split:<10} ({reps.shape[1]} repeats): ceiling r {c['ceiling_r']:.3f}, "
                  f"ceiling img-spec r {c['ceiling_image_specific_r']:.3f}, "
                  f"half-vs-half top-1 {c['half_top1']:.1%} top-5 {c['half_top5']:.1%}")
        # The best validation model as a percentage of the validation ceiling.
        if "model" in st:
            key = {"ridge": "ridge", "mlp": "mlp", "ensemble": "ensemble"}[st["model"]]
            try:
                isr = val_score(s, load_pred(f"{key}_{s}"))["image_specific_r"]
                pct = isr / out[f"{s}_validation"]["ceiling_image_specific_r"]
                print(f"  {s}: best per-subject validation model reaches {pct:.0%} of the validation ceiling")
                out[f"{s}_validation"]["model_pct_of_ceiling"] = pct
            except FileNotFoundError:
                pass
    (config.RESULTS_DIR / "noise_ceiling.json").write_text(json.dumps(out, indent=2))
    rows = json.loads(LOG_FILE.read_text()) if LOG_FILE.exists() else []
    rows.append({"stage": "6_ceiling", "experiment": "Noise ceiling (split-half, Spearman-Brown)",
                 "values": out, "time": time.strftime("%Y-%m-%d %H:%M")})
    LOG_FILE.write_text(json.dumps(rows, indent=2))


FINAL_DIR = config.CACHE_DIR / "final"


def cmd_final():
    """Train the chosen setup, evaluate ONCE on the 200 test images, save it for the app."""
    st = load_state()
    print(f"FINAL: {st['features']} | model {st['model']} | shared {st['joint']} | TTA {st.get('tta', 'none')}")
    # This function implements the setup that won on validation (shared ensemble, no TTA).
    assert st["joint"] and st["model"] == "ensemble" and st.get("tta", "none") == "none", \
        "final step is written for the shared-ensemble setup; update it if validation chose another"
    subjects = config.SUBJECTS
    feats, alpha, cfg = st["features"], st["alpha"]["joint"], st["cfg"]["joint"]
    X, X_test = load_feat(feats), load_feat(feats, "test")
    Ys = {s: subject_data(s)[0] for s in subjects}
    _, tr, va, _ = subject_data(subjects[0])

    # Ridge: refit on ALL 16,540 training images (alpha already chosen on validation).
    Y_avg = np.mean([Ys[s] for s in subjects], axis=0)
    ridge = RidgePath().fit(X, Y_avg)
    ridge_test = {s: own_offset(ridge.predict(X_test, alpha), Y_avg, Ys[s]) for s in subjects}

    # MLP: shared hidden layer + one output block per subject; early stopping still needs the
    # validation concepts, so it trains on the other 90%.
    Ytr = np.concatenate([Ys[s][tr] for s in subjects], axis=1)
    Yva = np.concatenate([Ys[s][va] for s in subjects], axis=1)
    _, info, (model, xs, ys) = train_mlp(X[tr], Ytr, X[va], Yva, cfg)
    print(f"  MLP: {tm.count_parameters(model):,} trainable parameters, "
          f"{info['epochs_run']} epochs run, best epoch {info['best_epoch']}")
    p = tm.predict(model, xs, ys, X_test, DEVICE)
    mlp_test = {s: p[:, k * config.N_TARGETS:(k + 1) * config.N_TARGETS] for k, s in enumerate(subjects)}

    ceiling = json.loads((config.RESULTS_DIR / "noise_ceiling.json").read_text())
    old = json.loads((config.RESULTS_DIR / "metrics.json").read_text())
    final_metrics = {}
    print("  TEST SET (200 unseen concepts), checked once:")
    for s in subjects:
        _, Y_test, _, _ = load_subject(s, "test")
        generic = Ys[s].mean(0)
        ceil = ceiling[f"{s}_test"]["ceiling_image_specific_r"]
        # The old Step-5 Ridge for comparison (same test images, same metric definitions).
        o = old[s]["ridge"]
        log_row("7_final", "BEFORE: Ridge on ResNet50 last layer (Step 5)", s,
                {**o, "image_specific_r": o["image_specific_r"]}, split="test",
                pct_of_ceiling=round(o["image_specific_r"] / ceil, 3))
        for name, pred in [("Shared Ridge", ridge_test[s]), ("Shared MLP", mlp_test[s]),
                           ("FINAL: shared ensemble", (ridge_test[s] + mlp_test[s]) / 2)]:
            m = score(pred, Y_test, generic)
            m["pct_of_ceiling"] = m["image_specific_r"] / ceil
            log_row("7_final", f"{name} on {feats}", s, m, split="test",
                    pct_of_ceiling=round(m["pct_of_ceiling"], 3))
        final_metrics[s] = m | {"noise_ceiling_image_specific_r": ceil}
        print(f"    {s}: final model = {m['pct_of_ceiling']:.0%} of the noise ceiling "
              f"(before: {o['image_specific_r'] / ceil:.0%})")

    # Save everything the app needs (no raw dataset required).
    FINAL_DIR.mkdir(exist_ok=True)
    np.savez(FINAL_DIR / "ridge_shared.npz", mx=ridge.mx, sx=ridge.sx,
             W=ridge.weights(alpha).astype(np.float32),
             **{f"mean_{s}": Ys[s].mean(0) for s in subjects})
    torch.save({"state_dict": model.state_dict(), "x_mean": xs.mean, "x_std": xs.std,
                "y_mean": ys.mean, "y_std": ys.std, "config": cfg}, FINAL_DIR / "mlp_shared.pt")
    setup = {"features": feats, "subjects": subjects, "alpha": alpha, "mlp_config": cfg,
             "mlp_epochs_run": info["epochs_run"], "mlp_best_epoch": info["best_epoch"],
             "n_parameters_mlp": tm.count_parameters(model), "test_metrics": final_metrics}
    (FINAL_DIR / "setup.json").write_text(json.dumps(setup, indent=2))
    (config.RESULTS_DIR / "final_model_metrics.json").write_text(json.dumps(setup, indent=2))
    print(f"  saved model to {FINAL_DIR}")

    # Check: the app's photo -> prediction path must give the same numbers as above.
    from src.brain_model import BrainModel
    bm = BrainModel()
    img = Image.open(image_paths("test")[0])
    f = bm.features([img])
    print(f"  check features: max difference vs cached = {np.abs(f[0] - X_test[0]).max():.1e}")
    pr = bm.predict(f, subjects[0])
    ref = (ridge_test[subjects[0]][0] + mlp_test[subjects[0]][0]) / 2
    print(f"  check prediction: max difference = {np.abs(pr[0] - ref).max():.1e} (should be ~0)")


COMMANDS = {"features": cmd_features, "stage1": cmd_stage1, "stage2": cmd_stage2, "stage3": cmd_stage3,
            "stage4": cmd_stage4, "stage5": cmd_stage5, "ceiling": cmd_ceiling, "final": cmd_final}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=COMMANDS)
    args = parser.parse_args()
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    COMMANDS[args.command]()

"""
train_baseline.py — Step 3: the simple baseline, Ridge regression.

Ridge = linear regression with a penalty (alpha) that keeps the weights small. It is the
standard first model for "image features -> brain signal". The MLP must beat it to be worth it.

Run:  python -m src.train_baseline --subject sub-01
Output: cache/ridge_sub01.joblib and an entry in results/metrics.json
"""
import argparse

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.data import concept_val_split, load_subject
from src.evaluate import save_metrics, score
from src.features import load_features

# Candidate penalty strengths. CLAUDE.md lists 10..100000; 1e6 and 1e7 were added because
# 100000 won, i.e. the best value was at the edge of the grid.
ALPHAS = [10, 100, 1000, 10000, 100000, 1000000, 10000000]


def make_model(alpha: float):
    # StandardScaler: puts every one of the 2048 features on the same scale (mean 0, std 1),
    # so the Ridge penalty treats them fairly. It is fitted on training data only.
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", default="sub-01", choices=config.SUBJECTS)
    args = parser.parse_args()

    X_train, X_test = load_features("training"), load_features("test")
    _, Y_train, _, _ = load_subject(args.subject, "training")
    _, Y_test, _, _ = load_subject(args.subject, "test")

    # 1) Choose alpha on held-out training CONCEPTS (never on the test set).
    tr, va = concept_val_split()
    print(f"[{args.subject}] Ridge: {len(tr)} train / {len(va)} validation images")
    best_alpha, best_r = None, -np.inf
    for alpha in ALPHAS:
        model = make_model(alpha).fit(X_train[tr], Y_train[tr])
        r = score(model.predict(X_train[va]), Y_train[va])["mean_pearson_r"]
        print(f"  alpha={alpha:>6}: validation mean r = {r:.4f}")
        if r > best_r:
            best_alpha, best_r = alpha, r
    print(f"  best alpha = {best_alpha}")

    # 2) Refit on ALL training images with the chosen alpha, then test once.
    model = make_model(best_alpha).fit(X_train, Y_train)
    metrics = score(model.predict(X_test), Y_test)
    metrics["alpha"] = best_alpha
    print(f"  TEST: mean r = {metrics['mean_pearson_r']:.4f}, "
          f"top-1 = {metrics['top1_accuracy']:.1%}, top-5 = {metrics['top5_accuracy']:.1%}")

    out = config.CACHE_DIR / f"ridge_{args.subject.replace('-', '')}.joblib"
    joblib.dump(model, out)
    save_metrics(args.subject, "ridge", metrics)
    print(f"  saved {out}")


if __name__ == "__main__":
    main()

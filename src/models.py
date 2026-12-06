"""
models.py — load the trained brain-signal models from cache/ and use them.

Used by evaluate.py, the judge and the Streamlit app, so every part of the project
makes predictions in exactly the same way.
"""
import joblib
import numpy as np
import torch

from src import config
from src.train_mlp import EEGNet, Standardizer, predict as mlp_predict


def _tag(subject: str) -> str:
    return subject.replace("-", "")  # "sub-01" -> "sub01" (file-name style)


def load_ridge(subject: str):
    """The fitted scaler+Ridge pipeline saved by train_baseline.py."""
    return joblib.load(config.CACHE_DIR / f"ridge_{_tag(subject)}.joblib")


def load_mlp(subject: str):
    """Rebuild the MLP and its two scalers from the checkpoint saved by train_mlp.py."""
    ckpt = torch.load(config.CACHE_DIR / f"mlp_{_tag(subject)}.pt", map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w_in, w_out = ckpt["state_dict"]["net.1.weight"], ckpt["state_dict"]["net.4.weight"]
    # dropout values don't matter here (switched off when predicting); sizes are read from the weights
    model = EEGNet(in_dim=w_in.shape[1], out_dim=w_out.shape[0])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    x_scaler, y_scaler = Standardizer(), Standardizer()
    x_scaler.mean, x_scaler.std = ckpt["x_mean"], ckpt["x_std"]
    y_scaler.mean, y_scaler.std = ckpt["y_mean"], ckpt["y_std"]
    return model, x_scaler, y_scaler, device


def predict_eeg(model_name: str, subject: str, features: np.ndarray, _cache={}) -> np.ndarray:
    """
    Image features (n, 2048) -> predicted EEG (n, 1700) with the chosen model.
    _cache keeps loaded models in memory, so repeated calls don't reload files from disk.
    """
    key = (model_name, subject)
    if key not in _cache:
        _cache[key] = load_ridge(subject) if model_name == "ridge" else load_mlp(subject)
    m = _cache[key]
    if model_name == "ridge":
        return m.predict(features)
    model, xs, ys, device = m
    return mlp_predict(model, xs, ys, features, device)

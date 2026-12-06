"""
brain_model.py — SLIM version for Streamlit Community Cloud (CPU only, at most ~2.7 GB memory).

Differences from the full model (the full project keeps its original file):
* Only the two feature sets the brain JUDGE uses (CLIP ViT-B/32 and DINOv2 ViT-B/14) are loaded. The ResNet50 multi-layer
  set (only used for the plots' 250-650 ms windows) is dropped; those windows use the CLIP prediction instead.
  -> the judge scores are computed exactly as in the full app; only the plotted signal differs slightly.
* The 6 MLPs are stored in float16 (half the memory) and computed in float32 layer by layer.
* CLIP's text half is deleted after loading (the app only needs the image half).
* Pictures go through the networks one at a time (lower peak memory than a batch).
* The model files (cache/slim/, 137 MB) are downloaded on first start from a public link (MODELS_URL), because GitHub
  repositories should not hold large binary files.
"""
import gc
import io
import json
import os
import urllib.request
import zipfile

import numpy as np
import torch

from src import config
from src import train_mlp as tm
from src.improve import dino_extractor

SLIM_DIR = config.CACHE_DIR / "slim"
# Public download of the slim model files (a GitHub release asset of this repository); can be overridden.
MODELS_URL = os.environ.get("BRAINVIEW_MODELS_URL",
                            "https://github.com/Honey822438/brainview-slim/releases/download/models-v1/brainview_slim_models.zip")


def ensure_models():
    """Download and unpack cache/slim/ once, if it is not there yet."""
    if (SLIM_DIR / "setup.json").exists():
        return
    with urllib.request.urlopen(MODELS_URL, timeout=600) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(config.ROOT)   # the zip contains cache/slim/...
    del data
    gc.collect()


def release_memory():
    """Give memory that Python/PyTorch freed back to the operating system (glibc malloc_trim). On a server with a hard
    memory limit this keeps the resident size close to what is really in use. Does nothing where it is not available."""
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def clip_image_extractor():
    """CLIP ViT-B/32 image encoder only (same weights and settings as src/improve.clip_extractor); the text half is freed."""
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", force_quick_gelu=True)
    for part in ("transformer", "token_embedding", "ln_final"):
        setattr(model, part, None)
    model.eval()
    release_memory()
    return preprocess, lambda x: model.encode_image(x)


class _Scaler:
    """Saved mean/std scaling of one MLP (same maths as train_mlp.Standardizer)."""
    def __init__(self, mean, std):
        self.mean, self.std = mean, std


class BrainModel:
    def __init__(self):
        ensure_models()
        self.device = torch.device("cpu")
        self.setup = json.loads((SLIM_DIR / "setup.json").read_text())
        self.subjects = self.setup["eval_subjects"]
        self.train_subjects = self.setup["train_subjects"]
        self.windows, self.sets = self.setup["windows"], self.setup["sets"]
        self.step = self.setup["window_ms"] // 10
        self.extractors = {"clip_b32": clip_image_extractor(), "dinov2_b14": dino_extractor()}

        self.ridge, self.mlps = {}, {}
        for f in self.sets:
            r = np.load(SLIM_DIR / f"ridge_{f}.npz")
            self.ridge[f] = (r["mx"], r["sx"], r["W"], {s: r[f"mean_{s}"] for s in self.subjects})
            self.mlps[f] = []
            for seed in self.setup["seeds"]:
                ck = torch.load(SLIM_DIR / f"mlp_{f}_seed{seed}.pt", map_location="cpu", weights_only=False)
                sd = ck["state_dict"]
                net = tm.EEGNet(in_dim=sd["net.1.weight"].shape[1], out_dim=sd["net.4.weight"].shape[0]).half()
                net.load_state_dict(sd)   # weights stay float16 in memory
                net.eval()
                self.mlps[f].append((net, _Scaler(ck["x_mean"], ck["x_std"]), _Scaler(ck["y_mean"], ck["y_std"])))
                del ck, sd
        release_memory()

    @torch.no_grad()
    def features(self, images) -> dict:
        """List of PIL images -> {feature set: (n, d)}; one picture at a time to keep memory low."""
        out = {f: [] for f in self.sets}
        for im in images:
            im = im.convert("RGB")
            for f, (transform, fn) in self.extractors.items():
                out[f].append(fn(transform(im).unsqueeze(0)).float().numpy()[0])
        return {f: np.stack(v).astype(np.float32) for f, v in out.items()}

    @staticmethod
    @torch.no_grad()
    def _mlp(net, xs, ys, X, block):
        """Float16-stored MLP computed in float32, only this person's output block (faster, less memory)."""
        x = torch.tensor((X - xs.mean) / xs.std, dtype=torch.float32)
        l1, l2 = net.net[1], net.net[4]
        h = torch.relu(x @ l1.weight.float().T + l1.bias.float())
        out = (h @ l2.weight[block].float().T + l2.bias[block].float()).numpy()
        return out * ys.std[block] + ys.mean[block]

    def predict_sets(self, feats: dict, subject: str) -> dict:
        if subject == config.TYPICAL:
            each = [self.predict_sets(feats, s) for s in self.subjects]
            return {f: np.mean([e[f] for e in each], axis=0) for f in self.sets}
        k = self.train_subjects.index(subject)
        block = slice(k * config.N_TARGETS, (k + 1) * config.N_TARGETS)
        per_set = {}
        for f in self.sets:
            mx, sx, W, mean = self.ridge[f]
            ridge = ((feats[f] - mx) / sx) @ W + mean[subject]
            mlp = np.mean([self._mlp(net, xs, ys, feats[f], block) for net, xs, ys in self.mlps[f]], axis=0)
            per_set[f] = ((ridge + mlp) / 2).reshape(-1, config.N_CHANNELS, config.N_TIMES)
        return per_set

    def stitch(self, per_set: dict) -> np.ndarray:
        out = np.empty_like(next(iter(per_set.values())))
        for w, f in enumerate(self.windows):
            sl = slice(w * self.step, (w + 1) * self.step)
            out[:, :, sl] = per_set[f][:, :, sl]
        return out

    def predict(self, feats: dict, subject: str) -> np.ndarray:
        out = self.stitch(self.predict_sets(feats, subject))
        return out.reshape(len(out), -1).astype(np.float32)

    def predict_images(self, images, subject: str) -> np.ndarray:
        return self.predict(self.features(images), subject)

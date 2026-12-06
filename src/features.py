"""
features.py — Step 2: turn every image into 2048 numbers using a pretrained ResNet50.

WHY: our EEG model cannot learn "what an image looks like" from raw pixels with only 16,540
examples. ResNet50 was already trained on ~1.3 million ImageNet photos, so its second-to-last
layer gives a rich 2048-number summary of the shapes, textures and objects in a picture.
Our model (Ridge / MLP) then learns: these 2048 numbers -> the 1700-number brain signal.

We remove ResNet50's final layer (the one that picks 1 of 1000 ImageNet classes), because we
want the description of the image, not a class name.

Run from the project folder:
    python -m src.features            # extracts and caches train + test features
    python -m src.features --force    # recompute even if the cache files exist
Output: cache/train_feats.npy (16540, 2048) and cache/test_feats.npy (200, 2048).
"""
import argparse
from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50
from tqdm import tqdm

from src import config
from src.data import image_paths

# The exact pretrained weights we use (DEFAULT = IMAGENET1K_V2 in torchvision).
WEIGHTS = ResNet50_Weights.DEFAULT

# The preprocessing that MUST match how ResNet50 was trained:
# resize -> centre crop to 224x224 -> convert to numbers -> normalise colours with ImageNet averages.
TRANSFORM = WEIGHTS.transforms()

FEATURE_DIM = 2048


def get_device() -> torch.device:
    """Use the GPU if PyTorch can see it, otherwise fall back to the CPU (slower, same result)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)  # build the network only once, even if called many times (e.g. by the app)
def get_model() -> torch.nn.Module:
    """Pretrained ResNet50 with its final classification layer replaced by 'do nothing'."""
    model = resnet50(weights=WEIGHTS)
    # nn.Identity passes its input straight through, so the network now outputs the
    # 2048-number feature vector instead of 1000 class scores.
    model.fc = torch.nn.Identity()
    # eval() switches off training-only behaviour (dropout, batch-norm updates),
    # so the same image always gives exactly the same features.
    model.eval()
    return model.to(get_device())


class ImageFolderList(Dataset):
    """A tiny Dataset: give it a list of image paths, it returns preprocessed image tensors."""

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        # convert("RGB") makes sure grayscale or transparent images also have 3 colour channels.
        return TRANSFORM(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()  # we only read the network, never train it, so skip gradient bookkeeping (faster, less memory)
def extract_paths(paths, batch_size: int = 64, num_workers: int = 4) -> np.ndarray:
    """Features for many images. Returns (n_images, 2048) float32, in the same order as `paths`."""
    model, device = get_model(), get_device()
    # DataLoader loads and preprocesses images in 4 background processes (num_workers),
    # so the GPU never waits for the CPU to open JPEG files.
    # shuffle=False is essential: the output order must stay aligned with the EEG rows.
    loader = DataLoader(ImageFolderList(paths), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=(device.type == "cuda"))
    feats = []
    for batch in tqdm(loader, desc="ResNet50 features"):
        feats.append(model(batch.to(device)).cpu().numpy())
    return np.concatenate(feats).astype(np.float32)


@torch.no_grad()
def extract_one(pil_image: Image.Image) -> np.ndarray:
    """
    Features for ONE image (used by the app and the simplifier/judge).
    Same model and same preprocessing as the cached features, so the numbers are comparable.
    Returns shape (2048,).
    """
    x = TRANSFORM(pil_image.convert("RGB")).unsqueeze(0)  # unsqueeze adds the batch dimension: (1, 3, 224, 224)
    return get_model()(x.to(get_device())).cpu().numpy()[0].astype(np.float32)


@torch.no_grad()
def extract_many(pil_images, batch_size: int = 32) -> np.ndarray:
    """Features for a list of in-memory PIL images (e.g. all simplified versions of one photo)."""
    out = []
    for start in range(0, len(pil_images), batch_size):
        x = torch.stack([TRANSFORM(im.convert("RGB")) for im in pil_images[start:start + batch_size]])
        out.append(get_model()(x.to(get_device())).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def feature_file(split: str):
    return config.CACHE_DIR / ("train_feats.npy" if split == "training" else "test_feats.npy")


def load_features(split: str) -> np.ndarray:
    """Load cached features (run this module once first to create them)."""
    return np.load(feature_file(split))


def main():
    parser = argparse.ArgumentParser(description="Extract and cache ResNet50 features.")
    parser.add_argument("--force", action="store_true", help="recompute even if cache files exist")
    args = parser.parse_args()

    config.CACHE_DIR.mkdir(exist_ok=True)
    print(f"Device: {get_device()}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))

    # Images are the same for every subject, so features are computed once and shared.
    for split in ["test", "training"]:  # test first: small, so problems show up within seconds
        out = feature_file(split)
        if out.exists() and not args.force:
            print(f"{split}: cache exists, skipping ({out})")
            continue
        feats = extract_paths(image_paths(split))
        np.save(out, feats)
        print(f"{split}: saved {feats.shape} to {out}")

    # Sanity check 1: shapes as required in CLAUDE.md Step 2.
    train, test = load_features("training"), load_features("test")
    print(f"Shapes: train {train.shape}, test {test.shape}")

    # Sanity check 2: extract_one must give the same numbers as the batch pipeline,
    # otherwise the app would feed the model differently-made features.
    first_test = image_paths("test")[0]
    single = extract_one(Image.open(first_test))
    diff = np.abs(single - test[0]).max()
    print(f"extract_one vs cached (first test image): max difference = {diff:.2e} (should be ~0)")


if __name__ == "__main__":
    main()

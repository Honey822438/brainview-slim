"""
config.py — every path and constant of the project lives here.

Why one file: if a folder moves (as it did when /home filled up), we change it in ONE place
instead of hunting through every script.
"""
import os
from pathlib import Path

# Downloaded pretrained weights (CLIP etc.) go to the big / partition, NOT ~/.cache on the
# almost-full /home partition of the development machine. This is used ONLY if that folder exists and is writable,
# so on any other computer the normal default cache folders (~/.cache/...) are used.
# setdefault: a value the user sets themselves still wins.
_BIG_DISK = Path("/srv/brainview")
if _BIG_DISK.is_dir() and os.access(_BIG_DISK, os.W_OK):
    os.environ.setdefault("HF_HOME", str(_BIG_DISK / "hf_cache"))
    os.environ.setdefault("TORCH_HOME", str(_BIG_DISK / "torch_cache"))

# Project root = the folder that contains src/ (i.e. ~/brainview).
# Path(__file__) is this file; .parent is src/; .parent again is the project root.
ROOT = Path(__file__).resolve().parent.parent

# Raw dataset (THINGS-EEG2). data/ is a shortcut (symlink) to /srv/brainview/data.
DATA_DIR = ROOT / "data"
TRAIN_IMG_DIR = DATA_DIR / "training_images"
TEST_IMG_DIR = DATA_DIR / "test_images"
METADATA_FILE = DATA_DIR / "image_metadata.npy"

# Our own outputs.
CACHE_DIR = ROOT / "cache"      # features, trained models (*.npy, *.pt, *.joblib)
RESULTS_DIR = ROOT / "results"  # metrics and figures for the report / slides

# Participants we use (the dataset has 10; we use 2, see CLAUDE.md §4).
SUBJECTS = ["sub-01", "sub-02"]

# The app's default "person": the average of the predicted signals of both volunteers (both output heads of the shared model).
# Brains differ slightly, so the model has one output per volunteer; a normal user should not have to pick one.
TYPICAL = "typical"
VIEWER_NAMES = {TYPICAL: "Typical viewer (both)", "sub-01": "Volunteer 1", "sub-02": "Volunteer 2"}


def viewer_name(subject: str) -> str:
    """Friendly name shown in the app: 'sub-01' -> 'Volunteer 1', 'typical' -> 'Typical viewer (both)'."""
    return VIEWER_NAMES.get(subject, subject)

# EEG layout, verified by printing the files on 1 Dec 2026:
#   training: (16540 images, 4 repetitions, 17 channels, 100 time points)
#   test:     (200 images,  80 repetitions, 17 channels, 100 time points)
#   time points run from -0.2 s to 0.79 s in 10 ms steps (0 s = the moment the image appears).
N_CHANNELS = 17
N_TIMES = 100
N_TARGETS = N_CHANNELS * N_TIMES  # 1700 numbers the model must predict per image

# Fixed random seed so every run gives the same splits and results (reproducibility).
SEED = 42


def eeg_file(subject: str, split: str) -> Path:
    """Path to one subject's EEG file. split is 'training' or 'test'."""
    return DATA_DIR / subject / f"preprocessed_eeg_{split}.npy"

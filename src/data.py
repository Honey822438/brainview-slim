"""
data.py — Step 1: load the THINGS-EEG2 brain signals and pair each one with its image.

What comes out (for one subject and one split):
    X_paths : list of image file paths, one per image
    Y       : array (n_images, 1700) = the averaged brain signal for that image, flattened
              (17 channels x 100 time points laid out in one row)

Run it from the project folder:
    python -m src.data
It prints the shapes and saves results/example_pair.png (one image next to its EEG signal).
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")  # draw figures straight to files (no window needed)
import matplotlib.pyplot as plt
from PIL import Image

from src import config


def load_metadata() -> dict:
    """Load image_metadata.npy: the list that says which image belongs to which EEG row."""
    # The .npy file stores a Python dictionary; .item() unpacks it.
    return np.load(config.METADATA_FILE, allow_pickle=True).item()


def image_paths(split: str, meta: dict | None = None) -> list:
    """
    Build the full path of every image, in the SAME order as the EEG rows.

    The dataset guarantees that row i of the EEG array was recorded while the participant
    looked at image i of the metadata list, so keeping this order is what pairs them.
    """
    meta = meta if meta is not None else load_metadata()
    if split == "training":
        folder, concepts, files = config.TRAIN_IMG_DIR, meta["train_img_concepts"], meta["train_img_files"]
    elif split == "test":
        folder, concepts, files = config.TEST_IMG_DIR, meta["test_img_concepts"], meta["test_img_files"]
    else:
        raise ValueError("split must be 'training' or 'test'")
    # Image path = <folder>/<concept>/<file>, e.g. training_images/00001_aardvark/aardvark_01b.jpg
    return [folder / c / f for c, f in zip(concepts, files)]


def load_eeg(subject: str, split: str):
    """
    Load one subject's EEG and average over repetitions.

    Returns:
        eeg      : (n_images, 17, 100) float32, the average brain response per image
        ch_names : list of the 17 electrode names, in the file's own order
        times    : (100,) seconds relative to image onset (-0.2 ... 0.79)
    """
    raw = np.load(config.eeg_file(subject, split), allow_pickle=True).item()
    data = raw["preprocessed_eeg_data"]  # (images, repetitions, channels, times)

    # WHY average: each image was shown several times (4 in training, 80 in test).
    # Single EEG trials are very noisy; averaging keeps the part of the signal that
    # repeats every time (the real brain response) and cancels much of the random noise.
    eeg = data.mean(axis=1).astype(np.float32)  # float32 halves memory, plenty of precision

    return eeg, list(raw["ch_names"]), np.asarray(raw["times"])


def load_subject(subject: str, split: str):
    """
    The main function for later steps: images paired with flattened brain signals.

    Returns X_paths (list), Y (n_images, 1700), ch_names, times.
    """
    eeg, ch_names, times = load_eeg(subject, split)
    X_paths = image_paths(split)
    assert len(X_paths) == len(eeg), "image list and EEG rows must line up one-to-one"

    # WHY flatten: the model predicts one long row of 1700 numbers (17 ch x 100 t).
    # reshape keeps the order channel-by-channel, so we can always reshape back to (17, 100).
    Y = eeg.reshape(len(eeg), -1)
    return X_paths, Y, ch_names, times


def concept_val_split(val_fraction: float = 0.1, seed: int = config.SEED):
    """
    Split the TRAINING images into train / validation BY CONCEPT.

    WHY by concept: the real test set contains objects the model has never seen. If the
    10 images of "aardvark" were spread over train and validation, validation would be too
    easy (the model already saw aardvarks). Holding out whole concepts copies the real test.

    Returns two index arrays (into the 16,540 training rows): train_idx, val_idx.
    """
    concepts = np.asarray(load_metadata()["train_img_concepts"])
    unique = np.unique(concepts)
    rng = np.random.default_rng(seed)  # fixed seed -> same split every run
    val_concepts = rng.choice(unique, size=int(round(len(unique) * val_fraction)), replace=False)
    is_val = np.isin(concepts, val_concepts)
    return np.where(~is_val)[0], np.where(is_val)[0]


def concept_name(folder_name: str) -> str:
    """'00001_aircraft_carrier' -> 'aircraft_carrier' (drop the number in front)."""
    return folder_name.split("_", 1)[1]


def plot_example_pair(img_path, signal, ch_names, times, out_file, title=""):
    """Save a figure: the image on the left, its 17-channel brain signal on the right."""
    fig, (ax_img, ax_sig) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 2]})

    ax_img.imshow(Image.open(img_path).convert("RGB"))
    ax_img.set_title(title)
    ax_img.axis("off")

    t_ms = times * 1000  # seconds -> milliseconds, easier to read
    for ch in range(signal.shape[0]):
        ax_sig.plot(t_ms, signal[ch], linewidth=1, label=ch_names[ch])
    ax_sig.axvline(0, color="black", linestyle="--", linewidth=1)  # moment the image appeared
    ax_sig.text(5, ax_sig.get_ylim()[1] * 0.9, "image on", fontsize=8)
    ax_sig.set_xlabel("Time after image onset (ms)")
    ax_sig.set_ylabel("EEG amplitude (preprocessed units)")
    ax_sig.set_title("Average brain response, 17 electrodes over the visual cortex")
    ax_sig.legend(ncol=3, fontsize=7, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def main():
    config.RESULTS_DIR.mkdir(exist_ok=True)
    subject = "sub-01"

    # 1) Load both splits and print the shapes (the "done when" check of Step 1).
    X_train, Y_train, ch_names, times = load_subject(subject, "training")
    X_test, Y_test, _, _ = load_subject(subject, "test")
    print(f"Subject {subject}")
    print(f"  training: {len(X_train)} images, Y shape {Y_train.shape}")
    print(f"  test    : {len(X_test)} images, Y shape {Y_test.shape}")
    print(f"  channels: {ch_names}")
    print(f"  time    : {times[0]*1000:.0f} ms to {times[-1]*1000:.0f} ms, {len(times)} points")

    # 2) Check every image file really exists (catches wrong paths early).
    missing = [p for p in X_train + X_test if not p.exists()]
    print(f"  missing image files: {len(missing)}")

    # 3) Check that test concepts never appear in training (needed for a fair test).
    meta = load_metadata()
    train_c = {concept_name(c) for c in meta["train_img_concepts"]}
    test_c = {concept_name(c) for c in meta["test_img_concepts"]}
    print(f"  concepts: {len(train_c)} training, {len(test_c)} test, overlap = {len(train_c & test_c)}")

    # 4) Figure: first TEST image (80 repetitions averaged, so its signal is the cleanest).
    i = 0
    signal = Y_test[i].reshape(config.N_CHANNELS, config.N_TIMES)  # back to (17, 100)
    out = config.RESULTS_DIR / "example_pair.png"
    plot_example_pair(X_test[i], signal, ch_names, times, out,
                      title=f"Test image: {concept_name(meta['test_img_concepts'][i])}")
    print(f"  saved figure: {out}")


if __name__ == "__main__":
    main()

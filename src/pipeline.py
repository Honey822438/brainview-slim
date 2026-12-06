"""
pipeline.py — everything the app does for ONE picture (no Streamlit code here, so it can be tested on its own).

    picture -> [A] scene: ALL objects, position, size                   (scene.py)
            -> [B] simplified versions at the chosen electrode grid        (simplify.py)
            -> [C] brain judge: similarity of each version to the original (judge_lab.py, final tuned configuration)
            -> [D] checks: still recognised? object still in the right place?
            -> [E] simulated implant view of the recommended version       (phosphenes.py)

The recommended version is "brain-guided": the best of the 3 candidates in cfg["candidates"] according to the judge.
Everything needed at run time comes from cache/ (models, PCA, judge configuration, score scale); the raw dataset is not used.
"""
import json
from functools import lru_cache

import numpy as np
import torch
from PIL import Image, ImageOps

from src import config, judge, judge_lab, phosphenes, simplify
from src.scene import DEVICE, classifier, interpret, refindable_objects, solid_objects

APP_DIR = config.CACHE_DIR / "app"
MAX_SIDE = 512            # big photos are shrunk to this many pixels on the long side (speed; the networks use 224-518 anyway)
MIN_RELIABLE_GRID = 32    # below this our judge and recognition checks did not work in the tests
METHODS = ("Brain-guided", "Pixelated", "Edges", "No background")


@lru_cache(maxsize=1)
def judge_config() -> dict:
    return json.loads((APP_DIR / "judge_final_config.json").read_text())


@lru_cache(maxsize=1)
def score_scale() -> dict:
    """Median judge score of UNRELATED pictures per subject and grid: the level that counts as 0% similarity."""
    return json.loads((APP_DIR / "judge_null.json").read_text())


@lru_cache(maxsize=1)
def meta() -> dict:
    return json.loads((APP_DIR / "meta.json").read_text())


def prepare_image(image: Image.Image):
    """RGB, upright (phone photos carry a rotation flag), at most MAX_SIDE pixels, padded to a square. Returns (img, padded)."""
    img = ImageOps.exif_transpose(image).convert("RGB")
    if max(img.size) > MAX_SIDE:
        k = MAX_SIDE / max(img.size)
        img = img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.LANCZOS)
    if img.width == img.height:
        return img, False
    # Pad to a square with the picture's average colour instead of cropping: nothing is cut off and nothing moves
    # sideways, so "left" stays left. (The networks would otherwise centre-crop and ignore the sides.)
    side = max(img.size)
    fill = tuple(int(v) for v in np.asarray(img).reshape(-1, 3).mean(0))
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas, True


@torch.no_grad()
def _top5(images):
    """ImageNet top-5 (ids, names) for a list of images."""
    model, tf, cats = classifier()
    # SLIM: one picture at a time (lower peak memory on the cloud CPU)
    probs = torch.cat([model(tf(im.convert("RGB")).unsqueeze(0).to(DEVICE)).softmax(1).cpu() for im in images])
    top = probs.topk(5, 1)
    return top.indices.numpy(), [[cats[i] for i in row] for row in top.indices.numpy()], top.values.numpy()


def similarity_percent(r: float, subject: str, grid: int) -> float:
    """
    Judge correlation r -> 0..100%.  0% = no more similar to the original than an UNRELATED picture would be
    (the median score of unrelated pictures, measured on validation images), 100% = identical brain response.
    """
    base = score_scale()[f"{subject}_{grid}"]["median"]
    return float(100 * np.clip((r - base) / (1 - base), 0, 1))


def chance_level_percent(subject: str, grid: int) -> float:
    """Score (in %) that an UNRELATED picture reaches or beats in 5% of cases: below this, a similarity could be chance."""
    d = score_scale()[f"{subject}_{grid}"]
    return float(100 * np.clip((d["p95"] - d["median"]) / (1 - d["median"]), 0, 1))


def analyse(image: Image.Image, subject: str = "sub-01", grid: int = 32, open_vocab: bool = True) -> dict:
    """All detected objects are treated equally (no main object): candidates, 'No background' and the position check use all of them."""
    from src.experiment import detect_boxes, localisation_all  # imported here: experiment.py is only needed at run time

    cfg = judge_config()
    img, padded = prepare_image(image)
    scene = interpret(img, open_vocab=open_vocab)

    # [B] versions: three standard methods + the candidates the judge may choose from (Pixelated is both)
    base, cands = simplify.baselines(img, scene, grid), simplify.candidates(img, scene, grid)
    unique = {**base, **{n: cands[n] for n in cfg["candidates"]}}
    names = list(unique)
    ims = [unique[n] for n in names]

    # [C] brain judge (final tuned configuration)
    bm = judge.brain_model()
    feats = bm.features([img] + ims)
    E = judge_lab.predict_specific(bm, feats, subject, wanted=cfg["predictors"])
    r = dict(zip(names, map(float, judge_lab.make_scorer(cfg, subject)(E))))
    pick = max(cfg["candidates"], key=lambda n: r[n])       # brain-guided = best candidate by the judge

    # [D] checks, independent of the brain model
    ids, cls_names, probs = _top5([img] + ims)
    boxes = detect_boxes(ims)
    orig_boxes = [o["box"] for o in refindable_objects(scene)]
    info = {}
    for j, n in enumerate(names):
        iou, found = localisation_all(orig_boxes, boxes[j])
        info[n] = {"style": n, "image": unique[n], "judge_r": r[n], "judge_pct": similarity_percent(r[n], subject, grid),
                   "recognition": len(set(ids[j + 1]) & set(ids[0])) / 5, "top1_kept": bool(ids[0][0] in ids[j + 1]),
                   "top1_name": cls_names[j + 1][0], "iou": iou, "found_share": found,
                   "objects_found": None if found is None else int(round(found * len(orig_boxes))), "objects_total": len(orig_boxes)}
    methods = {"Brain-guided": info[pick], **{m: info[m] for m in ("Pixelated", "Edges", "No background")}}

    # predicted brain signal (original vs recommended) for the plot. The average response (the same for every picture) is
    # removed: it is large and would hide the differences; the judge compares exactly this picture-dependent part.
    eeg = bm.predict(feats, subject).reshape(-1, config.N_CHANNELS, config.N_TIMES) - judge.generic_wave(subject)

    warnings = []
    if grid < MIN_RELIABLE_GRID:
        warnings.append(f"Only {grid}x{grid} electrodes: in our tests the brain judge and the recognition check were NOT reliable below "
                        f"{MIN_RELIABLE_GRID}x{MIN_RELIABLE_GRID}. Treat the scores as a rough guide only.")
    if not scene["detected"]:
        warnings.append("No object of the detector's 80 everyday categories was found, so the whole picture is used as the 'object'. "
                        "The position check is not available for this picture.")
    if padded:
        warnings.append("The picture is not square, so it was padded to a square (nothing is cut off, positions are kept).")

    return {"image": img, "subject": subject, "grid": grid, "scene": {k: ([{a: b for a, b in o.items() if a != "mask"} | {"mask": None} for o in v] if k == "objects" else v)
                      for k, v in scene.items() if k not in ("mask", "all_mask")},
            "mask": scene["mask"], "object_mask": scene["all_mask"], "imagenet_original": list(zip(cls_names[0], map(float, probs[0]))),
            "methods": methods, "recommended_style": pick, "chose_pixelation": pick == "Pixelated",
            "eeg_original": eeg[0], "eeg_recommended": eeg[1 + names.index(pick)],
            "phosphene": phosphenes.render(unique[pick], grid), "phosphene_pixelated": phosphenes.render(unique["Pixelated"], grid),
            "warnings": warnings}


def picture_signal(image: Image.Image, subject: str) -> np.ndarray:
    """Predicted picture-specific brain signal (17 electrodes x 100 time points) of ONE picture; the average response is removed
    exactly as in analyse(). Light: only the brain model, no scene analysis (used for the comparison plot in the app)."""
    img, _ = prepare_image(image)
    bm = judge.brain_model()
    return bm.predict(bm.features([img]), subject).reshape(-1, config.N_CHANNELS, config.N_TIMES)[0] - judge.generic_wave(subject)

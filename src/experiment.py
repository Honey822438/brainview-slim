"""
experiment.py — Step 8: compare the simplification methods on the 200 TEST images (unseen concepts).

Methods:  Pixelated | Edges | No background | Brain-guided | Random candidate
    Brain-guided     = the candidate (of 12) with the highest judge score. Chosen with the judge of
                       ONE person (sub-01 = main result; sub-02 = replication, chosen with sub-02's judge).
    Random candidate = the average over all 12 candidates, i.e. what you get by choosing blindly.
                       (If brain-guided cannot beat this, the judge adds nothing.)

Three checks, per image and per method:
    1. Judge score     : brain similarity to the original (the method's own yardstick; brain-guided is
                         favoured here by construction because it is picked by exactly this score).
    2. Recognition     : overlap (0..1) between the ImageNet top-5 classes of the version and of the original.
                         Also: is the original's top-1 class still among the version's top-5?
                         Independent of the EEG model, so this is the fair check.
    3. Localisation    : IoU between the original's main-object box and the best-matching box that
                         Mask R-CNN finds in the version (0 if it finds nothing). Only images where an
                         object was found in the original count (the others have no box to compare).
Everything is repeated at two electrode grids (32 x 32 and 64 x 64). Intervals are 95% bootstrap
intervals over images; differences between methods are PAIRED (same images).

Run:  python -m src.experiment            computes (resumable, ~10-15 min) and writes the report files
      python -m src.experiment --report   only rebuilds tables/figures from the cached raw results
Output: results/step8_results.json, results/step8_table.md, results/step8_bars.png,
        results/step8_examples_grid32.png, results/step8_examples_grid64.png
"""
import argparse
import collections
import json
import pickle

import numpy as np
import torch
from PIL import Image

from src import config, judge, simplify
from src.data import concept_name, image_paths, load_metadata
from src.scene import DETECT_THRESHOLD, DEVICE, classifier, detector, interpret

GRIDS = (32, 64)
SUBJECTS = ("sub-01", "sub-02")   # sub-01 = main, sub-02 = replication
MAIN = "sub-01"
STANDARD = ("Pixelated", "Edges", "No background")
METHODS = ("Pixelated", "Edges", "No background", "Random candidate", "Brain-guided")
RAW_FILE = config.CACHE_DIR / "step8_raw.pkl"


# ---------------------------------------------------------------------------------------
# Independent checks
# ---------------------------------------------------------------------------------------
@torch.no_grad()
def top5_ids(images) -> np.ndarray:
    """ImageNet top-5 class ids for a list of images, shape (n, 5)."""
    model, tf, _ = classifier()
    x = torch.stack([tf(im.convert("RGB")) for im in images]).to(DEVICE)
    return model(x).topk(5, 1).indices.cpu().numpy()


@torch.no_grad()
def detect_boxes(images, batch: int = 1):  # SLIM: 1 picture at a time (Mask R-CNN on 7 pictures at once needs ~1.5 GB)
    """Boxes (any object class, confidence >= 0.5) found by Mask R-CNN in each image."""
    model, tf, _ = detector()
    out = []
    for s in range(0, len(images), batch):
        for r in model([tf(im.convert("RGB")).to(DEVICE) for im in images[s:s + batch]]):
            out.append(r["boxes"][r["scores"] >= DETECT_THRESHOLD].cpu().numpy())
    return out


def box_iou(a, b) -> float:
    """Intersection over union of two boxes (x1, y1, x2, y2): 1 = same box, 0 = no overlap."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def localisation(orig_box, boxes):
    """Best IoU between the original's box and any box found in the version (None if the original has no box)."""
    if orig_box is None:
        return None
    return max((box_iou(orig_box, b) for b in boxes), default=0.0)  # class-agnostic: grey blurry images often change label


def localisation_all(orig_boxes, boxes):
    """Treats ALL objects equally. For every object box of the original: the best IoU with any box found in the version.
    Returns (mean of those best IoUs, fraction of the original's objects re-found with IoU >= 0.5), or (None, None) if the
    original has no object box."""
    if not orig_boxes:
        return None, None
    best = [max((box_iou(o, b) for b in boxes), default=0.0) for o in orig_boxes]
    return float(np.mean(best)), float(np.mean([v >= 0.5 for v in best]))


# ---------------------------------------------------------------------------------------
# Computation (per image, resumable)
# ---------------------------------------------------------------------------------------
def process_image(path) -> dict:
    img = Image.open(path).convert("RGB")
    scene = interpret(img)
    ref5 = top5_ids([img])[0]
    orig_box = scene["box"] if scene["detected"] else None
    bm = judge.brain_model()
    entry = {"detected": scene["detected"], "label": scene["label"], "grids": {}}
    for g in GRIDS:
        vers = simplify.baselines(img, scene, g) | simplify.candidates(img, scene, g)
        names, ims = list(vers), list(vers.values())  # Pixelated, Edges, No background, then 11 more candidates
        feats = bm.features([img] + ims)              # features computed once, used for both people
        judge_r = {s: judge.scores_from_eeg(bm.predict(feats, s).reshape(-1, config.N_CHANNELS, config.N_TIMES), s)
                   for s in SUBJECTS}
        t5, boxes = top5_ids(ims), detect_boxes(ims)
        entry["grids"][g] = {"names": names, "v": {
            n: {"judge": {s: float(judge_r[s][i]) for s in SUBJECTS},
                "rec": len(set(t5[i]) & set(ref5)) / 5,
                "t1": bool(ref5[0] in t5[i]),
                "iou": localisation(orig_box, boxes[i])}
            for i, n in enumerate(names)}}
    return entry


def compute():
    paths = image_paths("test")
    raw = pickle.loads(RAW_FILE.read_bytes()) if RAW_FILE.exists() else {}
    for i, p in enumerate(paths):
        if i in raw:
            continue
        raw[i] = process_image(p)
        if (i + 1) % 10 == 0:
            RAW_FILE.write_bytes(pickle.dumps(raw))
            print(f"  {i + 1}/{len(paths)} images done", flush=True)
    RAW_FILE.write_bytes(pickle.dumps(raw))
    return raw


# ---------------------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------------------
def method_values(entry: dict, grid: int, subject: str, cand_names=None) -> dict:
    """For one image: {method: {metric: value}} (values may be None when undefined).
    cand_names: optional subset of candidates brain-guided may choose from (default: all 12)."""
    g = entry["grids"][grid]
    v, names = g["v"], g["names"]
    cand = list(cand_names) if cand_names else ["Pixelated"] + names[3:]  # the 12 candidates

    def metrics(n):
        d = v[n]
        out = {"judge": d["judge"][subject], "rec": d["rec"], "top1_kept": float(d["t1"]), "iou": d["iou"],
               "found": d["found"] if "found" in d else (None if d["iou"] is None else float(d["iou"] >= 0.5))}
        if "rec2" in d:  # second classifier (only in the final run)
            out |= {"rec2": d["rec2"], "top1_kept2": float(d["t1_2"])}
        return out

    out = {m: metrics(m) for m in STANDARD}
    pick = max(cand, key=lambda n: v[n]["judge"][subject])  # the judge's choice
    out["Brain-guided"] = metrics(pick) | {"pick": pick}
    allm = [metrics(n) for n in cand]
    out["Random candidate"] = {k: None if any(m[k] is None for m in allm) else float(np.mean([m[k] for m in allm]))
                               for k in allm[0]}
    return out


def boot_ci(x: np.ndarray, n: int = 5000, seed: int = config.SEED):
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def summarise(x) -> dict:
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "ci95": boot_ci(x), "n": int(len(x))}


METRICS = ("judge", "rec", "top1_kept", "iou", "found")


def aggregate(raw: dict, metrics=METRICS, cand_names=None) -> dict:
    res = {}
    for g in GRIDS:
        for s in SUBJECTS:
            per = [method_values(raw[i], g, s, cand_names) for i in sorted(raw)]
            block = {"methods": {}, "differences": {}, "picks": {}}
            for m in METHODS:
                block["methods"][m] = {}
                for k in metrics:
                    vals = [p[m][k] for p in per if p[m][k] is not None]
                    block["methods"][m][k] = summarise(vals)
            # Paired differences: Brain-guided minus another method, over images where both are defined.
            for other in ("Pixelated", "Random candidate"):
                block["differences"][f"Brain-guided - {other}"] = {}
                for k in metrics:
                    d = [p["Brain-guided"][k] - p[other][k] for p in per
                         if p["Brain-guided"][k] is not None and p[other][k] is not None]
                    block["differences"][f"Brain-guided - {other}"][k] = summarise(d)
            block["picks"] = dict(collections.Counter(p["Brain-guided"]["pick"] for p in per).most_common())
            res[f"grid {g} | {s}"] = block
    return res


def fmt(sm: dict, d: int = 3) -> str:
    half = (sm["ci95"][1] - sm["ci95"][0]) / 2
    return f"{sm['mean']:.{d}f} ±{half:.{d}f}"


def build_table(res: dict) -> str:
    cols = [("judge", "Judge r"), ("rec", "Recognition (top-5 overlap)"), ("top1_kept", "Original's top-1 kept"),
            ("iou", "Box IoU"), ("found", "Object found (IoU≥0.5)")]
    lines = []
    for key, block in res.items():
        lines += [f"**{key}** (mean ± half-width of the 95% interval)", "",
                  "| Method | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
        for m in METHODS:
            lines.append(f"| {'**' + m + '**' if m == 'Brain-guided' else m} | "
                         + " | ".join(fmt(block['methods'][m][k]) for k, _ in cols) + " |")
        lines += ["", "Paired differences (95% interval; if it contains 0, no real difference):", "",
                  "| Comparison | Judge r | Recognition | Box IoU |", "|---|---|---|---|"]
        for name, d in block["differences"].items():
            lines.append(f"| {name} | " + " | ".join(
                f"{d[k]['mean']:+.3f} [{d[k]['ci95'][0]:+.3f}, {d[k]['ci95'][1]:+.3f}]" for k in ("judge", "rec", "iou")) + " |")
        lines += ["", "Judge's picks: " + ", ".join(f"{k} {v}" for k, v in block["picks"].items()), "", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------
# Fixed colour per method in every figure (identity, not rank).
COLORS = {"Pixelated": "#f47230", "Edges": "#00b894", "No background": "#f2a600",
          "Random candidate": "#9c9c9c", "Brain-guided": "#257de0"}


def plot_bars(res: dict, out_file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("judge", "Judge score (brain similarity)"), ("rec", "Recognition (ImageNet top-5 overlap)"),
              ("iou", "Localisation (box IoU)")]
    fig, axes = plt.subplots(len(GRIDS), 3, figsize=(15, 8.5), squeeze=False)
    for row, g in zip(axes, GRIDS):
        block = res[f"grid {g} | {MAIN}"]["methods"]
        for ax, (k, title) in zip(row, panels):
            means = [block[m][k]["mean"] for m in METHODS]
            err = np.array([[block[m][k]["mean"] - block[m][k]["ci95"][0], block[m][k]["ci95"][1] - block[m][k]["mean"]]
                            for m in METHODS]).T
            bars = ax.bar(range(len(METHODS)), means, yerr=err, color=[COLORS[m] for m in METHODS], capsize=3,
                          edgecolor="none", width=0.7, error_kw={"ecolor": "#444444", "elinewidth": 1})
            ax.bar_label(bars, labels=[f"{v:.2f}" for v in means], padding=6, fontsize=8)
            ax.set_xticks(range(len(METHODS)), [m.replace(" ", "\n") for m in METHODS], fontsize=8)
            ax.set_ylim(0, max(np.array(means) + err[1]) * 1.18)
            ax.set_title(f"{title}\n{g}x{g} electrodes", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Step 8: 200 unseen test images, judge = sub-01. Bars = mean, whiskers = 95% interval over images.\n"
                 "Brain-guided wins the judge score by construction; recognition and localisation are the independent checks.",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out_file, dpi=140)
    plt.close(fig)


def plot_examples(raw: dict, grid: int, out_file, n_show: int = 6, cand_names=None, suptitle_extra: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paths, concepts = image_paths("test"), [concept_name(c) for c in load_metadata()["test_img_concepts"]]
    rng = np.random.default_rng(config.SEED)  # random sample (not hand-picked), fixed seed
    idx = sorted(rng.choice(len(paths), n_show, replace=False).tolist())
    cols = ["Original", "Pixelated", "Edges", "No background", "Random candidate", "Brain-guided"]
    fig, axes = plt.subplots(n_show, len(cols), figsize=(2.6 * len(cols), 3.3 * n_show))
    for row, i in zip(axes, idx):
        img = Image.open(paths[i]).convert("RGB")
        scene = interpret(img)
        vers = simplify.baselines(img, scene, grid) | simplify.candidates(img, scene, grid)
        mv = method_values(raw[i], grid, MAIN, cand_names)
        cand = list(cand_names) if cand_names else ["Pixelated"] + raw[i]["grids"][grid]["names"][3:]
        rand_name = cand[int(np.random.default_rng(i).integers(len(cand)))]  # one blind draw, for display
        for ax, col in zip(row, cols):
            ax.axis("off")
            if col == "Original":
                ax.imshow(img)
                ax.set_title(f"{concepts[i]}\n(object: {scene['label'] or 'none found'})", fontsize=8)
                continue
            name = rand_name if col == "Random candidate" else mv[col].get("pick", col)
            d = raw[i]["grids"][grid]["v"][name]
            ax.imshow(vers[name])
            iou = "n/a" if d["iou"] is None else f"{d['iou']:.2f}"
            shown = name if col in ("Brain-guided", "Random candidate") else ""
            ax.set_title(f"{col}{chr(10) + '(' + shown + ')' if shown else ''}\n"
                         f"judge {d['judge'][MAIN]:+.2f} · recog {d['rec']:.1f} · IoU {iou}", fontsize=7.5)
    fig.suptitle(f"Random sample of test images at {grid}x{grid} electrodes (judge = {MAIN}). "
                 "'Random candidate' column shows one blind draw; its table row is the average over all candidates." + suptitle_extra,
                 fontsize=10, y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.975))  # leave room at the top so the title does not cover the first row
    fig.savefig(out_file, dpi=110)
    plt.close(fig)


def report(raw: dict):
    res = aggregate(raw)
    (config.RESULTS_DIR / "step8_results.json").write_text(json.dumps(
        {"n_images": len(raw), "images_with_object_in_original": int(sum(r["detected"] for r in raw.values())),
         "grids": list(GRIDS), "main_subject": MAIN, "results": res}, indent=2))
    table = build_table(res)
    (config.RESULTS_DIR / "step8_table.md").write_text(table)
    print(table)
    plot_bars(res, config.RESULTS_DIR / "step8_bars.png")
    for g in GRIDS:
        plot_examples(raw, g, config.RESULTS_DIR / f"step8_examples_grid{g}.png")
    print("saved results/step8_results.json, step8_table.md, step8_bars.png, step8_examples_grid32/64.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="only rebuild tables and figures from cached results")
    args = ap.parse_args()
    report(pickle.loads(RAW_FILE.read_bytes()) if args.report else compute())

"""
experiment2.py — Step 8 v2: the FINAL test of the tuned judge. Run it ONCE, after the judge configuration
(results/judge_final_config.json) has been frozen on validation images.

What is new compared with experiment.py (Step 8 v1)
    * The judge uses the configuration chosen on validation (time window / weights / predictor / candidate subset).
    * A SECOND classifier (ConvNeXt-Tiny) measures recognition as well. It was never used during tuning, so it
      checks that the tuned judge did not merely learn ResNet50's taste (ResNet50 WAS the model-selection signal).
    * The old judge (v1) is evaluated side by side on exactly the same versions, so the two are comparable.
    * Scene step v4: COCO threshold 0.6, same-class duplicates merged, OWLv2 (broad everyday vocabulary) ON, uncertain objects
      flagged. The localisation reference = the objects found by COCO (the re-detector is COCO too).
    * Localisation now treats ALL detected objects equally: for each object of the original, the best box overlap (IoU) with
      any box found in the version; the score is the mean over objects ("Box IoU"), "found" = share with IoU >= 0.5.
    * RE-RUN (Dec 2026) after the scene rule changed (main object = confidence x area; "No background" keeps ALL detected
      objects). The judge configuration was NOT touched; everything (old judge, recognition, box IoU) is recomputed from
      scratch. The run with the old scene rule is kept in results/old_scene_rule/.

Run:  python -m src.experiment2            (computes, resumable, then writes tables and figures)
      python -m src.experiment2 --report   (rebuild tables and figures from the cached results)
Output: results/step8v2_results.json, step8v2_table.md, step8v2_bars.png, step8v2_examples_grid32/64.png
"""
import argparse
import json
import pickle
from functools import lru_cache

import numpy as np
import torch
from PIL import Image

from src import config, experiment as ex, judge, judge_lab, simplify
from src.data import image_paths
from src.scene import DEVICE, interpret, refindable_objects, solid_objects

RAW2 = config.CACHE_DIR / "step8v2_raw.pkl"
CFG = config.RESULTS_DIR / "judge_final_config.json"
METRICS2 = ("judge", "rec", "top1_kept", "rec2", "top1_kept2", "iou", "found")


@lru_cache(maxsize=1)
def classifier2():
    """ConvNeXt-Tiny (ImageNet): a different architecture and training recipe from ResNet50. Never used for tuning."""
    from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
    w = ConvNeXt_Tiny_Weights.DEFAULT
    return convnext_tiny(weights=w).eval().to(DEVICE), w.transforms()


@torch.no_grad()
def top5_ids2(images) -> np.ndarray:
    model, tf = classifier2()
    x = torch.stack([tf(im.convert("RGB")) for im in images]).to(DEVICE)
    return model(x).topk(5, 1).indices.cpu().numpy()


def process_image(path, scorers: dict) -> dict:
    """Everything is computed here (also the old judge, ResNet50 recognition and box IoU), so that the run is
    self-contained: it does not depend on Step 8 v1's cache (which was made with the old scene rule)."""
    img = Image.open(path).convert("RGB")
    scene = interpret(img)
    ref5, ref5b = ex.top5_ids([img])[0], top5_ids2([img])[0]
    orig_boxes = [o["box"] for o in refindable_objects(scene)]  # ALL detected objects count equally
    bm = judge.brain_model()
    entry = {"detected": scene["detected"], "label": scene["label"], "grids": {}}
    for g in ex.GRIDS:
        vers = simplify.baselines(img, scene, g) | simplify.candidates(img, scene, g)
        names, ims = list(vers), list(vers.values())
        feats = bm.features([img] + ims)
        old_judge = {s: judge.scores_from_eeg(bm.predict(feats, s).reshape(-1, config.N_CHANNELS, config.N_TIMES), s)
                     for s in ex.SUBJECTS}                            # the v1 judge, for the side-by-side comparison
        scores = {s: scorers[s](judge_lab.predict_specific(bm, feats, s)) for s in ex.SUBJECTS}
        t5, t5b, boxes = ex.top5_ids(ims), top5_ids2(ims), ex.detect_boxes(ims)
        v = {}
        for j, n in enumerate(names):
            rec = len(set(t5[j]) & set(ref5)) / 5
            v[n] = {"judge": {s: float(scores[s][j]) for s in ex.SUBJECTS},
                    "judge_v1": {s: float(old_judge[s][j]) for s in ex.SUBJECTS},
                    "rec": rec, "t1": bool(ref5[0] in t5[j]),
                    "iou": ex.localisation_all(orig_boxes, boxes[j])[0], "found": ex.localisation_all(orig_boxes, boxes[j])[1],
                    "rec2": len(set(t5b[j]) & set(ref5b)) / 5, "t1_2": bool(ref5b[0] in t5b[j])}
        entry["grids"][g] = {"names": names, "v": v}
    return entry


def compute() -> dict:
    cfg = json.loads(CFG.read_text())
    scorers = {s: judge_lab.make_scorer(cfg, s) for s in ex.SUBJECTS}
    raw = pickle.loads(RAW2.read_bytes()) if RAW2.exists() else {}
    paths = image_paths("test")
    for i, p in enumerate(paths):
        if i in raw:
            continue
        raw[i] = process_image(p, scorers)
        if (i + 1) % 10 == 0:
            RAW2.write_bytes(pickle.dumps(raw))
            print(f"  {i + 1}/{len(paths)} images done", flush=True)
    RAW2.write_bytes(pickle.dumps(raw))
    return raw


def old_judge_view(raw: dict) -> dict:
    """The same entries, but with the v1 judge scores in place of the tuned ones."""
    out = {}
    for i, e in raw.items():
        out[i] = {**e, "grids": {g: {"names": ge["names"], "v": {n: {**d, "judge": d["judge_v1"]} for n, d in ge["v"].items()}}
                                 for g, ge in e["grids"].items()}}
    return out


# ---------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------
# PRIMARY configuration (declared before the test run): tuned judge + the candidate set chosen by rule R5.
# The other brain-guided rows are reported for transparency only and cannot be selected afterwards.
PRIMARY = "Brain-guided: tuned judge + 3 candidates (PRIMARY)"
BARS = ("Pixelated", "Edges", "No background", "Random candidate (12)", "Brain-guided: old judge, 12",
        "Brain-guided: tuned judge, 12", PRIMARY)
COLORS = {**ex.COLORS, "Random candidate (12)": "#9c9c9c", "Brain-guided: old judge, 12": "#b9d3f5",
          "Brain-guided: tuned judge, 12": "#6aabf1", PRIMARY: "#257de0"}


def build(raw: dict, cfg: dict):
    prim = ex.aggregate(raw, METRICS2, cfg["candidates"])        # tuned judge, chosen candidate subset
    tuned12 = ex.aggregate(raw, METRICS2)                        # tuned judge, all 12 candidates
    old12 = ex.aggregate(old_judge_view(raw), METRICS2)          # old judge, all 12 candidates
    res = {}
    for key in prim:
        m = {n: prim[key]["methods"][n] for n in ("Pixelated", "Edges", "No background")}
        m["Random candidate (12)"] = tuned12[key]["methods"]["Random candidate"]
        m["Brain-guided: old judge, 12"] = old12[key]["methods"]["Brain-guided"]
        m["Brain-guided: tuned judge, 12"] = tuned12[key]["methods"]["Brain-guided"]
        m[PRIMARY] = prim[key]["methods"]["Brain-guided"]
        m["Random candidate (3, same set as primary)"] = prim[key]["methods"]["Random candidate"]
        res[key] = {"methods": m,
                    "differences": {"old judge, 12": old12[key]["differences"], "tuned judge, 12": tuned12[key]["differences"],
                                    "PRIMARY (tuned judge + 3 candidates)": prim[key]["differences"]},
                    "picks": {"old judge, 12": old12[key]["picks"], "tuned judge, 12": tuned12[key]["picks"],
                              "PRIMARY": prim[key]["picks"]}}
    return res


def fmt(sm, d=3):
    return f"{sm['mean']:.{d}f} ±{(sm['ci95'][1] - sm['ci95'][0]) / 2:.{d}f}"


def table(res: dict) -> str:
    cols = [("judge", "Judge r"), ("rec", "Recog. ResNet50 (used for tuning)"), ("rec2", "Recog. ConvNeXt (never tuned on)"),
            ("top1_kept2", "Top-1 kept (ConvNeXt)"), ("iou", "Box IoU")]
    lines = []
    for key, b in res.items():
        lines += [f"**{key}** (mean ± half-width of the 95% interval)", "",
                  "| Method | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
        for m, v in b["methods"].items():
            lines.append(f"| {'**' + m + '**' if m == PRIMARY else m} | " + " | ".join(fmt(v[k]) for k, _ in cols) + " |")
        lines += ["", "Paired differences (95% interval); 'blind' = random choice among the same candidates:", "",
                  "| Brain-guided variant | Comparison | Recog. ResNet50 | Recog. ConvNeXt | Box IoU |", "|---|---|---|---|---|"]
        for variant, diffs in b["differences"].items():
            for name, d in diffs.items():
                lines.append(f"| {variant} | {name.replace('Brain-guided - ', '').replace('Random candidate', 'blind choice')} | " + " | ".join(
                    f"{d[k]['mean']:+.3f} [{d[k]['ci95'][0]:+.3f}, {d[k]['ci95'][1]:+.3f}]" for k in ("rec", "rec2", "iou")) + " |")
        lines += [""] + [f"Picks, {k}: " + ", ".join(f"{n} {c}" for n, c in v.items()) for k, v in b["picks"].items()] + ["", ""]
    return "\n".join(lines)


def plot_bars(res: dict, out_file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("judge", "Judge score"), ("rec", "Recognition: ResNet50\n(was used for tuning)"),
              ("rec2", "Recognition: ConvNeXt\n(never used for tuning)"), ("iou", "Localisation (box IoU)")]
    labels = ["Pixel-\nated", "Edges", "No back-\nground", "Random\n(12)", "BG old\njudge, 12", "BG tuned\njudge, 12", "BG tuned\n+3 cand.\n(primary)"]
    fig, axes = plt.subplots(len(ex.GRIDS), 4, figsize=(20, 9), squeeze=False)
    for row, g in zip(axes, ex.GRIDS):
        block = res[f"grid {g} | {ex.MAIN}"]["methods"]
        for ax, (k, title) in zip(row, panels):
            means = [block[m][k]["mean"] for m in BARS]
            err = np.array([[block[m][k]["mean"] - block[m][k]["ci95"][0], block[m][k]["ci95"][1] - block[m][k]["mean"]]
                            for m in BARS]).T
            bars = ax.bar(range(len(BARS)), means, yerr=err, color=[COLORS[m] for m in BARS], capsize=3, width=0.72,
                          error_kw={"ecolor": "#444444", "elinewidth": 1})
            ax.bar_label(bars, labels=[f"{v:.2f}" for v in means], padding=5, fontsize=7.5)
            ax.set_xticks(range(len(BARS)), labels, fontsize=7)
            ax.set_ylim(0, max(np.array(means) + err[1]) * 1.18)
            ax.set_title(f"{title}\n{g}x{g} electrodes", fontsize=9.5)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Step 8 v2: 200 unseen test images, judge = sub-01. Bars = mean, whiskers = 95% interval over images. BG = brain-guided.\n"
                 "The tuned judge and the 3-candidate set were chosen on validation images only; ConvNeXt was never used for tuning.",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out_file, dpi=130)
    plt.close(fig)


def report(raw: dict):
    cfg = json.loads(CFG.read_text())
    res = build(raw, cfg)
    (config.RESULTS_DIR / "step8v2_results.json").write_text(json.dumps(
        {"judge_config": cfg, "n_images": len(raw), "grids": list(ex.GRIDS), "main_subject": ex.MAIN, "results": res}, indent=2))
    text = table(res)
    (config.RESULTS_DIR / "step8v2_table.md").write_text(text)
    print(text)
    plot_bars(res, config.RESULTS_DIR / "step8v2_bars.png")
    for g in ex.GRIDS:
        ex.plot_examples(raw, g, config.RESULTS_DIR / f"step8v2_examples_grid{g}.png", cand_names=cfg["candidates"],
                         suptitle_extra=" Tuned judge.")
    print("saved results/step8v2_results.json, step8v2_table.md, step8v2_bars.png, step8v2_examples_grid32/64.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    report(pickle.loads(RAW2.read_bytes()) if args.report else compute())

"""
scene.py — Step 6: scene interpretation. WHAT is the main object and WHERE is it?

Two pretrained networks (used as-is, not trained by us):
  1. Mask R-CNN (COCO, 80 object types): finds objects, gives a box, a confidence and an
     exact outline (mask). The mask is reused in Step 7 for "background removed".
  2. ResNet50 ImageNet classifier (1,000 object types): names the object even when it is not
     one of COCO's 80 types (e.g. "aardvark" is not in COCO). Also used in Step 8 to check
     whether a simplified image is still recognisable.

Scene step v2 (Dec 2026):
  * ALL detections with confidence >= 0.4 are kept (people included), each with its outline (mask), box, position, size.
    Overlapping detections of the same thing under different names (e.g. "baseball glove" 64% and 99%) are merged.
  * Optional second pass (src/openvocab.py, OWLv2): objects outside the 80 COCO types. Their outline is estimated with
    GrabCut inside the box; duplicates of objects Mask R-CNN already found are dropped.
  * (Since the "treat all objects equally" change the analysis no longer depends on a main object: the main object is only
    used for the one-line position/size summary of tests; the app shows a table of ALL objects and the dropdown only
    highlights one. The old text below describes how the "main" one is ranked.)
  * Main object = highest confidence x AREA (fraction of the picture covered by the outline): a big person beats a tiny
    ball. Surfaces (dining table, bed, couch, bench) rank last. The user can pick another main object in the app.
    (History: "largest object" picked the table under the object; "most confident" picked a 100%-sure tiny ball.)
  * scene["all_mask"] = union of the outlines of ALL detected objects except surfaces: used by "No background" and by
    the object-based brain-guided candidates, so person + ball both stay.

Run:  python -m src.scene      -> results/scene_examples.png + results/scene_stats.json
"""
import json
from functools import lru_cache

import numpy as np
import torch
from PIL import Image, ImageDraw

from src import config

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DETECT_THRESHOLD = 0.4   # threshold for RE-finding objects inside simplified versions (experiment.detect_boxes): lenient, blurry versions score lower
COCO_THRESHOLD = 0.6     # threshold for the objects of the ORIGINAL picture ('scene step v4'; before: 0.4/0.5): weak COCO guesses
                         # ('stop sign 58%' for a toy house) are dropped
UNCERTAIN_BELOW = 0.6    # an object below this confidence is shown as 'uncertain' (only OpenVocab objects can be: COCO starts at 0.6)
SAME_CLASS_IOU = 0.5     # two boxes of the same class overlapping more than this are one object
OWL_WINS_BELOW = 0.9     # when an OWLv2 box and a COCO box cover the same thing with DIFFERENT names, OWLv2's (more specific) name
                         # is used unless COCO is at least this sure
MAX_OPEN_VOCAB = 12      # at most this many open-vocabulary objects per picture (the most confident)
DUPLICATE_IOU = 0.7      # two detections overlapping more than this are the same object (the more confident one stays)
SURFACES = {"dining table", "bed", "couch", "bench", "desk", "table", "floor", "ground", "wall", "shelf"}  # (last 6: open-vocab names)  # things objects lie on, rarely the main object


@lru_cache(maxsize=1)
def detector():
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
    w = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    return maskrcnn_resnet50_fpn_v2(weights=w).eval().to(DEVICE), w.transforms(), w.meta["categories"]


@lru_cache(maxsize=1)
def classifier():
    from torchvision.models import ResNet50_Weights, resnet50
    w = ResNet50_Weights.DEFAULT
    return resnet50(weights=w).eval().to(DEVICE), w.transforms(), w.meta["categories"]


@torch.no_grad()
def classify(images, k: int = 5):
    """ImageNet top-k (name, probability) for each image in a list."""
    model, tf, names = classifier()
    x = torch.stack([tf(im.convert("RGB")) for im in images]).to(DEVICE)
    probs = model(x).softmax(1).cpu()
    top = probs.topk(k, dim=1)
    return [[(names[i], float(p)) for p, i in zip(ps, ids)] for ps, ids in zip(top.values, top.indices)]


def describe_position(box, width, height):
    """Box (x1, y1, x2, y2) -> 'left'/'centre'/'right' and a near/far proxy from its size."""
    cx = (box[0] + box[2]) / 2 / width
    side = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "centre"
    area = (box[2] - box[0]) * (box[3] - box[1]) / (width * height)
    # Bigger in the picture usually means closer to the camera (a rough proxy, not a measurement).
    size = "large (near)" if area > 0.3 else "medium" if area > 0.08 else "small (far)"
    return side, size, float(area), float(cx)


def rank_objects(objs):
    """Best main-object candidate first: non-surfaces by confidence x area, then surfaces the same way."""
    return sorted(objs, key=lambda o: (o["label"] in SURFACES, -o["score"] * o["area_fraction"]))


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def box_inside(a, b, frac: float = 0.8) -> bool:
    """True if at least `frac` of box a lies inside box b (a part of an object already found, e.g. 'banana' inside a banana)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return (a[2] - a[0]) * (a[3] - a[1]) > 0 and ix * iy / ((a[2] - a[0]) * (a[3] - a[1])) >= frac


def merge_duplicates(objs: list) -> list:
    """Most confident first; drop a later detection if (a) its box overlaps a kept one by more than DUPLICATE_IOU (same thing under
    another name), or (b) it has the SAME class as a kept one and overlaps it by more than SAME_CLASS_IOU, or lies (>= 85%) inside
    it while being weaker than 80% sure (a part of the same object, e.g. a second 'person' box inside the first)."""
    kept = []
    for o in sorted(objs, key=lambda o: -o["score"]):
        dup = False
        for k in kept:
            iou = box_iou(o["box"], k["box"])
            same = o["label"] == k["label"]
            if iou > DUPLICATE_IOU or (same and (iou > SAME_CLASS_IOU or (o["score"] < 0.8 and box_inside(o["box"], k["box"], 0.85)))):
                dup = True
                break
        if not dup:
            kept.append(o)
    return kept


def grabcut_mask(image: Image.Image, box) -> np.ndarray:
    """Rough outline of the object inside a box (OpenCV GrabCut). Falls back to the whole box if GrabCut fails."""
    import cv2
    arr = np.asarray(image.convert("RGB"))[..., ::-1].copy()
    H, W = arr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    rect_mask = np.zeros((H, W), bool)
    rect_mask[y1:y2, x1:x2] = True
    if x2 - x1 < 8 or y2 - y1 < 8:
        return rect_mask
    try:
        m = np.zeros((H, W), np.uint8)
        cv2.grabCut(arr, m, (x1, y1, x2 - x1, y2 - y1), np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_RECT)
        out = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)) & rect_mask
        return out if out.sum() > 0.1 * rect_mask.sum() else rect_mask  # a tiny result means GrabCut lost the object
    except cv2.error:
        return rect_mask


def _finish(o: dict, W: int, H: int) -> dict:
    side, size, _, _ = describe_position(o["box"], W, H)
    return o | {"position": side, "size": size, "area_fraction": float(o["mask"].mean()), "uncertain": bool(o["score"] < UNCERTAIN_BELOW)}


@torch.no_grad()
def interpret(image: Image.Image, main: int = 0, open_vocab: bool = True) -> dict:
    """
    Objects of a photo. Returns a dict:
      detected (bool), label, score, box (x1,y1,x2,y2 in pixels), mask (H x W bool or None) of the MAIN object,
      objects (ALL detections >= 0.4, best main-object candidate first; each: label, score, box, mask, area_fraction,
      position, size, source 'COCO' or 'open-vocab'), main (index of the main object in `objects`),
      all_mask (union of the outlines of all detected objects except surfaces; of the surfaces if nothing else was found),
      position ('left'/'centre'/'right'), size, area_fraction of the MAIN object, imagenet (top-5 names)
    main = which entry of `objects` is the main object (0 = the automatic choice).
    open_vocab = also run the OWLv2 second pass for objects outside the 80 COCO types.
    If nothing is detected, the whole image is used as the 'object' area.
    """
    image = image.convert("RGB")
    W, H = image.size
    model, tf, cats = detector()
    out = model([tf(image).to(DEVICE)])[0]
    keep = out["scores"] >= COCO_THRESHOLD
    result = {"imagenet": classify([image])[0]}
    objs = []
    if keep.any():
        boxes, scores = out["boxes"][keep].cpu().numpy(), out["scores"][keep].cpu().numpy()
        masks = (out["masks"][keep][:, 0] > 0.5).cpu().numpy()
        objs = [{"label": cats[int(out["labels"][keep][j])], "score": float(scores[j]), "box": [float(v) for v in boxes[j]],
                 "mask": masks[j], "source": "COCO"} for j in range(len(scores)) if masks[j].any()]
    objs = merge_duplicates(objs)
    if open_vocab:
        from src import openvocab
        names = [n.split(",")[0] for n, _ in result["imagenet"][:3]] + openvocab.BROAD
        found = []
        for d in openvocab.find(image, list(dict.fromkeys(names))):
            if (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) > 0.8 * W * H:
                continue  # 'objects' that are really the whole picture
            found.append(d | {"source": "open-vocab"})
        found = merge_duplicates(found)[:MAX_OPEN_VOCAB]
        coco = list(objs)  # compare OpenVocab boxes only with the COCO ones, never with each other

        def area(b):
            return (b[2] - b[0]) * (b[3] - b[1])
        for d in found:
            # same thing = boxes overlap (IoU > 0.5), or a COCO box lies (>= 80%) inside a not much bigger OpenVocab box
            # (a 'cell phone' box covering the tip of a 'pen')
            same_thing = [o for o in coco if box_iou(d["box"], o["box"]) > 0.5
                          or (box_inside(o["box"], d["box"], 0.8) and area(d["box"]) <= 4 * area(o["box"]))]
            if not same_thing:
                # a part of / the same as an object COCO found, under the same name: drop
                if any(o["label"] == d["label"] and box_inside(d["box"], o["box"]) for o in coco):
                    continue
                objs.append(d | {"mask": grabcut_mask(image, d["box"])})
            elif all(o["label"] != d["label"] for o in same_thing):
                # same place, different name: the more specific OpenVocab name wins unless COCO is very sure
                if all(o["score"] < OWL_WINS_BELOW for o in same_thing):
                    objs = [o for o in objs if o not in same_thing]
                    objs.append(d | {"mask": grabcut_mask(image, d["box"]), "replaced": [o["label"] for o in same_thing]})
        objs = merge_duplicates(objs)
    objs = rank_objects([_finish(o, W, H) for o in objs])
    result["objects"] = objs
    if objs:
        main = main if 0 <= main < len(objs) else 0
        o = objs[main]
        solid = [x for x in objs if x["label"] not in SURFACES] or objs
        result |= {"detected": True, "label": o["label"], "score": o["score"], "box": o["box"], "mask": o["mask"],
                   "main": main, "all_mask": np.any([x["mask"] for x in solid], axis=0)}
    else:
        result |= {"detected": False, "label": None, "score": 0.0, "box": [0.0, 0.0, float(W), float(H)],
                   "mask": None, "main": None, "all_mask": None}
    side, size, area, cx = describe_position(result["box"], W, H)
    return result | {"position": side, "size": size, "area_fraction": area, "centre_x": cx}


def object_names(scene: dict) -> list:
    """Readable names for the 'choose the main object' list: 'person 100% (largest)', 'sports ball 99%', ..."""
    return [f"{o['label']}{' (uncertain)' if o['uncertain'] else ''} {o['score']:.0%} ({o['area_fraction']:.0%} of picture)" for o in scene["objects"]]


def solid_objects(scene: dict) -> list:
    """All detected objects except surfaces (all of them if only surfaces were found): the objects the analysis works with."""
    objs = scene["objects"]
    return [o for o in objs if o["label"] not in SURFACES] or objs


def refindable_objects(scene: dict) -> list:
    """Objects whose position can be checked in a simplified version: the ones found by the COCO detector (the same detector
    looks for them again; it has no 'house' or 'pen' category, so open-vocabulary objects cannot be re-found by it)."""
    return [o for o in solid_objects(scene) if o.get("source") == "COCO"] if scene["detected"] else []


def draw(image: Image.Image, scene: dict, highlight: int | None = None) -> Image.Image:
    """Copy of the image with ALL detected objects boxed and labelled (blue = COCO detector, green = open-vocabulary).
    `highlight` = index into scene["objects"] of one object to draw thick and orange (display only; None = none)."""
    im = image.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    lw = max(2, im.width // 150)

    def label(box, text, colour, fg):
        d.rectangle([box[0], box[1], box[0] + 7 * len(text) + 8, box[1] + 16], fill=colour)
        d.text((box[0] + 4, box[1] + 2), text, fill=fg)

    if not scene["detected"]:
        label(scene["box"], f"no COCO object; ImageNet: {scene['imagenet'][0][0]}", (255, 140, 0), (0, 0, 0))
        d.rectangle(scene["box"], outline=(255, 140, 0), width=lw)
        return im
    for k in reversed(range(len(scene["objects"]))):  # highlighted one drawn last = on top
        if k == highlight:
            continue
        o = scene["objects"][k]
        d.rectangle(o["box"], outline=(60, 160, 255) if o.get("source") != "open-vocab" else (120, 220, 120), width=max(1, lw // 2))
        label(o["box"], f"{o['label']}{'?' if o['uncertain'] else ''} {o['score']:.0%}", (60, 160, 255) if o.get("source") != "open-vocab" else (120, 220, 120), (0, 0, 0))
    if highlight is not None and 0 <= highlight < len(scene["objects"]):
        o = scene["objects"][highlight]
        d.rectangle(o["box"], outline=(255, 140, 0), width=lw + 1)
        label(o["box"], f"{o['label']} {o['score']:.0%}", (255, 140, 0), (0, 0, 0))
    return im


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.data import concept_name, image_paths, load_metadata

    paths = image_paths("test")
    concepts = [concept_name(c) for c in load_metadata()["test_img_concepts"]]
    scenes = [interpret(Image.open(p)) for p in paths]
    n_det = sum(s["detected"] for s in scenes)
    stats = {
        "n_images": len(scenes),
        "detected_fraction": n_det / len(scenes),
        "positions": {k: sum(s["position"] == k for s in scenes) for k in ["left", "centre", "right"]},
        "sizes": {k: sum(s["size"] == k for s in scenes) for k in ["large (near)", "medium", "small (far)"]},
        "mean_detection_score": float(np.mean([s["score"] for s in scenes if s["detected"]])),
        "objects_per_image_mean": float(np.mean([len(solid_objects(s)) if s["detected"] else 0 for s in scenes])),
        "all_objects_positions": {k: sum(o["position"] == k for s in scenes if s["detected"] for o in solid_objects(s)) for k in ["left", "centre", "right"]},
        "all_objects_sizes": {k: sum(o["size"] == k for s in scenes if s["detected"] for o in solid_objects(s)) for k in ["large (near)", "medium", "small (far)"]},
        "coco_labels": {lab: sum(s["label"] == lab for s in scenes)
                        for lab in sorted({s["label"] for s in scenes if s["detected"]})},
        "per_image": [{"concept": c, "detected": s["detected"], "label": s["label"], "score": round(s["score"], 3),
                       "position": s["position"], "size": s["size"], "imagenet_top1": s["imagenet"][0][0]}
                      for c, s in zip(concepts, scenes)],
    }
    (config.RESULTS_DIR / "scene_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"Detected a COCO object (>= {DETECT_THRESHOLD:.0%}) in {n_det}/{len(scenes)} test images "
          f"({stats['detected_fraction']:.0%}); mean confidence {stats['mean_detection_score']:.0%}")
    print(f"positions: {stats['positions']} | sizes: {stats['sizes']}")
    print(f"ALL objects: {stats['objects_per_image_mean']:.1f} per image | positions {stats['all_objects_positions']} | sizes {stats['all_objects_sizes']}")
    for row in stats["per_image"][:12]:
        print(f"  {row['concept']:<18} -> {str(row['label']):<14} {row['score']:.2f} {row['position']:<7} "
              f"{row['size']:<13} ImageNet: {row['imagenet_top1']}")

    # Figure: 4 detected + 4 not detected examples.
    det = [i for i, s in enumerate(scenes) if s["detected"]][:4]
    nod = [i for i, s in enumerate(scenes) if not s["detected"]][:4]
    idx = det + nod
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.5))
    for ax, i in zip(axes.flat, idx):
        ax.imshow(draw(Image.open(paths[i]), scenes[i]))
        s = scenes[i]
        ax.set_title(f"{concepts[i]}\n{s['position']}, {s['size']}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Scene interpretation on unseen test images (top: object found, bottom: fallback to whole image)")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "scene_examples.png", dpi=130)
    print("saved results/scene_examples.png and results/scene_stats.json")


if __name__ == "__main__":
    main()

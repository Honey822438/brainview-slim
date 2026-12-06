"""
openvocab.py — second detection pass for objects OUTSIDE Mask R-CNN's 80 COCO categories.

OWLv2 (Google, via Hugging Face `transformers`, used as-is, not trained by us) finds objects that match
TEXT queries. We do not know in advance what is in a picture, so the queries are:
    * the ImageNet classifier's top-3 names for the picture (it knows 1,000 types, e.g. "aardvark", "bonnet"),
    * a short fixed list of broad everyday words (tool, clothing, toy, ...).
It gives boxes only; scene.py turns each box into a rough outline with GrabCut (OpenCV) and merges
duplicates of objects that Mask R-CNN already found.
ON by default since 'scene step v4' (switchable in the app): it is slower and needs ~0.8 GB more GPU memory.
"""
from functools import lru_cache

import torch
from PIL import Image

MODEL = "google/owlv2-base-patch16-ensemble"
# Broad list of everyday things (COCO has only 80 types: no house, pen, paper, hand, tree ...). "person" is left out on
# purpose (COCO is good at people). Surfaces (table, desk, shelf ...) are in the list but never become the 'main' thing.
BROAD = ["house", "building", "roof", "window", "door", "pen", "pencil", "paper", "document", "notebook", "hand",
         "laptop", "computer", "monitor", "keyboard", "mouse", "phone", "cup", "mug", "glass", "bottle", "plate", "bowl",
         "fork", "spoon", "knife", "food", "fruit", "vegetable", "bread", "car", "truck", "bus", "bicycle", "motorcycle",
         "boat", "airplane", "train", "tree", "flower", "plant", "animal", "dog", "cat", "bird", "horse", "cow", "sheep",
         "elephant", "bear", "fish", "insect", "chair", "table", "desk", "sofa", "bed", "shelf", "cabinet", "lamp",
         "clock", "book", "bag", "backpack", "suitcase", "umbrella", "hat", "shoe", "shirt", "jacket", "glasses", "watch",
         "toy", "ball", "doll", "teddy bear", "guitar", "piano", "musical instrument", "tool", "hammer", "scissors", "key",
         "box", "basket", "sign", "flag", "painting", "picture frame", "television", "remote control", "camera",
         "headphones", "wheel", "bridge", "tower", "fence", "statue"]
GENERIC = BROAD  # old name
THRESHOLD = 0.3   # (broad list, ~100 names)   OWLv2 scores are lower than Mask R-CNN's; 0.25 let in doubtful hits ('toy 29%' on a keyboard), 0.3 was chosen by looking at a few pictures
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def _load():
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    return Owlv2Processor.from_pretrained(MODEL), Owlv2ForObjectDetection.from_pretrained(MODEL).eval().to(DEVICE)


@torch.no_grad()
def find(image: Image.Image, names: list, threshold: float = THRESHOLD) -> list:
    """[{label, score, box (x1,y1,x2,y2 in pixels)}] for the text queries `names` (best first)."""
    proc, model = _load()
    image = image.convert("RGB")
    queries = [[f"a photo of a {n}" for n in names]]
    inp = proc(text=queries, images=image, return_tensors="pt").to(DEVICE)
    out = model(**inp)
    side = max(image.size)  # OWLv2 pads the picture to a square: boxes are relative to the padded square
    res = proc.post_process_grounded_object_detection(out, threshold=threshold, target_sizes=[(side, side)], text_labels=queries)[0]
    found = [{"label": t.removeprefix("a photo of a "), "score": float(sc), "box": [float(v) for v in b]}
             for sc, t, b in zip(res["scores"], res["text_labels"], res["boxes"])]
    return sorted(found, key=lambda d: -d["score"])

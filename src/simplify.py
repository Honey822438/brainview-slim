"""
simplify.py — Step 7a: make simplified versions of a photo for prosthetic vision.

EVERY method works at the SAME implant resolution (an electrode grid, e.g. 32 x 32). That grid is
a property of the hardware, so it is an input, never something a method may choose. (Our first
version let the brain-guided method choose among 16/24/32 grids: the judge simply always chose
the finest grid, and full-resolution baselines were unfairly favoured. Both are now fixed.)

Every output is an RGB image the same size as the input (blocky, grayscale), so the brain
model can score it.

Three standard methods (the "competition"):
    Pixelated     : the photo averaged down to the grid
    Edges         : Canny edge lines, then reduced to the grid
    No background : only the detected objects (Mask R-CNN outlines of ALL confident detections, e.g. person + ball),
                    then reduced to the grid

(Scene step v2: every object-based candidate uses ALL detected objects, see scene.py.)
Our method "Brain-guided" builds a small SET of candidates and the judge (judge.py) chooses the
best one. The candidates (all at the same grid):
    Pixelated         : plain pixelation, the SAME image as the standard method (so brain-guided can
                        only be worse than pixelation if the judge chooses badly)
    Silhouette        : the object as a solid white shape
    Outline           : only the object's border, drawn thick enough to survive the grid
    Outline+detail    : the border plus the edges found inside the object
    Contrast          : the object in grayscale with boosted contrast, background black
    Object+bg 15/30/50: like Contrast, plus the background as dim coarse blocks (3 strengths)
    Scene, bg 60/30%  : the WHOLE grayscale scene, background dimmed so the object stands out
    Scene + outline   : the whole scene with the object's border drawn bright
    Scene, contrast   : the whole scene with local contrast boosted (CLAHE)
  (The four "Scene" candidates were added after tests on 60 validation images showed that removing
   the background hurts: plain pixelation beat every object-only candidate.)

Same brightness and contrast for everybody: the first judge liked "Scene, contrast" mostly because it
had more contrast (it was picked for ~half of the images without being more recognisable). So the
LAST step for every version (standard methods and candidates alike) is `equalise`: its grayscale
mean and spread are set to those of the original photo. Nobody can win by being brighter/contrastier.

Fairness note (for the report): the judge picks the best of 12 candidates, so its score is
favoured by construction. The independent checks of Step 8 (ImageNet recognition, object
position) are the fair comparison.
"""
import cv2
import numpy as np
from PIL import Image

DEFAULT_GRID = 32
# How the small grid image is blown back up. BICUBIC = smooth, like real phosphenes (soft blobs of light).
# Hard NEAREST blocks add artificial edges that the networks react to; on 60 validation images
# smooth up-scaling made 32x32 versions far more recognisable (ImageNet top-5 overlap 0.03 -> 0.12).
UPSAMPLE = Image.BICUBIC
EQUALISE = True  # same brightness/contrast for all versions (switch off only to reproduce the old behaviour)


def pixelate(img: Image.Image, grid: int) -> Image.Image:
    """Grayscale, average over a grid x grid mosaic, blow back up to the original size."""
    small = img.convert("L").resize((grid, grid), Image.BOX)  # BOX = plain average of each block
    return small.resize(img.size, UPSAMPLE).convert("RGB")


def _from_gray(gray: np.ndarray) -> Image.Image:
    return Image.fromarray(np.stack([gray] * 3, axis=-1).astype(np.uint8))


def equalise(version: Image.Image, original: Image.Image) -> Image.Image:
    """
    Give `version` the same grayscale mean and standard deviation (= brightness and contrast) as the
    original photo. Values are clipped to 0..255, so for very sparse images (e.g. a thin outline) the
    spread can end up slightly lower than the target; this affects every method the same way.
    """
    if not EQUALISE:
        return version
    o = np.asarray(original.convert("L"), dtype=np.float32)
    v = np.asarray(version.convert("L"), dtype=np.float32)
    if v.std() < 1e-3:  # blank image: nothing to stretch, just match the brightness
        return _from_gray(np.full_like(v, o.mean()))
    out = (v - v.mean()) / v.std() * o.std() + o.mean()
    return _from_gray(np.clip(out, 0, 255).round())


def object_mask(img: Image.Image, scene: dict) -> np.ndarray:
    """True where the main object is. If nothing was detected, the whole image counts as the object."""
    if scene.get("mask") is not None and scene["mask"].shape == (img.height, img.width):
        return scene["mask"].astype(bool)
    return np.ones((img.height, img.width), dtype=bool)


def edges(img: Image.Image) -> Image.Image:
    """Canny edge detector: marks places where brightness changes sharply."""
    gray = cv2.GaussianBlur(np.asarray(img.convert("L")), (5, 5), 0)  # blur first: ignore tiny texture
    # Thresholds from the image's own median brightness, so dark and bright photos both work.
    med = float(np.median(gray))
    e = cv2.Canny(gray, int(max(0, 0.66 * med)), int(min(255, 1.33 * med)))
    # Thicken the 1-pixel lines a little, otherwise they vanish when the image is shrunk to 224 px.
    e = cv2.dilate(e, np.ones((3, 3), np.uint8))
    return _from_gray(e)


def all_objects_mask(img: Image.Image, scene: dict) -> np.ndarray:
    """True where ANY confidently detected object is (person AND ball, ...). Whole image if nothing was found."""
    m = scene.get("all_mask")
    if m is not None and m.shape == (img.height, img.width):
        return m.astype(bool)
    return object_mask(img, scene)


def no_background(img: Image.Image, scene: dict) -> Image.Image:
    """Everything that is a detected object stays; only the background is removed."""
    arr = np.asarray(img.convert("RGB"))
    return Image.fromarray(np.where(all_objects_mask(img, scene)[..., None], arr, 0).astype(np.uint8))


def baselines(img: Image.Image, scene: dict, grid: int = DEFAULT_GRID) -> dict:
    """The three standard methods, all reduced to the same electrode grid and equalised."""
    raw = {"Pixelated": pixelate(img, grid),
           "Edges": pixelate(edges(img), grid),
           "No background": pixelate(no_background(img, scene), grid)}
    return {name: equalise(v, img) for name, v in raw.items()}


# ---------------------------------------------------------------------------------------
# Brain-guided candidates
# ---------------------------------------------------------------------------------------
def _silhouette(img, mask, grid):
    return _from_gray(mask * 255)


def _border(img, mask, grid):
    """Object border, about 1.5 grid cells wide: thinner lines would vanish when reduced to the grid."""
    k = max(3, int(1.5 * img.width / grid))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((k, k), np.uint8)) > 0


def _outline(img, mask, grid):
    return _from_gray(_border(img, mask, grid) * 255)


def _outline_detail(img, mask, grid):
    inner = np.asarray(edges(img).convert("L")) > 0
    k = max(3, int(img.width / grid))  # thicken the inner edges to about one cell
    inner = cv2.dilate(inner.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    return _from_gray(((inner & mask) | _border(img, mask, grid)) * 255)


def _contrast_gray(img, mask):
    """Object in grayscale, its own brightness range stretched to 0..255, background 0."""
    gray = np.asarray(img.convert("L")).astype(np.float32)
    if mask.sum() < 10:
        return np.zeros_like(gray)
    lo, hi = np.percentile(gray[mask], [2, 98])
    out = np.clip((gray - lo) / max(hi - lo, 1.0), 0, 1) * 255
    return np.where(mask, out, 0)


def _contrast(img, mask, grid):
    return _from_gray(_contrast_gray(img, mask))


def _with_background(weight):
    def make(img, mask, grid):
        # Background as an 8 x 8 mosaic, dimmed: "something is there" without competing with the object.
        bg = np.asarray(pixelate(img, 8).convert("L")).astype(np.float32) * weight
        return _from_gray(np.where(mask, _contrast_gray(img, mask), bg))
    return make


def _gray(img):
    return np.asarray(img.convert("L")).astype(np.float32)


def _scene_dimmed(weight):
    def make(img, mask, grid):
        g = _gray(img)
        return _from_gray(np.where(mask, g, g * weight))  # object untouched, background darkened
    return make


def _scene_outline(img, mask, grid):
    return _from_gray(np.where(_border(img, mask, grid), 255, _gray(img)))


def _scene_contrast(img, mask, grid):
    # CLAHE = contrast boost applied tile by tile, so dark and bright regions are both enhanced.
    return _from_gray(cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(_gray(img).astype(np.uint8)))


_STYLES = {"Silhouette": _silhouette, "Outline": _outline, "Outline+detail": _outline_detail,
           "Contrast": _contrast, "Object+bg 15%": _with_background(0.15),
           "Object+bg 30%": _with_background(0.30), "Object+bg 50%": _with_background(0.50),
           "Scene, bg 60%": _scene_dimmed(0.6), "Scene, bg 30%": _scene_dimmed(0.3),
           "Scene + outline": _scene_outline, "Scene, contrast": _scene_contrast}


def candidates(img: Image.Image, scene: dict, grid: int = DEFAULT_GRID) -> dict:
    """The 12 brain-guided candidates (plain pixelation + 11 styles), all at the same grid and equalised."""
    img = img.convert("RGB")
    mask = all_objects_mask(img, scene)  # ALL detected objects (person + ball ...), not only the main one
    out = {"Pixelated": equalise(pixelate(img, grid), img)}  # identical to baselines()["Pixelated"]
    for name, make in _STYLES.items():
        out[name] = equalise(pixelate(make(img, mask, grid), grid), img)
    return out

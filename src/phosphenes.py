"""
phosphenes.py — Step 9: the simulated implant view ("phosphene" dots).

A visual implant has a grid of N x N electrodes. Each electrode that is switched on makes the person see one small
blob of light (a "phosphene"); a stronger current gives a brighter blob. So what a user sees is a pattern of N x N blobs,
not a photo. This module draws that pattern. It is a SIMULATION: no hardware, and real phosphenes are less regular.

How it works (own simple renderer; pulse2percept 0.11's API did not match its documentation, see report notes):
  1. Take the picture that is sent to the implant (made from the USER'S OWN photo).
  2. Cut it into N x N cells, one per electrode, and average the brightness inside each cell  -> electrode brightness
     (a brighter part of the picture gives a brighter dot; no automatic gain).
  3. Draw one soft round blob (a Gaussian) at the centre of every cell, with that brightness.
Because the blob of cell (row, col) is drawn at the centre of that same cell, an object on the left of the picture is drawn
on the left of the view (checked by `python -m src.phosphenes` and by src/test_position.py).

Run `python -m src.phosphenes` for the self-tests.
"""
import numpy as np
from PIL import Image

PHOSPHENE_COLOR = np.array([255, 214, 120], dtype=np.float32)  # warm yellow-white, like reported phosphene colours


def electrode_values(img: Image.Image, n: int, stretch: bool = False) -> np.ndarray:
    """(n, n) brightness 0..1 per electrode: the average grey level inside each cell of the picture.
    stretch=False (default): the dot is exactly as bright as its part of the picture. stretch=True (automatic gain) rescales darkest..brightest
    to 0..1; we do NOT use it by default because it flips the look of a picture depending on which extreme is darkest (background black at
    one grid size, bright at another)."""
    v = np.asarray(img.convert("L").resize((n, n), Image.BOX), dtype=np.float32) / 255.0  # BOX = plain average
    if stretch:
        lo, hi = v.min(), v.max()
        v = (v - lo) / (hi - lo) if hi - lo > 1e-6 else np.zeros_like(v)
    return v


def render_values(values: np.ndarray, size: int = 512, dot: float = 0.42, gamma: float = 1.0) -> np.ndarray:
    """
    Draw one Gaussian blob per electrode. values (n, n) in 0..1 -> brightness image (size, size) in 0..1.
    dot = blob radius as a fraction of the electrode spacing (0.42 = blobs just touch).
    """
    n = values.shape[0]
    spacing = size / n
    centres = (np.arange(n) + 0.5) * spacing                       # blob centres = cell centres (keeps positions)
    px = np.arange(size) + 0.5
    g = np.exp(-0.5 * ((px[:, None] - centres[None, :]) / (dot * spacing)) ** 2)  # (size, n): 1-D blob profile per column
    # A grid of identical blobs is separable: image = G_rows @ values @ G_cols^T (fast, no loop over electrodes).
    img = g @ values @ g.T
    return np.clip(img, 0, 1) ** gamma


def to_rgb(brightness: np.ndarray) -> Image.Image:
    return Image.fromarray((brightness[..., None] * PHOSPHENE_COLOR).clip(0, 255).astype(np.uint8))


def render(img: Image.Image, n: int, size: int = 512, dot: float = 0.42, stretch: bool = False) -> Image.Image:
    """The implant view of a picture with an n x n electrode grid (RGB image, black background)."""
    return to_rgb(render_values(electrode_values(img, n, stretch), size, dot))


def emphasise(img: Image.Image, mask, background: float = 0.55) -> Image.Image:
    """Dim everything outside the detected objects (mask, True = object) to `background` x its brightness, so objects look
    relatively brighter. Nothing moves: only brightness changes, so the objects keep their real positions."""
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    if mask is None or mask.shape != a.shape[:2] or not mask.any():
        return img
    return Image.fromarray(np.where(mask[..., None], a, a * background).round().astype(np.uint8))


def centroid(brightness: np.ndarray, background: float | None = None):
    """Brightness-weighted centre (x, y) as fractions 0..1 of the width/height, relative to the background level."""
    b = np.abs(brightness - (np.median(brightness) if background is None else background))
    ys, xs = np.mgrid[:b.shape[0], :b.shape[1]]
    # +0.5: a pixel's position is its CENTRE (pixel 0 spans 0..1), otherwise every reading is shifted by half a pixel
    return float((b * (xs + 0.5)).sum() / b.sum() / b.shape[1]), float((b * (ys + 0.5)).sum() / b.sum() / b.shape[0])


# ---------------------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------------------
def _disc(cx: float, cy: float, size: int = 256, r: float = 0.12) -> Image.Image:
    ys, xs = np.mgrid[:size, :size] / size
    return Image.fromarray((((xs - cx) ** 2 + (ys - cy) ** 2) < r ** 2).astype(np.uint8) * 255)


def self_test():
    ok = True
    print("Test 1: a bright disc at left / centre / right and top / bottom must stay there in the dot view")
    for n in (16, 32, 64):
        for label, (cx, cy) in {"left": (0.2, 0.5), "centre": (0.5, 0.5), "right": (0.8, 0.5), "top": (0.5, 0.2), "bottom": (0.5, 0.8)}.items():
            out = render_values(electrode_values(_disc(cx, cy), n), size=512)
            x, y = centroid(out, background=0.0)
            err = max(abs(x - cx), abs(y - cy))
            good = err < 0.5 / n + 0.01  # less than about half an electrode
            ok &= good
            if n == 32 or not good:
                print(f"   {n}x{n} {label:<6} disc at ({cx:.2f}, {cy:.2f}) -> dots centre ({x:.3f}, {y:.3f}), error {err:.3f} {'OK' if good else 'FAIL'}")
    print("Test 2: the brightest spot of every dot equals its electrode value (dots really come from the picture's cells)")
    rng = np.random.default_rng(0)
    v = rng.random((16, 16)).astype(np.float32)
    out = render_values(v, size=512, dot=0.30)  # small dots, so neighbours barely overlap
    sp = 512 / 16
    centres = out[(np.arange(16) * sp + sp / 2).astype(int)][:, (np.arange(16) * sp + sp / 2).astype(int)]
    corr = np.corrcoef(centres.ravel(), v.ravel())[0, 1]
    print(f"   correlation between dot brightness at the centres and the electrode values: {corr:.4f} {'OK' if corr > 0.99 else 'FAIL'}")
    ok &= corr > 0.99
    print("Test 3: a different picture gives a different view (not a fixed pattern)")
    a, b = electrode_values(_disc(0.3, 0.3), 32), electrode_values(_disc(0.7, 0.7), 32)
    different = np.abs(render_values(a) - render_values(b)).mean() > 0.01
    print(f"   mean difference between the two views: {np.abs(render_values(a) - render_values(b)).mean():.3f} {'OK' if different else 'FAIL'}")
    ok &= different
    print("ALL TESTS PASSED" if ok else "SOME TESTS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if self_test() else 1)

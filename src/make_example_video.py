"""
make_example_video.py — makes examples/banana_moving.mp4, the demo clip for the app's Video mode.
A SYNTHETIC clip (not a camera recording): the banana picture (examples/banana_centre.jpg, banana on a grey background) slides from the
left to the right of the frame with a small up-and-down bob, 4 seconds at 10 frames per second.
Usage: python -m src.make_example_video
"""
import math
from pathlib import Path

from PIL import Image

from src.video import encode_frames

ROOT = Path(__file__).resolve().parents[1]


def main(seconds: float = 4.0, fps: int = 10):
    base = Image.open(ROOT / "examples/banana_centre.jpg").convert("RGB")
    w, h = base.size
    n = int(seconds * fps)
    frames = []
    for i in range(n):
        t = i / (n - 1)
        dx = int((t - 0.5) * 0.56 * w)                 # banana centre moves from about 24% to 80% of the width
        dy = int(12 * math.sin(2 * math.pi * 1.5 * t * seconds / 4))  # gentle bob
        canvas = Image.new("RGB", (w, h), (128, 128, 128))
        canvas.paste(base, (dx, dy))
        frames.append(canvas)
    (ROOT / "examples/banana_moving.mp4").write_bytes(encode_frames(frames, fps))
    print("saved examples/banana_moving.mp4:", n, "frames,", seconds, "s")


if __name__ == "__main__":
    main()

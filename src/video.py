"""
video.py — "Video" mode of the app (a qualitative DEMO feature; it changes no reported number).

    video bytes -> sample frames at a low rate -> the SAME pipeline as for a picture (COCO scene step only, OWLv2 off for speed,
    versions, brain judge, recommended version, implant dots) -> a dots video + the brain similarity of the recommendation over time.

Why a low sampling rate: the pipeline needs about 1 s per frame. Defaults: about 5 frames per second, at most 50 frames, at most 10 seconds
of video (longer videos are cut after 10 s and the app says so).

Browsers only play H.264 mp4, and OpenCV cannot write it here, so videos are written with the ffmpeg that comes with the
`imageio-ffmpeg` package (libx264).
"""
import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image

MAX_SECONDS = 10.0
MAX_FRAMES = 50
TARGET_FPS = 5.0
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def read_video(data: bytes) -> dict:
    """
    Decode a video and pick the frames to analyse.
    Returns {frames: [PIL RGB], times: [seconds], fps: source fps, duration: seconds used, truncated: bool, sample_fps: float}.
    """
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(data); f.flush()
        cap = cv2.VideoCapture(f.name)
        if not cap.isOpened():
            raise ValueError("This file could not be opened as a video (try an mp4 with H.264).")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        full_duration = total / fps if total > 0 else MAX_SECONDS
        duration = min(full_duration, MAX_SECONDS)
        if duration <= 0:
            raise ValueError("The video seems to be empty.")
        sample_fps = min(TARGET_FPS, MAX_FRAMES / duration)
        n = max(1, int(duration * sample_fps))
        wanted = {int(round(i * fps / sample_fps)) for i in range(n)}
        frames, times, idx, last = [], [], 0, max(wanted)
        while idx <= last:
            if not cap.grab():
                break
            if idx in wanted:
                ok, bgr = cap.retrieve()
                if ok:
                    frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                    times.append(idx / fps)
            idx += 1
        cap.release()
    if not frames:
        raise ValueError("No frames could be read from this video.")
    return {"frames": frames, "times": times, "fps": fps, "duration": duration, "truncated": full_duration > MAX_SECONDS + 0.5,
            "sample_fps": sample_fps, "full_duration": full_duration}


def encode_frames(frames, fps: float) -> bytes:
    """List of equally sized PIL images -> H.264 mp4 bytes (browser-playable)."""
    w, h = frames[0].size
    w, h = w - w % 2, h - h % 2  # H.264 with yuv420p needs even sizes
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "out.mp4"
        cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", f"{fps:.4f}", "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
        raw = b"".join(np.asarray(f.convert("RGB").resize((w, h))).tobytes() for f in frames)
        subprocess.run(cmd, input=raw, check=True)
        return out.read_bytes()


def reencode_original(data: bytes, seconds: float = MAX_SECONDS, max_side: int = 480) -> bytes:
    """The uploaded video as browser-playable H.264 (first `seconds` seconds, longest side at most `max_side`), so any input format plays."""
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d) / "in.mp4", Path(d) / "out.mp4"
        src.write_bytes(data)
        vf = f"scale='if(gt(iw,ih),min({max_side},iw),-2)':'if(gt(iw,ih),-2,min({max_side},ih))'"
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(src), "-t", str(seconds), "-vf", vf, "-an", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
        return out.read_bytes()


def process(video: dict, subject: str, grid: int, progress=None) -> dict:
    """
    Run the picture pipeline on every sampled frame (COCO only). `progress(done, total)` is called after each frame.
    Returns {dots: [PIL] of the recommended version, dots_pixelated: [PIL] of plain pixelation (steadier), pct: [recommended brain similarity %],
    pct_pixelated: [...], style: [...], n_objects: [...], seconds: processing time}.
    """
    import time

    from src import phosphenes, pipeline  # imported here so that read/encode work without loading the models
    t0 = time.time()
    out = {"dots": [], "dots_pixelated": [], "pct": [], "pct_pixelated": [], "style": [], "n_objects": []}
    total = len(video["frames"])
    for i, frame in enumerate(video["frames"]):
        res = pipeline.analyse(frame, subject, grid, open_vocab=False)
        bg = res["methods"]["Brain-guided"]
        out["dots"].append(res["phosphene"]); out["dots_pixelated"].append(res["phosphene_pixelated"])
        out["pct"].append(bg["judge_pct"]); out["pct_pixelated"].append(res["methods"]["Pixelated"]["judge_pct"])
        out["style"].append(res["recommended_style"]); out["n_objects"].append(len(res["scene"]["objects"]))
        if progress:
            progress(i + 1, total)
    out["seconds"] = time.time() - t0
    return out

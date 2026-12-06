"""
app.py — BrainView: AI-Based Scene Interpretation and Encoding for Simulated Prosthetic Vision.

Run:  streamlit run app.py

Input -> model -> understandable result:
  a picture (your own or an example)  ->  the AI finds all objects, makes simplified versions, a brain-response model judges
  them  ->  a recommendation card with three scores, the predicted brain signal, and a simulated implant view (dots).
Everything the app needs at run time is in cache/ (models) and examples/; the raw dataset is not needed.
"""
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

from src import config, phosphenes, pipeline, style
from src.scene import draw, object_names

EXAMPLES = Path(__file__).parent / "examples"
RESULTS = config.RESULTS_DIR

st.set_page_config(page_title="BrainView", page_icon="🧠", layout="wide")
style.apply()  # the "Neural Pulse" look (src/style.py): appearance only
style.dark_plots()  # matplotlib figures in the same dark colours


# ---------------------------------------------------------------------------------------------
# Loading (cached: done once, not on every click)
# ---------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the AI models (once per start, usually a few seconds; the very first run on a new computer also downloads them)...")
def load_models():
    from src import judge
    from src.scene import classifier, detector
    judge.brain_model(); detector(); classifier()
    from src.brain_model import release_memory
    release_memory()
    pipeline.judge_config(); pipeline.score_scale(); pipeline.meta()
    return True


@st.cache_data(show_spinner=False, max_entries=6)
def run_analysis(image_bytes: bytes, subject: str, grid: int, open_vocab: bool = True) -> dict:
    res = pipeline.analyse(Image.open(io.BytesIO(image_bytes)), subject, grid, open_vocab)
    from src.brain_model import release_memory
    release_memory()  # SLIM: return freed memory to the system after each picture
    return res


def read_json(name: str):
    f = RESULTS / name
    return json.loads(f.read_text()) if f.exists() else None


# ---------------------------------------------------------------------------------------------
# Small display helpers
# ---------------------------------------------------------------------------------------------
def tick(ok):
    return "✓" if ok else "✗"


def score_lines(m: dict) -> str:
    """The three scores of one version, as short plain lines."""
    iou = ("n/a (no object found)" if m["iou"] is None else
           f"{m['objects_found']} of {m['objects_total']} objects re-found in place (mean box overlap {m['iou']:.2f})")
    return (f"**Brain similarity:** {m['judge_pct']:.0f}%  \n"
            f"**Still recognised:** {tick(m['top1_kept'])} ({round(m['recognition'] * 5)} of 5 top guesses shared)  \n"
            f"**Objects kept in place:** {iou}")


def brain_plot(res: dict):
    """Predicted picture-dependent brain response at three visual-cortex electrodes: original vs recommended."""
    meta = pipeline.meta()
    t, names = np.array(meta["times_ms"]), meta["ch_names"]
    chans = [c for c in ("Oz", "O1", "PO3") if c in names]
    fig, axes = plt.subplots(1, len(chans), figsize=(11, 2.9), sharey=True)
    for ax, c in zip(np.atleast_1d(axes), chans):
        k = names.index(c)
        ax.axvspan(*pipeline.judge_config()["scoring"]["window_ms"], color="#FFC83D", alpha=0.26, lw=0)
        ax.plot(t, res["eeg_original"][k], color=style.LINE_ORIGINAL, lw=2, label="original photo")
        ax.plot(t, res["eeg_recommended"][k], color=style.LINE_RECOMMENDED, lw=2.2, label="recommended version")
        ax.axvline(0, color=style.MUTED, ls="--", lw=1)
        ax.set_title(f"electrode {c}", fontsize=10)
        ax.set_xlabel("ms after the picture appears")
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("predicted brain signal\n(picture-dependent part)")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    return fig


@st.cache_data(show_spinner=False, max_entries=8)
def example_signal(name: str, subject: str):
    return pipeline.picture_signal(Image.open(EXAMPLES / f"{name}.jpg"), subject)


def compare_plot(res: dict, subject: str, uploaded_name: str | None):
    """Predicted Oz signal (picture-specific part) of the current picture next to two bundled examples, same axes."""
    meta = pipeline.meta()
    t, k = np.array(meta["times_ms"]), meta["ch_names"].index("Oz")
    others = [n for n in ("banana_centre", "football", "rooster") if n != uploaded_name and (EXAMPLES / f"{n}.jpg").exists()][:2]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.axhline(0, color="#3A4670", lw=1)
    ax.axvline(0, color=style.MUTED, ls="--", lw=1)
    for n, colour in zip(others, (style.LINE_OTHER_1, style.LINE_OTHER_2)):
        ax.plot(t, example_signal(n, subject)[k], color=colour, lw=1.8, label=n.replace("_", " "))
    ax.plot(t, res["eeg_original"][k], color=style.CYAN, lw=2.8, label="your picture")
    ax.set_xlabel("ms after the picture appears"); ax.set_ylabel("predicted signal at Oz")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------------------------
st.sidebar.title("🧠 BrainView")
mode = "Picture"  # SLIM cloud version: video mode is off (too slow and too much memory on a free CPU)
grid = st.sidebar.select_slider("Electrode grid (the implant's resolution)", options=[16, 24, 32, 48, 64], value=32,
                                help="An implant has N x N electrodes. More electrodes = more detail.")
if grid < pipeline.MIN_RELIABLE_GRID:
    st.sidebar.warning(f"Below {pipeline.MIN_RELIABLE_GRID}x{pipeline.MIN_RELIABLE_GRID} the brain judge and the recognition check were "
                       "NOT reliable in our tests. Scores are only a rough guide.")
open_vocab = False  # SLIM cloud version: the open-vocabulary detector (OWLv2, +0.8 GB) is off to fit the memory limit
bright_objects = st.sidebar.toggle("Make objects brighter in the implant view", value=False,
                                   help="Dims everything outside the detected objects so people and objects stand out in the dots. "
                                        "Positions do not change. Only the implant view (section 5) is affected.")
# Advanced (collapsed): normal users get the "typical viewer" (average of both volunteers) and never have to choose a person.
with st.sidebar.expander("Advanced"):
    subject = st.radio("Whose predicted brain signal?", [config.TYPICAL] + config.SUBJECTS, format_func=config.viewer_name,
                       help="Typical viewer = the average of both volunteers' predicted signals.")
    st.caption("Brains differ slightly, so the model has one output per volunteer; the default averages both.")
viewer = config.viewer_name(subject)  # friendly name used in all texts ("Volunteer 1", not "sub-01")
viewer_text = "the typical viewer (average of both volunteers)" if subject == config.TYPICAL else viewer  # for sentences
with st.sidebar.expander("How it works", expanded=True):
    st.markdown(
        "1. **Scene:** an AI finds all objects and where they are.\n"
        "2. **Versions:** the picture is simplified to the implant's few dots in several ways (pixelated, edges, object only, "
        "brain-guided).\n"
        "3. **Brain judge:** a neural network trained on real EEG predicts the brain signal a person would show for a picture. "
        "The version whose predicted signal is closest to the original's is *brain-guided*.\n"
        "4. **Checks:** is the object still recognised, and still in the same place?\n"
        "5. **Implant view:** each electrode becomes one dot of light.")
st.sidebar.caption("The brain model learned from EEG of **sighted** volunteers, so 'brain similarity' is only a proxy. "
                   "The implant view is a **simulation**; nobody who is blind was tested.")


# ---------------------------------------------------------------------------------------------
# Video mode (qualitative demo)
# ---------------------------------------------------------------------------------------------
def video_page():
    from src import video
    st.sidebar.info("Video mode uses the main detector only (the open-vocabulary option is off) to stay fast.")
    style.hero("BrainView · Video", "The same brain-guided pipeline, frame by frame, turned into a moving implant view.", "Qualitative demo")
    st.markdown("A short video goes through the **same pipeline as a picture**, frame by frame (a few frames per second, at most "
                f"{video.MAX_FRAMES} frames and {video.MAX_SECONDS:.0f} seconds; scene step with the main detector only, so it is fast). "
                "You get the dots video (a simulated implant view), the original next to it, and how the brain similarity of the recommended version changes over time.")
    src_choice = st.radio("Video", ["Example clip", "Upload my own"], horizontal=True)
    data, name = None, None
    if src_choice == "Example clip":
        clips = sorted(EXAMPLES.glob("*.mp4"))
        if not clips:
            st.error("No example clip found in examples/.")
            st.stop()
        name = st.selectbox("Example", [c.stem.replace("_", " ") for c in clips])
        data = (EXAMPLES / f"{name.replace(' ', '_')}.mp4").read_bytes()
        st.caption("The example clip is synthetic (not a camera recording): the banana picture slides from the left to the right of the frame.")
    else:
        up = st.file_uploader("Upload a short video (mp4 with H.264 works best; longer than 10 s is cut)", type=["mp4", "mov", "m4v", "avi", "webm"])
        if up is not None:
            data, name = up.getvalue(), up.name
    if data is None:
        st.info("Choose the example clip, or upload a video, to start.")
        return
    try:
        vid = video.read_video(data)
    except Exception as e:
        st.error(f"Sorry, this video could not be read: {e}")
        return
    n = len(vid["frames"])
    st.write(f"**{n} frames** will be analysed ({vid['sample_fps']:.1f} per second over {vid['duration']:.1f} s)"
             + (f"; the video is {vid['full_duration']:.1f} s long, so only the **first {video.MAX_SECONDS:.0f} s** are used." if vid["truncated"] else "."))
    key = (hash(data), subject, grid)
    if st.button(f"Process video ({viewer}, {grid}x{grid} electrodes)", type="primary"):
        load_models()
        bar = st.progress(0.0, text="Starting ...")
        res = video.process(vid, subject, grid, lambda i, total: bar.progress(i / total, text=f"Frame {i} of {total}"))
        bar.empty()
        with st.spinner("Writing the videos ..."):
            res["video_dots"] = video.encode_frames(res["dots"], vid["sample_fps"])
            res["video_steady"] = video.encode_frames(res["dots_pixelated"], vid["sample_fps"])
            res["video_original"] = video.reencode_original(data)
        st.session_state["video_result"] = (key, res)
    stored = st.session_state.get("video_result")
    if not stored or stored[0] != key:
        return
    res = stored[1]
    st.success(f"Done: {n} frames in {res['seconds']:.1f} s ({res['seconds'] / n:.2f} s per frame).")
    which = st.radio("Dots video", ["Recommended version (brain-guided)", "Plain pixelation (steadier)"], horizontal=True,
                     help="The brain judge may pick a different version in neighbouring frames, and the versions differ in how bright the object is "
                          "compared with the background, so the recommended dots can flicker. Plain pixelation does not change style.")
    dots_bytes = res["video_dots"] if which.startswith("Recommended") else res["video_steady"]
    c1, c2 = st.columns(2)
    c1.markdown("**Original video**"); c1.video(res["video_original"])
    c2.markdown(f"**Implant view ({grid}x{grid} dots, {vid['sample_fps']:.1f} frames per second)**"); c2.video(dots_bytes)
    st.download_button("Download the dots video (mp4)", dots_bytes, file_name=f"brainview_dots_{grid}x{grid}.mp4", mime="video/mp4")

    st.subheader("Brain similarity over time")
    fig, ax = plt.subplots(figsize=(8, 3))
    t = vid["times"]
    ax.axhspan(0, pipeline.chance_level_percent(subject, grid), color="#3A4670", alpha=0.5, label="level reached by unrelated pictures (1 case in 20)")
    ax.plot(t, res["pct_pixelated"], color="#f37332", lw=1.6, alpha=0.8, label="plain pixelation")
    ax.plot(t, res["pct"], color=style.CYAN, lw=2.4, marker="o", ms=4, label="recommended (brain-guided)")
    ax.set_xlabel("seconds"); ax.set_ylabel("brain similarity (%)"); ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); st.pyplot(fig)
    picks = {}
    for st_ in res["style"]:
        picks[st_] = picks.get(st_, 0) + 1
    st.caption("Brain similarity as in the picture mode: 0% = no more similar to the original frame than an unrelated picture would be. Differences of a few points mean "
               "little. Versions chosen: " + ", ".join(f"{k} in {v} frames" for k, v in picks.items()) + ". "
               "**This is a qualitative demo.** It was not evaluated on a video data set, and none of the reported results are about video. Non-square frames are padded "
               "to a square like pictures are, and every frame is analysed on its own (no tracking between frames).")


# ---------------------------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------------------------
if mode.startswith("Video"):
    video_page()
    st.stop()

style.hero("BrainView", "Pick a picture, see how an implant with only a few dots of light could show it, and which simplification a brain-response model recommends.",
           "AI-Based Scene Interpretation and Encoding for Simulated Prosthetic Vision")

st.info("**Cloud version (slim):** runs on a free CPU server, so one picture takes about 30-60 s. The open-vocabulary detector and video mode are switched off, and the brain-signal plot uses two of the three feature networks (the judge scores are computed as in the full app).")
source = st.radio("Picture", ["Example picture", "Upload my own"], horizontal=True)
image_bytes = None
chosen_example = None  # name of the bundled example in use (None for uploads)
if source == "Example picture":
    files = sorted(EXAMPLES.glob("*.jpg"))
    if not files:
        st.error("The examples/ folder is empty.")
        st.stop()
    choice = st.selectbox("Example", [f.stem.replace("_", " ") for f in files], index=[f.stem for f in files].index("rooster") if (EXAMPLES / "rooster.jpg").exists() else 0)
    chosen_example = choice.replace(" ", "_")
    image_bytes = (EXAMPLES / f"{chosen_example}.jpg").read_bytes()
else:
    up = st.file_uploader("Upload a picture (jpg, png, webp)", type=["jpg", "jpeg", "png", "webp"])
    if up is not None:
        image_bytes = up.getvalue()
if image_bytes is None:
    st.info("Upload a picture, or choose an example, to start.")
    st.stop()

load_models()
try:
    with st.spinner("The AI is looking at your picture..."):
        res = run_analysis(image_bytes, subject, grid, open_vocab)
except Exception as e:  # show a readable message instead of a crash page
    st.error(f"Sorry, this picture could not be processed: {e}")
    st.stop()

for w in res["warnings"]:
    st.warning(w)
M, sc = res["methods"], res["scene"]

# ---- 1. scene ----------------------------------------------------------------------------------------------
style.section(1, "What the AI sees")
objs = sc["objects"]
top_name, top_p = res["imagenet_original"][0]
highlight = None
if len(objs) > 1:  # optional, display only: the analysis always uses ALL objects
    names = object_names(sc)
    highlight = st.selectbox("Highlight one object on the picture (optional; only changes the drawing, not the analysis)",
                             [None] + list(range(len(names))), format_func=lambda k: "none" if k is None else names[k])
c1, c2 = st.columns([1, 1])
c1.image(draw(res["image"], sc, highlight), caption="Your picture: every detected object is boxed (blue = COCO detector, green = open-vocabulary pass)", width="stretch")
with c2:
    st.subheader(f"{len(objs)} object{'s' if len(objs) != 1 else ''} found" if objs else "No object of the detector's categories found")
    if objs:
        st.dataframe([{"Object": o["label"], "Confidence": f"{o['score']:.0%}" + (" — uncertain" if o["uncertain"] else ""), "Position": o["position"], "Size": o["size"],
                       "Found by": "COCO detector" if o.get("source") != "open-vocab" else "open-vocabulary (OWLv2)"} for o in objs],
                     hide_index=True, width="stretch")
        st.caption("All objects are treated equally: the versions below keep ALL of them (surfaces such as tables or floors are left out), "
                   "and the position check asks how many of them are still found in place.")
    else:
        st.markdown("The whole picture is used instead.")
    st.markdown(f"**Whole-picture guess** (1,000 object types): {top_name}, {top_p:.0%} sure  \n"
                "**Other guesses:** " + " · ".join(f"{n} {p:.0%}" for n, p in res["imagenet_original"][1:4]))

# ---- 2. versions -------------------------------------------------------------------------------------------
style.section(2, f"Four simplified versions ({grid}x{grid} electrodes)")
cols = st.columns(4)
for col, name in zip(cols, pipeline.METHODS):
    m = M[name]
    winner = name == "Brain-guided"
    label = f"{name}" + (f" ({m['style']})" if winner and not res["chose_pixelation"] else "")
    # each version sits in a card; the recommended one gets the green glowing "winner" card (see src/style.py)
    card = col.container(key=("winner_" if winner else "card_") + name.lower().replace(" ", "_").replace("-", "_"))
    card.markdown(f"**{label}**" + (style.badge("✓ RECOMMENDED") if winner else ""), unsafe_allow_html=True)
    card.image(m["image"], width="stretch")
    card.markdown(score_lines(m))
st.caption("'Still recognised' and 'position kept' are checked by two separate AI models that look at the simplified picture again "
           "(an object classifier and the object detector). With very few electrodes they often fail even when a person could still see the "
           "object; the dot positions themselves always follow your picture (tested: left, centre and right).")

# ---- 3. recommendation card ---------------------------------------------------------------------------------
style.section(3, "Recommendation")
bg, px = M["Brain-guided"], M["Pixelated"]
verdict = ("the brain judge chose plain pixelation for this picture" if res["chose_pixelation"] else f"style: {bg['style']}")
rec = st.container(key="winner_recommendation")  # green glowing card (src/style.py)
with rec:
    st.markdown(f"#### Recommended version: Brain-guided {style.badge('✓ BEST BRAIN MATCH')}", unsafe_allow_html=True)
    st.caption(verdict.capitalize())

    # Four big numbers, the teacher's "result + score" style. Only the brain score is compared with pixelation,
    # so only it gets a coloured arrow; the others are plain facts (arrow off).
    k1, k2, k3, k4 = st.columns(4)
    diff = bg["judge_pct"] - px["judge_pct"]
    k1.metric("🧠 Brain similarity", f"{bg['judge_pct']:.0f}%", delta=f"{diff:+.0f} pts vs Pixelated",
              delta_color="normal" if round(diff) != 0 else "off", delta_arrow="auto" if round(diff) != 0 else "off",
              help="How close the predicted brain signal of this version is to that of the original photo.")
    k2.metric("👁️ Still recognised", "Yes ✓" if bg["top1_kept"] else "No ✗",
              delta=f"{round(bg['recognition'] * 5)} of 5 top guesses shared", delta_color="off", delta_arrow="off",
              help="An independent image classifier looks at the simplified version and the original.")
    k3.metric("📍 Objects kept in place", "n/a" if bg["iou"] is None else f"{bg['objects_found']} of {bg['objects_total']}",
              delta="none detected" if bg["iou"] is None else f"box overlap {bg['iou']:.2f}", delta_color="off", delta_arrow="off",
              help="The object detector looks again at the simplified version: are the objects still found in the same place?")
    k4.metric("🏷️ Picture shows", top_name, delta=f"position: {objs[0]['position']}" if objs else "whole picture used",
              delta_color="off", delta_arrow="off", help="The classifier's best guess for the whole picture, and where the main object is.")

    # Glowing bars: the brain similarity of every method at a glance (the winner's bar is green)
    st.markdown(style.score_bars([(n, M[n]["judge_pct"], n == "Brain-guided") for n in pipeline.METHODS]), unsafe_allow_html=True)

    left, right = st.columns(2)
    left.markdown("**Brain-guided (recommended)**")
    left.image(bg["image"], width="stretch")
    right.markdown("**Plain pixelation (for comparison)**")
    right.image(px["image"], width="stretch")
    st.caption(f"Brain similarity 0% = no more similar to the original than an unrelated picture would be; 100% = identical predicted brain "
               f"response. Unrelated pictures reach {pipeline.chance_level_percent(subject, grid):.0f}% or more in 1 case out of 20, so differences of a few "
               "points between versions mean little. How reliable is this? On 200 unseen test pictures the brain-guided choice was **as good as plain pixelation, "
               "not better** (recognition and object position), and clearly better than a random choice among the candidates. See 'Model performance' below.")


# ---- 4. predicted brain signal -----------------------------------------------------------------------------
style.section(4, "Predicted brain signal")
st.pyplot(brain_plot(res))
st.caption(f"Predicted by the trained model for {viewer_text}, not measured. The yellow band is the time window the judge compares "
           f"({pipeline.judge_config()['scoring']['window_ms'][0]}–{pipeline.judge_config()['scoring']['window_ms'][1]} ms after the picture appears). "
           "The average response that every picture causes has been removed so the differences are visible.")

st.subheader("How different pictures change the brain signal")
st.pyplot(compare_plot(res, subject, chosen_example))
st.caption("All pictures share the same basic rhythm: the first reaction comes at about 100 ms after the picture appears. The differences "
           "between pictures are in the **size and direction of the bumps**, so the model really predicts a different signal for each "
           f"picture (predicted for {viewer_text}, electrode Oz, average response removed).")

# ---- 5. implant view -----------------------------------------------------------------------------------------
style.section(5, "Simulated implant view")
dot = st.slider("Dot size", 0.20, 0.60, 0.42, 0.02, help="Bigger dots overlap and look blurrier, like real phosphenes.")
v1, v2, v3 = st.columns(3)
v1.image(res["image"], caption="Your picture", width="stretch")
_prep = (lambda im: phosphenes.emphasise(im, res["object_mask"])) if bright_objects else (lambda im: im)
note = ", detected objects brighter" if bright_objects else ""
v2.image(phosphenes.render(_prep(bg["image"]), grid, dot=dot), caption=f"Recommended version as {grid}x{grid} dots{note}", width="stretch")
v3.image(phosphenes.render(_prep(px["image"]), grid, dot=dot), caption=f"Plain pixelation as {grid}x{grid} dots{note}", width="stretch")
st.caption("**Simulation only.** Each dot stands for one electrode; its brightness is the average brightness of that part of the recommended "
           "picture, so the dots come from **your** picture and keep the object where it is. A real implant gives fewer, blurrier and less "
           "regular dots, and we tested nobody who is blind. The brain model learned from sighted volunteers.")

# ---- 6. model performance ------------------------------------------------------------------------------------
with st.expander("Model performance (200 unseen test pictures)"):
    final = read_json("final_model_metrics.json")
    if final:
        st.markdown("**Brain-response model** (predicts 17 electrodes x 100 time points from a picture; test pictures show objects the model never saw)")
        rows = []
        for s, m in final["test_metrics"].items():
            rows.append({"Volunteer": config.viewer_name(s), "Image-specific correlation": round(m["image_specific_r"], 3),
                         "Share of the best possible": f"{m['pct_of_ceiling']:.0%}", "Top-1 identification": f"{m['top1_accuracy']:.1%}",
                         "Top-5 identification": f"{m['top5_accuracy']:.1%}", "Chance (top-1 / top-5)": "0.5% / 2.5%"})
        st.dataframe(rows, hide_index=True)
        st.caption("'Best possible' = how well two halves of the repeated real recordings agree with each other (noise ceiling).")
    step8 = read_json("step8v2_results.json")
    if step8:
        st.markdown("**Does the brain-guided choice beat simple methods?** (average over 200 test pictures; judge = Volunteer 1)")
        rows = []
        for g in (32, 64):
            blk = step8["results"][f"grid {g} | sub-01"]["methods"]
            for name, label in [("Pixelated", "Pixelated"), ("Edges", "Edges"), ("No background", "No background"),
                                ("Random candidate (12)", "Random candidate"), ("Brain-guided: old judge, 12", "Brain-guided, first judge"),
                                ("Brain-guided: tuned judge + 3 candidates (PRIMARY)", "Brain-guided (used here)")]:
                b = blk[name]
                rows.append({"Grid": f"{g}x{g}", "Method": label, "Recognition (ResNet50)": round(b["rec"]["mean"], 3),
                             "Recognition (ConvNeXt)": round(b["rec2"]["mean"], 3), "Object position (box overlap)": round(b["iou"]["mean"], 3)})
        st.dataframe(rows, hide_index=True)
        st.markdown("**Honest result:** the brain-guided choice **ties plain pixelation** (no clear win), is clearly better than choosing blindly, "
                    "and much better than our first judge. Edges are worst. Recognition is measured by ImageNet classifiers, not by people.")
    st.markdown("**Limits:** EEG from sighted volunteers (a proxy), noisy EEG, only grids of 32x32 or more are meaningful, a simulated implant, "
                "no user study. Data: THINGS-EEG2 (Gifford et al., 2022, NeuroImage, CC-BY 4.0).")

# BrainView (slim cloud version)

**AI-Based Scene Interpretation and Encoding for Simulated Prosthetic Vision** — AI2002 Artificial Intelligence, FAST-NUCES Islamabad,
Fall 2026, Group 51, Path A (software).

A photo goes in. The app finds the objects in it, makes simplified versions for an implant with only a few dots of light, lets a neural
network trained on real EEG judge which version keeps the most brain-relevant information, checks the versions with independent models,
and shows the result as a simulated implant view. The EEG comes from **sighted** volunteers, so "brain similarity" is a proxy; the implant
view is a simulation.

**Live app:** https://brainview-slim-161.streamlit.app/

This repository is the **slim version for Streamlit Community Cloud** (free CPU server, at most ~2.7 GB memory). The full version
(GPU, open-vocabulary detector, video mode) is in the submitted project zip and runs live on the author's computer for the demo.

## Why a slim version (memory, measured on CPU with 2 threads)

| | Full app | Slim app (this repo) |
|---|---|---|
| Memory after loading the models | 2.8 GB | 2.1 GB |
| **Peak memory while analysing a picture** | **4.2 GB** | **2.5 GB** |
| Time per picture (CPU) | 25-32 s | about 22 s |
| Brain-judge scores (same pictures) | e.g. 86% / 49% / 46% | identical: 86% / 49% / 46% |

Community Cloud allows about 690 MB guaranteed and 2.7 GB at most per app, so the full app cannot run there. The slim app:
* loads only the two feature networks the brain judge uses (CLIP ViT-B/32 image half, DINOv2 ViT-B/14) and their 6 MLPs, stored in
  float16 (137 MB instead of 431 MB); the ResNet50 multi-layer network (used only for part of the brain-signal plot) is left out,
  so the plotted signal between 250 and 650 ms comes from CLIP alone;
* switches off the open-vocabulary detector (OWLv2, +0.8 GB) and video mode;
* sends pictures through the networks one at a time and returns freed memory to the system after each analysis.

The peak of 2.5 GB is close to the 2.7 GB limit: if the server gives the app less memory, it can still stop with "Oh no".

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```
On first start the trained model (137 MB) is downloaded from the repository's release (`models-v1`) into `cache/slim/`, and the
pretrained networks (CLIP, DINOv2, Mask R-CNN, ResNet50) are downloaded from their usual sources, so the first start takes a few minutes.

## Data and credits
THINGS-EEG2 (Gifford et al., 2022, NeuroImage; https://osf.io/3jk45, CC-BY 4.0). The raw data is not in this repository.
Pretrained networks: torchvision (Mask R-CNN, ResNet50), open_clip (CLIP, OpenAI weights), timm (DINOv2).

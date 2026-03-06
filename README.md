# SimSafe — Physical Plausibility Scorer for AV Training Data

**Built for the NVIDIA Cosmos Cookoff Hackathon**

SimSafe uses [NVIDIA Cosmos Reason 2](https://huggingface.co/nvidia/Cosmos-Reason2-2B) to automatically detect whether a driving video clip is real dashcam footage or synthetic simulation — helping AV teams flag low-quality or unrealistic data before it contaminates training pipelines.

---

## The Problem

Autonomous vehicle teams increasingly rely on synthetic simulation data to scale training. But not all synthetic data is physically plausible — bad simulations introduce artifacts (wrong lighting physics, rigid body glitches, unrealistic textures) that corrupt model behavior. Manually reviewing thousands of clips is infeasible.

## The Solution

SimSafe analyzes 6 evenly-spaced frames from any driving clip and uses Cosmos Reason 2's multimodal reasoning to score physical plausibility across five dimensions:

1. **Shadow consistency & lighting physics**
2. **Vehicle movement & deceleration physics**
3. **Object interaction naturalness** (pedestrians, cyclists)
4. **Road surface & texture realism**
5. **Overall scene coherence**

It returns a **Plausibility Score (0–10)**, a **REAL / SYNTHETIC verdict**, bullet-point reasoning, and a list of critical flags — all in seconds.

---

## Demo

![SimSafe UI](assets/simsafe_demo.png)

| Score | Meaning |
|-------|---------|
| 🟢 7–10 | Real footage — safe for training |
| 🟡 4–6 | Uncertain — manual review recommended |
| 🔴 0–3 | Synthetic — flag for removal or re-simulation |

---

## Quickstart

### Requirements

- Python 3.10+
- CUDA GPU (tested on H100)
- `uv` for dependency management

### Install & Run

```bash
git clone https://github.com/nvidia-cosmos/cosmos-reason2
cd cosmos-reason2

# Install dependencies
uv sync
uv pip install gradio

# Run SimSafe
python simsafe_app.py
```

The app launches on `http://localhost:7860` with a public share URL via Gradio.

### Usage

1. Upload a driving clip (MP4, AVI, MOV)
2. Click **ANALYZE PLAUSIBILITY**
3. Cosmos Reason 2 samples 6 frames and returns its forensic analysis in ~30–60 seconds

---

## How It Works

```
Video clip
    │
    ▼
sample_frames() — 6 evenly-spaced frames extracted via OpenCV
    │
    ▼
Cosmos Reason 2 (2B) — multimodal reasoning over all 6 frames simultaneously
    │
    ▼
Structured output parsed for Score, Verdict, Reasoning, Critical Flags
    │
    ▼
Gradio UI — results displayed with visual gauge
```

The model receives all 6 frames in a single inference call alongside a focused prompt asking it to evaluate lighting physics, vehicle dynamics, object interactions, road textures, and scene coherence.

---

## Model

**[nvidia/Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B)**

Cosmos Reason 2 is NVIDIA's multimodal reasoning model trained on physical world data. Its understanding of real-world physics makes it uniquely suited to detect when simulated footage violates physical laws — the exact signal needed for AV data quality control.

---

## Project Structure

```
cosmos-reason2/
├── simsafe_app.py        # SimSafe Gradio application
├── assets/               # Sample test clips
└── ...                   # Cosmos Reason 2 base repo
```

---

## Built With

- [NVIDIA Cosmos Reason 2](https://huggingface.co/nvidia/Cosmos-Reason2-2B)
- [Gradio](https://gradio.app)
- [OpenCV](https://opencv.org)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)

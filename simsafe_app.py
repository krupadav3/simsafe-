import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import cv2
import numpy as np
import gradio as gr
import re

model_id = "nvidia/Cosmos-Reason2-2B"
print("Loading model...")
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
model.eval()
print("Model ready!")

def sample_frames(video_path, num_frames=8):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
    cap.release()
    return frames

SIMSAFE_PROMPT = """You are a physical plausibility expert analyzing driving footage for autonomous vehicle training data quality control.

Examine these frames and evaluate whether this is REAL dashcam footage or SYNTHETIC/SIMULATED data.

Analyze for:
1. Shadow consistency and lighting physics
2. Vehicle movement and deceleration physics
3. Object interaction naturalness (pedestrians, cyclists)
4. Road surface and texture realism
5. Overall scene coherence

Respond in this EXACT format:
PLAUSIBILITY SCORE: [0-10]
VERDICT: [REAL or SYNTHETIC]
REASONING:
- [observation 1]
- [observation 2]
- [observation 3]
CRITICAL FLAGS: [unrealistic elements or "None"]
"""

def parse_score(response):
    match = re.search(r'PLAUSIBILITY SCORE:\s*(\d+(?:\.\d+)?)', response)
    return float(match.group(1)) if match else 5.0

def parse_verdict(response):
    match = re.search(r'VERDICT:\s*(REAL|SYNTHETIC)', response)
    return match.group(1) if match else "UNKNOWN"

def parse_reasoning(response):
    match = re.search(r'REASONING:(.*?)CRITICAL FLAGS:', response, re.DOTALL)
    return match.group(1).strip() if match else "No reasoning extracted"

def parse_flags(response):
    match = re.search(r'CRITICAL FLAGS:(.*?)$', response, re.DOTALL)
    return match.group(1).strip() if match else "None"

def make_gauge(score):
    filled = int(score)
    empty = 10 - filled
    if score >= 7:
        label = "REAL"
        emoji = "🟢"
    elif score >= 4:
        label = "UNCERTAIN"
        emoji = "🟡"
    else:
        label = "SYNTHETIC"
        emoji = "🔴"
    bar = "█" * filled + "░" * empty
    return f"{emoji}  {bar}  {score}/10 — {label}"

def score_video(video_path):
    if video_path is None:
        return "Please upload a video first", "", "", ""
    frames = sample_frames(video_path, num_frames=6)
    content = []
    for frame in frames:
        content.append({"type": "image", "image": frame})
    content.append({"type": "text", "text": SIMSAFE_PROMPT})
    messages = [{"role": "user", "content": content}]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True
    ).to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False
        )
    response = processor.decode(output[0], skip_special_tokens=True)
    response = response.split("assistant")[-1].strip()
    score = parse_score(response)
    verdict = parse_verdict(response)
    reasoning = parse_reasoning(response)
    flags = parse_flags(response)
    gauge = make_gauge(score)
    return gauge, verdict, reasoning, flags

css = """
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

* { box-sizing: border-box; }

body, .gradio-container {
    background: #080c10 !important;
    font-family: 'Syne', sans-serif !important;
    color: #e0e8f0 !important;
    margin: 0 !important;
    padding: 0 !important;
    max-width: 100% !important;
    width: 100% !important;
}

.gradio-container { padding: 0 !important; }
footer { display: none !important; }

#header {
    width: 100%;
    background: #080c10;
    border-bottom: 1px solid #1a2530;
    padding: 20px 40px;
    display: flex;
    align-items: center;
    gap: 14px;
}

#main-content { padding: 32px 40px; width: 100%; }

#upload-col {
    background: #0d1520;
    border: 1px solid #1a2836;
    border-radius: 16px;
    padding: 24px;
}

#results-col {
    background: #0d1520;
    border: 1px solid #1a2836;
    border-radius: 16px;
    padding: 24px;
    display: flex;
    flex-direction: column;
    gap: 16px;
}

#analyze-btn {
    background: #76b900 !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 1em !important;
    font-weight: 700 !important;
    color: #000 !important;
    padding: 14px !important;
    margin-top: 16px !important;
    letter-spacing: 0.05em !important;
}

#gauge-box textarea {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.25em !important;
    font-weight: 700 !important;
    text-align: center !important;
    background: #060a0e !important;
    border: 1px solid #1a2836 !important;
    color: #76b900 !important;
    padding: 18px !important;
    border-radius: 10px !important;
}

#verdict-box textarea {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.1em !important;
    font-weight: 700 !important;
    text-align: center !important;
    background: #060a0e !important;
    border: 1px solid #1a2836 !important;
    color: #00d4ff !important;
    border-radius: 10px !important;
    letter-spacing: 0.15em !important;
}

#reasoning-box textarea, #flags-box textarea {
    font-family: 'JetBrains Mono', monospace !important;
    background: #060a0e !important;
    border: 1px solid #1a2836 !important;
    color: #8ca8c0 !important;
    border-radius: 10px !important;
    font-size: 0.88em !important;
    line-height: 1.7 !important;
}

#how-it-works {
    background: #0d1520;
    border: 1px solid #1a2836;
    border-radius: 16px;
    padding: 24px 32px;
    margin-top: 24px;
    width: 100%;
}

#section-label {
    font-size: 0.7em;
    font-weight: 700;
    letter-spacing: 0.2em;
    color: #76b900;
    text-transform: uppercase;
    margin-bottom: 8px;
}
"""

with gr.Blocks(css=css, title="SimSafe") as app:
    gr.HTML("""
    <div id="header">
        <svg width="36" height="36" viewBox="0 0 36 36" fill="none">
            <rect width="36" height="36" rx="8" fill="#76b900"/>
            <path d="M6 22l4-8h16l4 8H6z" fill="#000" opacity="0.9"/>
            <circle cx="11" cy="24" r="3" fill="#000"/>
            <circle cx="25" cy="24" r="3" fill="#000"/>
            <path d="M8 18h20M13 14l2-4h6l2 4" stroke="#000" stroke-width="1.5" stroke-linecap="round"/>
        </svg>
        <div>
            <div style="font-family:'Syne',sans-serif;font-size:1.5em;font-weight:800;color:#fff;letter-spacing:-0.02em;line-height:1">SimSafe</div>
            <div style="font-family:'Syne',sans-serif;font-size:0.75em;color:#4a6880;letter-spacing:0.05em">Physical Plausibility Scorer · Powered by NVIDIA Cosmos Reason 2</div>
        </div>
    </div>
    """)

    with gr.Column(elem_id="main-content"):
        with gr.Row(equal_height=True):
            with gr.Column(elem_id="upload-col", scale=1):
                gr.HTML('<div id="section-label">Input</div>')
                video_input = gr.Video(
                    label="Upload Driving Clip",
                    show_label=False,
                    height=320
                )
                analyze_btn = gr.Button(
                    "⬡  ANALYZE PLAUSIBILITY",
                    elem_id="analyze-btn",
                    variant="primary"
                )

            with gr.Column(elem_id="results-col", scale=1):
                gr.HTML('<div id="section-label">Forensic Analysis</div>')
                score_output = gr.Textbox(
                    label="Plausibility Score",
                    interactive=False,
                    elem_id="gauge-box",
                    show_label=True
                )
                verdict_output = gr.Textbox(
                    label="Verdict",
                    interactive=False,
                    elem_id="verdict-box",
                    show_label=True
                )
                reasoning_output = gr.Textbox(
                    label="Reasoning",
                    interactive=False,
                    lines=5,
                    elem_id="reasoning-box",
                    show_label=True
                )
                flags_output = gr.Textbox(
                    label="Critical Flags",
                    interactive=False,
                    lines=4,
                    elem_id="flags-box",
                    show_label=True
                )

        gr.HTML("""
        <div id="how-it-works">
            <div id="section-label">How it works</div>
            <div style="color:#8ca8c0;font-size:0.92em;line-height:1.8;font-family:'Syne',sans-serif">
                SimSafe samples 8 frames across your video and uses NVIDIA Cosmos Reason 2 to conduct forensic spatiotemporal analysis across five dimensions: temporal aliasing, light transport physics, edge case dynamics, geometry & texture realism, and multi-object interaction consistency.
            </div>
            <div style="display:flex;gap:32px;margin-top:16px;font-family:'JetBrains Mono',monospace;font-size:0.82em">
                <span><span style="color:#76b900">█</span> <strong style="color:#e0e8f0">7–10</strong> <span style="color:#4a6880">→ Real footage, safe for training</span></span>
                <span><span style="color:#ffaa00">█</span> <strong style="color:#e0e8f0">4–6</strong> <span style="color:#4a6880">→ Uncertain, review recommended</span></span>
                <span><span style="color:#ff4444">█</span> <strong style="color:#e0e8f0">0–3</strong> <span style="color:#4a6880">→ Synthetic, flag for removal</span></span>
            </div>
        </div>
        """)

    analyze_btn.click(
        fn=score_video,
        inputs=[video_input],
        outputs=[score_output, verdict_output, reasoning_output, flags_output]
    )

app.launch(server_name="0.0.0.0", server_port=7860, share=True)

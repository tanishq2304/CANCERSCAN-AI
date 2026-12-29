from padding_preprocessing import resize_with_padding
from pathlib import Path
import io
import json
import sqlite3
import time
from datetime import datetime

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.cm as mpl_cm
from PIL import Image, ImageOps
from torchvision import models, transforms

from tumour_localization.gradcam import generate_gradcam
from tumour_localization.bounding_box import generate_bounding_box
from models.breast_models import load_breast_models, predict_single_breast
from breast_localization import load_breast_unet, predict_breast_roi
from PIL import ImageDraw


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "outputs" / "prediction_history.db"

def first_existing_path(candidates):
    """Return the first existing checkpoint, or the preferred first path."""
    candidates = [Path(p) for p in candidates]
    return next((p for p in candidates if p.is_file()), candidates[0])


BREAST_MODEL_DIR = ROOT / "saved_models"
BREAST_UNET_CHECKPOINT = ROOT / "saved_models" / "breast_localization" / "breast_unet_roi_best.pth"
BREAST_CHECKPOINTS = {
    "r50": BREAST_MODEL_DIR / "breast_resnet50_ivaf_stage3_improved_best.pth",
    "d512": BREAST_MODEL_DIR / "breast_densenet121_multiview_512_best.pth",
    "roi": BREAST_MODEL_DIR / "breast_roi_lesion_classifier_best.pth",
}

MODEL_CONFIG = {
    "Lung": {
        "path": first_existing_path([
            ROOT / "saved_models" / "lung" / "resnet18_224_baseline_best.pth",
            ROOT / "saved_models" / "lung" / "resnet18_224_best.pth",
            ROOT / "saved_models" / "lung" / "lung_resnet18_clean_best.pth",
            ROOT / "saved_models" / "lung_resnet18_clean_best.pth",
        ]),
        "architecture": "resnet18",
        "image_size": 224,
        "labels": ["Cancer", "NORMAL"],
        "description": "Chest X-ray classification",
    },
    "Breast": {
        "path": BREAST_CHECKPOINTS["d512"],
        "architecture": "ResNet50 + DenseNet121 + IVAF + Multiview Learning + SSL",
        "image_size": 224,
        "labels": ["BENIGN", "MALIGNANT"],
        "description": "Mammogram classification pipeline using the configured ResNet50/IVAF and DenseNet121 multiview branches with SSL components.",
    },
}

MAX_UPLOAD_MB = 15
CHEST_VALIDATOR_PATH = ROOT / "saved_models" / "lung" / "chest_xray_validator.pth"
CHEST_VALIDATOR_THRESHOLD = 0.80
BREAST_VALIDATOR_PATH = (
    ROOT / "breast_validator_data_v2"
    / "models"
    / "mammogram_validator_resnet18.pth"
)

BREAST_VALIDATOR_THRESHOLD = 0.44
MEAN_DEFAULT = [0.485, 0.456, 0.406]
STD_DEFAULT = [0.229, 0.224, 0.225]

(ROOT / "outputs").mkdir(parents=True, exist_ok=True)


import math
import random
from html import escape as esc
from urllib.parse import quote

try:
    import fitz  # PyMuPDF: renders the first page of uploaded PDFs
except ImportError:
    fitz = None

# =========================================================
# SQLITE HISTORY
# =========================================================

def connect_db():
    return sqlite3.connect(DB_PATH, timeout=10)


def initialize_db():
    with connect_db() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                module TEXT NOT NULL,
                filename TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                scores_json TEXT NOT NULL,
                inference_seconds REAL NOT NULL,
                model_path TEXT NOT NULL
            )
        """)


def save_prediction(
    module, filename, predicted_class,
    scores, inference_seconds, model_path
):
    with connect_db() as con:
        con.execute("""
            INSERT INTO predictions (
                timestamp, module, filename, predicted_class,
                scores_json, inference_seconds, model_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().astimezone().isoformat(timespec="seconds"),
            module,
            filename,
            predicted_class,
            json.dumps(scores),
            round(inference_seconds, 4),
            str(model_path),
        ))
    load_history.clear()


@st.cache_data(show_spinner=False)
def load_history():
    with connect_db() as con:
        return pd.read_sql_query(
            "SELECT * FROM predictions ORDER BY id DESC",
            con,
        )


initialize_db()


# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource(show_spinner=False)
def load_model(model_path_string, architecture, module, configured_labels=None):
    path = Path(model_path_string)

    if not path.is_file():
        raise FileNotFoundError(
            f"Required checkpoint is missing: {path.name}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Only load trusted, locally generated checkpoints.
    try:
        checkpoint = torch.load(
            path, map_location=device, weights_only=True
        )
    except Exception as exc:
        raise RuntimeError(
            "Checkpoint could not be safely loaded. "
            "Verify its format and recreate it as a state_dict "
            "or a compatible weights-only checkpoint."
        ) from exc

    if not isinstance(checkpoint, dict):
        raise ValueError("Unexpected checkpoint format.")

    if "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
        labels = checkpoint.get("classes", checkpoint.get("class_names"))
        image_size = int(checkpoint.get("image_size", 224))
        mean = checkpoint.get("mean", MEAN_DEFAULT)
        std = checkpoint.get("std", STD_DEFAULT)
    else:
        state = checkpoint
        labels = None
        image_size = 224
        mean, std = MEAN_DEFAULT, STD_DEFAULT

    # State-dict-only checkpoints do not contain class names.
    # In that case, use the class order explicitly configured above.
    if not labels:
        labels = configured_labels

    if not labels:
        raise ValueError(
            "Class names are missing from the checkpoint and MODEL_CONFIG."
        )

    if architecture != "resnet18":
        raise ValueError("Unsupported configured architecture.")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(labels))

    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    if module.lower() == "lung":
        preprocessing = transforms.Compose([
        transforms.Lambda(resize_with_padding),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        ])
    else:
        preprocessing = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    return model, device, list(labels), image_size, preprocessing


@st.cache_resource(show_spinner="Loading breast classification models...")
def load_breast_ensemble():
    """Load the configured breast pipeline (ResNet50/IVAF and DenseNet121 multiview branches)."""
    missing = [str(path) for path in BREAST_CHECKPOINTS.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing breast model checkpoint(s):\\n- " + "\\n- ".join(missing)
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_dict = load_breast_models(BREAST_MODEL_DIR, device)
    unavailable = [name for name, model in models_dict.items() if model is None]
    if unavailable:
        raise RuntimeError(
            "The following breast pipeline components did not load: " + ", ".join(unavailable)
        )
    return models_dict


@st.cache_resource(show_spinner="Loading experimental breast U-Net...")
def load_breast_localization_model(checkpoint_path_string):
    """Load the independently trained breast ROI U-Net checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return load_breast_unet(Path(checkpoint_path_string), device)


@st.cache_resource(show_spinner=False)
def load_chest_xray_validator(checkpoint_path_string):
    """Load the separate chest-X-ray-vs-non-chest-X-ray ResNet18 validator."""
    path = Path(checkpoint_path_string)
    if not path.is_file():
        raise FileNotFoundError(f"Chest X-ray validator checkpoint not found: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location=device, weights_only=True)

    if not isinstance(checkpoint, dict):
        raise ValueError("Unexpected chest X-ray validator checkpoint format.")

    if "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    else:
        state = checkpoint

    labels = checkpoint.get("class_names", ["chest_xray", "non_chest_xray"])
    image_size = int(checkpoint.get("image_size", 224))
    mean = checkpoint.get("mean", MEAN_DEFAULT)
    std = checkpoint.get("std", STD_DEFAULT)

    labels = list(labels)
    if set(labels) != {"chest_xray", "non_chest_xray"} or len(labels) != 2:
        raise ValueError(f"Unexpected validator class mapping: {labels}")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(labels))
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    # Match the validator's training preprocessing: direct 224x224 resize.
    preprocessing = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return model, device, labels, image_size, preprocessing


@st.cache_resource(show_spinner="Loading mammogram validator...")
def load_breast_validator(checkpoint_path_string):
    """Load the trained ResNet18 mammogram-vs-non-mammogram validator."""
    path = Path(checkpoint_path_string)
    if not path.is_file():
        raise FileNotFoundError(
            f"Mammogram validator checkpoint not found: {path}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location=device, weights_only=True)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Unexpected mammogram validator checkpoint format.")

    labels = list(checkpoint.get("class_names", []))
    if labels != ["mammogram", "non_mammogram"]:
        raise ValueError(
            f"Unexpected mammogram validator class order: {labels}"
        )

    image_size = int(checkpoint.get("image_size", 224))
    mean = checkpoint.get("mean", [0.5, 0.5, 0.5])
    std = checkpoint.get("std", [0.25, 0.25, 0.25])
    threshold = float(
        checkpoint.get("accept_threshold", BREAST_VALIDATOR_THRESHOLD)
    )
    positive_class = checkpoint.get("positive_class")

    if positive_class != "non_mammogram":
        raise ValueError(
            f"Unexpected validator positive class: {positive_class}"
        )
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"Invalid non-mammogram threshold: {threshold}")
    if len(mean) != 3 or len(std) != 3:
        raise ValueError("Validator mean/std must each contain three values.")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(labels))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    preprocessing = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return model, device, labels, preprocessing, threshold


# =========================================================
# INFERENCE
# =========================================================

def run_inference(image, model, device, labels, preprocessing):
    tensor = preprocessing(image).unsqueeze(0).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():
        logits = model(tensor)

        if logits.ndim != 2 or logits.shape[1] != len(labels):
            raise ValueError("Model output does not match class labels.")

        scores = torch.softmax(logits, dim=1)[0].cpu().tolist()

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    ranked = sorted(
        zip(labels, scores),
        key=lambda item: item[1],
        reverse=True,
    )

    return ranked, elapsed


def generate_breast_gradcam(models_dict, image, device, target_class):
    """
    Grad-CAM for the DenseNet-121 single-view CC auxiliary head.
    This is a component-level explanation, not an explanation of the
    complete multi-model ensemble output.
    """
    model = models_dict.get("d512")
    if model is None:
        return None

    target_layer = model.backbone.denseblock4
    activations, gradients = [], []

    forward_hook = target_layer.register_forward_hook(
        lambda _module, _inputs, output: activations.append(output)
    )
    backward_hook = target_layer.register_full_backward_hook(
        lambda _module, _grad_input, grad_output: gradients.append(grad_output[0])
    )

    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

        with torch.enable_grad():
            features = model.backbone(tensor)
            descriptor = torch.cat([
                model.gap(features).flatten(1),
                model.gmp(features).flatten(1),
            ], dim=1)
            logits = model.cc_head(descriptor)
            score = logits[0, int(target_class)]
            score.backward()

        if not activations or not gradients:
            return None

        weights = gradients[0].detach().mean(dim=(2, 3), keepdim=True)
        cam_tensor = F.relu((weights * activations[0].detach()).sum(dim=1, keepdim=True))
        cam_tensor = F.interpolate(
            cam_tensor, size=(224, 224), mode="bilinear", align_corners=False
        )[0, 0]

        cam = cam_tensor.cpu().numpy()
        low, high = float(cam.min()), float(cam.max())
        if high - low > 1e-8:
            cam = (cam - low) / (high - low)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        color_map = (mpl_cm.get_cmap("magma")(cam)[..., :3] * 255).astype(np.uint8)
        heatmap = Image.fromarray(color_map).resize(
            image.size, Image.Resampling.BILINEAR
        )
        overlay = Image.blend(image.convert("RGB"), heatmap.convert("RGB"), alpha=0.40)

        return {
            "cam": cam,
            "heatmap": heatmap,
            "overlay": overlay,
            "component": "DenseNet121 CC auxiliary head",
        }
    finally:
        forward_hook.remove()
        backward_hook.remove()




# =========================================================
# PAGE SETUP, BACKGROUND AND THEME
# =========================================================

st.set_page_config(
    page_title="CancerScan-AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def H(markup):
    """Collapse HTML into one line so Markdown never shows it as a code block."""
    return "".join(line.strip() for line in markup.strip().splitlines())


def build_background_svg():
    """Animated, low-contrast microscopy scene: healthy cells, tumour cells, a DNA helix and a scan line."""
    rng = random.Random(11)
    width, height = 1600, 1000

    def tumour_outline(cx, cy, radius, spikes):
        points = []
        for i in range(spikes * 2):
            angle = math.pi * i / spikes
            reach = radius * (1.0 if i % 2 == 0 else 0.64) * rng.uniform(0.92, 1.06)
            points.append(f"{cx + reach * math.cos(angle):.1f},{cy + reach * math.sin(angle):.1f}")
        return "M" + " L".join(points) + " Z"

    def healthy(x, y, radius, delay):
        return (
            f'<g transform="translate({x} {y})"><g class="drift" style="animation-delay:-{delay}s">'
            f'<circle class="cell" r="{radius}"/>'
            f'<circle class="nuc" cx="{-radius * 0.08:.1f}" cy="{radius * 0.06:.1f}" r="{radius * 0.36:.1f}"/>'
            "</g></g>"
        )

    def tumour(x, y, radius, spikes, delay):
        return (
            f'<g transform="translate({x} {y})"><g class="drift-rev" style="animation-delay:-{delay}s">'
            f'<path class="tumour" d="{tumour_outline(0, 0, radius, spikes)}"/>'
            f'<circle class="tnuc" r="{radius * 0.4:.1f}"/>'
            "</g></g>"
        )

    cells = "".join([
        healthy(210, 280, 110, 0.0),
        healthy(560, 760, 82, 2.4),
        healthy(1040, 200, 92, 4.1),
        healthy(1010, 730, 70, 1.3),
        healthy(120, 820, 60, 3.2),
        healthy(1470, 690, 96, 5.0),
        healthy(720, 170, 50, 2.8),
        tumour(430, 500, 72, 9, 0.8),
        tumour(880, 470, 56, 8, 3.4),
        tumour(1460, 260, 60, 7, 1.9),
    ])

    dots = "".join(
        f'<circle class="dot" cx="{rng.uniform(0, width):.0f}" cy="{rng.uniform(0, height):.0f}" '
        f'r="{rng.uniform(1.4, 3.0):.1f}" style="animation-delay:-{rng.uniform(0, 9):.1f}s"/>'
        for _ in range(36)
    )

    helix = (
        '<path class="helix" d="M1300,100 c60,50 60,150 0,200 s-60,150 0,200 s60,150 0,200 s-60,150 0,200"/>'
        '<path class="helix" d="M1300,100 c-60,50 -60,150 0,200 s60,150 0,200 s-60,150 0,200 s60,150 0,200"/>'
        + "".join(f'<line class="rung" x1="1270" y1="{y}" x2="1330" y2="{y}"/>' for y in (200, 400, 600, 800))
    )

    style = (
        "<style>"
        ".cell{fill:rgba(167,139,250,.10);stroke:rgba(124,58,237,.26);stroke-width:1.6}"
        ".nuc{fill:rgba(124,58,237,.14)}"
        ".tumour{fill:rgba(236,72,153,.09);stroke:rgba(219,39,119,.32);stroke-width:1.8;stroke-linejoin:round}"
        ".tnuc{fill:rgba(219,39,119,.18)}"
        ".helix{fill:none;stroke:rgba(124,58,237,.26);stroke-width:2.4;stroke-linecap:round;"
        "stroke-dasharray:1000;animation:draw 12s ease-in-out infinite alternate}"
        ".rung{stroke:rgba(124,58,237,.2);stroke-width:1.5}"
        ".dot{fill:rgba(124,58,237,.3);animation:float 9s ease-in-out infinite}"
        ".drift,.drift-rev,.nuc,.tnuc{transform-box:fill-box;transform-origin:center}"
        ".drift{animation:drift 24s ease-in-out infinite}"
        ".drift-rev{animation:drift 30s ease-in-out infinite reverse}"
        ".nuc,.tnuc{animation:breathe 6s ease-in-out infinite}"
        ".scan{animation:scan 16s linear infinite}"
        "@keyframes drift{0%,100%{transform:translate(0,0)}50%{transform:translate(18px,-22px)}}"
        "@keyframes breathe{0%,100%{transform:scale(1)}50%{transform:scale(1.07)}}"
        "@keyframes float{0%,100%{opacity:.25}50%{opacity:.8}}"
        "@keyframes draw{from{stroke-dashoffset:1000}to{stroke-dashoffset:0}}"
        "@keyframes scan{from{transform:translateY(-160px)}to{transform:translateY(1160px)}}"
        "</style>"
    )

    scan_gradient = (
        '<defs><linearGradient id="sg" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0" stop-color="#7c3aed" stop-opacity="0"/>'
        '<stop offset=".5" stop-color="#7c3aed" stop-opacity=".08"/>'
        '<stop offset="1" stop-color="#7c3aed" stop-opacity="0"/>'
        "</linearGradient></defs>"
    )
    scan = f'<rect class="scan" x="0" y="0" width="{width}" height="160" fill="url(#sg)"/>'

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'preserveAspectRatio="xMidYMid slice">'
        + style + scan_gradient + helix + cells + dots + scan + "</svg>"
    )


BACKGROUND_URI = "data:image/svg+xml," + quote(build_background_svg(), safe="")

APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --ink: #241a3d;
    --muted: #6f648c;
    --accent: #7c3aed;
    --accent-dark: #6d28d9;
    --accent-soft: #c4b5fd;
    --glass: rgba(255, 255, 255, 0.55);
    --edge: rgba(255, 255, 255, 0.9);
    --shadow: 0 12px 36px rgba(76, 29, 149, 0.07);
    --ease: cubic-bezier(.22, 1, .36, 1);
}

html, body, [class*="css"], .stApp {
    font-family: 'Manrope', system-ui, sans-serif;
    color: var(--ink);
}

/* Full-page animated cancer-cell scene, fixed behind the content */
.stApp {
    background: linear-gradient(160deg, var(--bg-a) 0%, var(--bg-b) 100%) !important;
}
.stApp::before {
    content: "";
    position: fixed;
    inset: -4%;
    z-index: 0;
    pointer-events: none;
    background-image: url("__BG_URI__");
    background-size: cover;
    background-position: center;
    opacity: var(--scene);
    animation: scene-breathe 30s ease-in-out infinite alternate;
}
.stApp::after {
    content: "";
    position: fixed;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    background: radial-gradient(ellipse at 50% 35%, var(--veil), transparent 70%);
}
@keyframes scene-breathe {
    from { transform: scale(1) translate(0, 0); }
    to { transform: scale(1.03) translate(-8px, 6px); }
}

/* Remove the sidebar completely */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] { display: none !important; }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"] { display: none !important; }

.block-container {
    position: relative;
    z-index: 1;
    max-width: 1180px;
    padding-top: 1.6rem;
    padding-bottom: 3.5rem;
}

/* Smooth entrance for new content; staggered so sections flow in */
[data-testid="stElementContainer"] {
    animation: rise .4s var(--ease) backwards;
}
@keyframes rise {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: none; }
}
[data-stale="true"] { transition: opacity .4s ease; }

h1, h2, h3, h4 { color: var(--ink); letter-spacing: -0.02em; }
h3 { font-weight: 700; }

/* Minimal surfaces */
.glass {
    background: var(--glass);
    backdrop-filter: blur(14px) saturate(190%);
    -webkit-backdrop-filter: blur(14px) saturate(190%);
    border: 1px solid var(--edge);
    border-radius: 26px;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, .85), inset 0 -1px 0 rgba(255, 255, 255, .25), var(--shadow);
    padding: 24px 26px;
    margin-bottom: 14px;
    transition: transform .6s var(--ease), box-shadow .6s var(--ease), background .5s ease;
}
.glass.lift:hover {
    transform: translateY(-3px);
    background: var(--glass-hover);
    box-shadow: 0 18px 44px rgba(76, 29, 149, .1);
}
.hero { padding: 40px 42px; }
.hero h1, .hero-title {
    font-size: clamp(34px, 5vw, 56px);
    font-weight: 800;
    line-height: 1.06;
    letter-spacing: -1.5px;
    margin: 12px 0 14px;
}
.hero p, .hero-text { font-size: 17px; max-width: 640px; line-height: 1.6; color: var(--muted); }
.eyebrow {
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: var(--accent);
}
.muted { color: var(--muted); }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 18px; }
.chip {
    padding: 6px 12px;
    border-radius: 999px;
    background: var(--btn);
    border: 1px solid var(--edge);
    font-size: 12px;
    font-weight: 500;
    color: var(--muted);
}
.card-title { font-size: 20px; font-weight: 700; margin: 8px 0 6px; }
.card-text { font-size: 14px; line-height: 1.6; color: var(--muted); }
.card-icon { font-size: 26px; }
.stat-value { font-size: 30px; font-weight: 800; color: var(--ink); margin: 4px 0 2px; }
.stat-label { font-size: 12px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; }
.step-title { font-weight: 700; font-size: 15px; margin-bottom: 4px; }
.step-text { font-size: 13px; line-height: 1.55; color: var(--muted); }
.step-num { font-size: 12px; font-weight: 700; color: var(--accent); }

/* Top navigation */
.brand {
    font-weight: 800;
    font-size: 18px;
    letter-spacing: -0.4px;
    padding-top: 8px;
    color: var(--ink);
}
.brand span { color: var(--accent); }

/* Buttons: soft pills with smooth hover and press */
.stButton > button, .stDownloadButton > button {
    border-radius: 12px !important;
    min-height: 44px;
    font-weight: 600 !important;
    border: 1px solid var(--line) !important;
    background: var(--btn) !important;
    color: var(--ink) !important;
    box-shadow: none !important;
    transition: transform .35s var(--ease), background .35s ease, border-color .35s ease,
                box-shadow .35s var(--ease), color .35s ease !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-1px);
    background: var(--surface) !important;
    border-color: var(--accent-soft) !important;
    box-shadow: 0 8px 22px rgba(76, 29, 149, .1) !important;
}
.stButton > button:active { transform: scale(.975); }
[data-testid="stBaseButton-primary"] {
    background: var(--accent) !important;
    color: #ffffff !important;
    border-color: var(--accent) !important;
}
[data-testid="stBaseButton-primary"]:hover {
    background: var(--accent-dark) !important;
    border-color: var(--accent-dark) !important;
    color: #ffffff !important;
}

/* Upload zone */
[data-testid="stFileUploaderDropzone"] {
    background: var(--glass) !important;
    border: 1px dashed var(--line) !important;
    border-radius: 18px !important;
    transition: background .4s ease, border-color .4s ease, transform .5s var(--ease);
}
[data-testid="stFileUploaderDropzone"]:hover {
    background: rgba(255, 255, 255, .9) !important;
    border-color: var(--accent) !important;
}
[data-testid="stFileUploaderFile"] {
    background: var(--surface) !important;
    border: 1px solid var(--edge) !important;
    border-radius: 14px !important;
    animation: rise .6s var(--ease) both;
}
.file-card {
    display: flex; align-items: center; gap: 14px;
    background: var(--surface);
    border: 1px solid var(--edge);
    border-radius: 16px;
    padding: 14px 16px;
    margin: 10px 0 6px;
    box-shadow: var(--shadow);
    animation: rise .6s var(--ease) both;
}
.file-badge {
    min-width: 48px; height: 48px; border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    background: var(--line); color: var(--accent); font-weight: 700; font-size: 12px;
}
.file-meta { flex: 1; min-width: 0; }
.file-name { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.file-size { font-size: 12px; color: var(--muted); }
.uploaded-pill {
    padding: 6px 12px; border-radius: 999px;
    background: var(--accent); color: #fff; font-size: 12px; font-weight: 600;
}
.result-title { font-size: 32px; font-weight: 800; color: var(--accent); margin: 4px 0 8px; }

[data-testid="stProgress"] > div > div > div > div { background: var(--accent) !important; }
[data-testid="stExpander"] {
    background: rgba(255, 255, 255, .55) !important;
    border: 1px solid var(--edge) !important;
    border-radius: 16px !important;
}
[data-testid="stExpander"] details { background: transparent !important; }
[data-testid="stAlert"] { border-radius: 14px !important; }
[data-testid="stDataFrame"] { border-radius: 16px; overflow: hidden; }
.footer { text-align: center; color: var(--muted); font-size: 12px; padding: 28px 0 4px; }

/* Liquid glass buttons: see-through body, specular edge and a light sweep on hover */
.stButton > button, .stDownloadButton > button {
    position: relative;
    overflow: hidden;
    isolation: isolate;
    border-radius: 18px !important;
    min-height: 48px;
    background: var(--btn-glass) !important;
    -webkit-backdrop-filter: blur(6px) saturate(180%) !important;
    backdrop-filter: blur(6px) saturate(180%) !important;
    border: 1px solid var(--btn-edge) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, .6), inset 0 -1px 0 rgba(255, 255, 255, .12),
                0 10px 28px rgba(76, 29, 149, .12) !important;
    color: var(--ink) !important;
}
.stButton > button::before {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: inherit;
    pointer-events: none;
    z-index: -1;
    background: linear-gradient(120deg, rgba(255, 255, 255, .5) 0%, rgba(255, 255, 255, 0) 40%,
                rgba(255, 255, 255, 0) 60%, rgba(255, 255, 255, .22) 100%);
}
.stButton > button::after {
    content: "";
    position: absolute;
    top: 0;
    bottom: 0;
    left: -70%;
    width: 45%;
    pointer-events: none;
    background: linear-gradient(105deg, transparent, rgba(255, 255, 255, .5), transparent);
    transform: skewX(-20deg);
    transition: left .9s var(--ease);
}
.stButton > button:hover::after { left: 130%; }
.stButton > button p { position: relative; z-index: 1; }
.stButton > button:hover {
    background: var(--btn-glass-hover) !important;
    transform: translateY(-2px);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, .7), inset 0 -1px 0 rgba(255, 255, 255, .15),
                0 16px 36px rgba(76, 29, 149, .18) !important;
}
[data-testid="stBaseButton-primary"] {
    background: var(--accent-glass) !important;
    border-color: rgba(255, 255, 255, .5) !important;
    color: #ffffff !important;
    text-shadow: 0 1px 2px rgba(0, 0, 0, .18);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, .45), 0 12px 30px rgba(228, 0, 43, .28) !important;
}
[data-testid="stBaseButton-primary"]:hover {
    background: var(--accent-glass-hover) !important;
    color: #ffffff !important;
}

/* Apple-style sliding segmented control */
[data-testid="stRadio"] [role="radiogroup"] {
    position: relative;
    display: flex;
    flex-wrap: nowrap;
    gap: 0;
    padding: 4px;
    border-radius: 999px;
    background: var(--seg-track);
    border: 1px solid var(--edge);
    -webkit-backdrop-filter: blur(14px) saturate(190%);
    backdrop-filter: blur(14px) saturate(190%);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, .6), 0 6px 20px rgba(31, 38, 135, .08);
}
[data-testid="stRadio"] [role="radiogroup"]::before {
    content: "";
    position: absolute;
    top: 4px;
    bottom: 4px;
    left: 4px;
    width: calc((100% - 8px) / 2);
    border-radius: 999px;
    background: var(--accent-glass);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, .5), 0 6px 18px rgba(228, 0, 43, .3);
    transition: transform .55s var(--ease);
    z-index: 0;
}
[data-testid="stRadio"] [role="radiogroup"]:has(> label:nth-child(3))::before {
    width: calc((100% - 8px) / 3);
}
[data-testid="stRadio"] [role="radiogroup"]:has(> label:nth-child(2) input:checked)::before {
    transform: translateX(100%);
}
[data-testid="stRadio"] [role="radiogroup"]:has(> label:nth-child(3) input:checked)::before {
    transform: translateX(200%);
}
[data-testid="stRadio"] [role="radiogroup"] > label {
    flex: 1 1 0;
    justify-content: center;
    margin: 0 !important;
    padding: 8px 12px !important;
    border-radius: 999px;
    position: relative;
    z-index: 1;
    cursor: pointer;
    transition: color .4s ease;
}
[data-testid="stRadio"] [role="radiogroup"] > label > div:first-child { display: none !important; }
[data-testid="stRadio"] [role="radiogroup"] label p {
    font-size: 14px;
    font-weight: 600;
    color: var(--muted);
    transition: color .4s ease;
}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p { color: #ffffff; font-weight: 700; }

/* Glassmorphism removed: solid surfaces, no blur, no translucent layers */
*, *::before, *::after {
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
}
.stApp::after { display: none !important; }
.glass, .glass.lift:hover {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    box-shadow: 0 4px 16px rgba(0, 0, 0, .06) !important;
}
.stButton > button, .stDownloadButton > button {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    box-shadow: 0 2px 6px rgba(0, 0, 0, .06) !important;
    color: var(--ink) !important;
}
.stButton > button::before, .stButton > button::after { display: none !important; }
.stButton > button:hover, .stDownloadButton > button:hover {
    background: var(--surface-hover) !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, .1) !important;
}
[data-testid="stBaseButton-primary"] {
    background: var(--accent) !important;
    border-color: var(--accent) !important;
    color: #ffffff !important;
    box-shadow: none !important;
}
[data-testid="stBaseButton-primary"]:hover {
    background: var(--accent-dark) !important;
    border-color: var(--accent-dark) !important;
}
[data-testid="stFileUploaderDropzone"], [data-testid="stExpander"] {
    background: var(--surface) !important;
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation: none !important; transition: none !important; }
}
@media (max-width: 760px) {
    .hero { padding: 26px 22px; }
}
"""

THEMES = {
    # 60% Polar White base · 30% Glacier Blue secondary · 10% Racing Red accent
    "Light": {
        "--bg-a": "#F4F5F7", "--bg-b": "#DCE4EE", "--ink": "#1B1B20", "--muted": "#4F5464",
        "--accent": "#E4002B", "--accent-dark": "#B8001F", "--accent-soft": "#F4A7B6",
        "--glass": "#FFFFFF", "--glass-hover": "#F1F3F6", "--surface-hover": "#F1F3F6",
        "--edge": "rgba(255, 255, 255, .75)", "--line": "#D3DBE6", "--surface": "#FFFFFF",
        "--btn": "rgba(255, 255, 255, .8)", "--seg-track": "rgba(255, 255, 255, .22)", "--seg-thumb": "rgba(255, 255, 255, .72)", "--btn-glass": "rgba(255, 255, 255, .28)", "--btn-glass-hover": "rgba(255, 255, 255, .42)", "--btn-edge": "rgba(255, 255, 255, .75)", "--accent-glass": "rgba(228, 0, 43, .72)", "--accent-glass-hover": "rgba(228, 0, 43, .86)", "--veil": "rgba(255, 255, 255, .7)", "--scene": "0.9",
    },
    # Dark: Polar White text on a deep Glacier-tinted base, same 10% red accent
    "Dark": {
        "--bg-a": "#0D0E13", "--bg-b": "#1B2230", "--ink": "#F4F5F7", "--muted": "#A9B6C8",
        "--accent": "#E4002B", "--accent-dark": "#FF2A4A", "--accent-soft": "#6E1424",
        "--glass": "#1C202A", "--glass-hover": "#262B36", "--surface-hover": "#262B36",
        "--edge": "rgba(255, 255, 255, .24)", "--line": "#333A4A", "--surface": "#1C202A",
        "--btn": "rgba(40, 46, 60, .85)", "--seg-track": "rgba(255, 255, 255, .06)", "--seg-thumb": "rgba(255, 255, 255, .2)", "--btn-glass": "rgba(255, 255, 255, .07)", "--btn-glass-hover": "rgba(255, 255, 255, .14)", "--btn-edge": "rgba(255, 255, 255, .22)", "--accent-glass": "rgba(228, 0, 43, .6)", "--accent-glass-hover": "rgba(228, 0, 43, .78)", "--veil": "rgba(13, 14, 19, .55)", "--scene": "0.45",
    },
}

if "theme" not in st.session_state:
    st.session_state["theme"] = "Light"

theme_vars = "".join(f"{k}:{v};" for k, v in THEMES[st.session_state["theme"]].items())
st.markdown(
    "<style>" + APP_CSS.replace("__BG_URI__", BACKGROUND_URI)
    + ":root{" + theme_vars + "}</style>",
    unsafe_allow_html=True,
)

PAGES = ["Home", "Breast Analysis", "Lung Analysis", "History", "Model Info", "About"]
NAV_LABELS = {
    "Home": "Home",
    "Breast Analysis": "Breast",
    "Lung Analysis": "Lung",
    "History": "History",
    "Model Info": "Model",
    "About": "About",
}

if "page" not in st.session_state:
    st.session_state["page"] = "Home"


def go_to(page_name):
    st.session_state["page"] = page_name


def set_theme(theme_name):
    st.session_state["theme"] = theme_name


page = st.session_state["page"]


def stat_card_html(label, value, hint):
    return H(f"""
    <div class="glass lift">
      <div class="stat-label">{esc(label)}</div>
      <div class="stat-value">{esc(str(value))}</div>
      <div class="stat-hint">{esc(hint)}</div>
    </div>
    """)


def load_upload_as_image(upload):
    """Return an RGB PIL image from an uploaded image or the first page of a PDF."""
    data = upload.getvalue()
    is_pdf = upload.name.lower().endswith(".pdf") or data[:5] == b"%PDF-"

    if is_pdf:
        if fitz is None:
            raise RuntimeError(
                "PDF support needs PyMuPDF. Install it with: pip install pymupdf"
            )
        with fitz.open(stream=data, filetype="pdf") as pdf:
            if pdf.page_count == 0:
                raise ValueError("The PDF contains no pages.")
            pixmap = pdf[0].get_pixmap(dpi=200, alpha=False)
            return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)

    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


def file_card_html(upload):
    name = upload.name
    suffix = Path(name).suffix.lstrip(".").upper() or "FILE"
    badge = "PDF" if suffix == "PDF" else ("IMG" if suffix else "FILE")
    size_kb = len(upload.getvalue()) / 1024
    size_text = f"{size_kb / 1024:.2f} MB" if size_kb >= 1024 else f"{size_kb:.0f} KB"
    return H(f"""
    <div class="file-card">
      <div class="file-badge">{esc(badge)}</div>
      <div class="file-meta">
        <div class="file-name">{esc(name)}</div>
        <div class="file-size">{esc(suffix)} · {size_text}</div>
      </div>
      <div class="uploaded-pill">✓ Uploaded</div>
    </div>
    """)


def hero_html(eyebrow, title, text, chips=()):
    chip_html = "".join(f'<span class="chip">{esc(c)}</span>' for c in chips)
    return H(f"""
    <div class="glass hero">
      <div class="eyebrow">{esc(eyebrow)}</div>
      <h1 class="hero-title">{title}</h1>
      <p class="muted hero-text">{esc(text)}</p>
      <div class="chips">{chip_html}</div>
    </div>
    """)


# =========================================================
# TOP BAR: CLICK BUTTONS FOR PAGES AND LIGHT / DARK THEME
# =========================================================

TOP_PAGES = [("Home", "Home"), ("Breast Analysis", "Breast"), ("Lung Analysis", "Lung"),
             ("History", "History"), ("Model Info", "Model"), ("About", "About")]

nav_cols = st.columns([1.6, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.8, 0.8], gap="small")
with nav_cols[0]:
    st.markdown('<div class="brand">CancerScan<span>AI</span></div>', unsafe_allow_html=True)
for col, (name, label) in zip(nav_cols[1:7], TOP_PAGES):
    with col:
        st.button(
            label,
            key=f"nav_{name}",
            on_click=go_to,
            args=(name,),
            type="primary" if name == page else "secondary",
            width="stretch",
        )
for col, theme_name in zip(nav_cols[7:9], ["Light", "Dark"]):
    with col:
        st.button(
            "☀ Light" if theme_name == "Light" else "☾ Dark",
            key=f"theme_{theme_name}",
            on_click=set_theme,
            args=(theme_name,),
            type="primary" if st.session_state["theme"] == theme_name else "secondary",
            width="stretch",
        )

st.write("")


# =========================================================
# HOME
# =========================================================

if page == "Home":
    history = load_history()
    total_detections = len(history)
    breast_total = int((history["module"].astype(str).str.lower() == "breast").sum()) if not history.empty else 0
    lung_total = int((history["module"].astype(str).str.lower() == "lung").sum()) if not history.empty else 0

    st.markdown(H("""
    <div class="glass hero">
      <div class="eyebrow">AI-assisted imaging review</div>
      <h1>Clearer signals from<br>medical images.</h1>
      <p>Breast and lung cancer classification with visual explanations, built for research and decision support.</p>
    </div>
    """), unsafe_allow_html=True)

    hb1, hb2, _ = st.columns([1.15, 1.15, 3], gap="small")
    with hb1:
        st.button(
            "Start breast analysis",
            key="hero_breast",
            type="primary",
            width="stretch",
            on_click=go_to,
            args=("Breast Analysis",),
        )
    with hb2:
        st.button(
            "Start lung analysis",
            key="hero_lung",
            width="stretch",
            on_click=go_to,
            args=("Lung Analysis",),
        )

    st.write("")

    card_breast, card_lung, card_history = st.columns(3, gap="medium")
    with card_breast:
        st.markdown(H("""
        <div class="glass lift">
          <div class="card-icon">🎗️</div>
          <div class="card-title">Breast</div>
          <div class="card-text">Mammogram classification with ROI localization and Grad-CAM explanation.</div>
        </div>
        """), unsafe_allow_html=True)
        st.button("Open breast analysis", key="card_breast", width="stretch",
                  on_click=go_to, args=("Breast Analysis",))
    with card_lung:
        st.markdown(H("""
        <div class="glass lift">
          <div class="card-icon">🫁</div>
          <div class="card-title">Lung</div>
          <div class="card-text">Chest X-ray classification with confidence scores and Grad-CAM where supported.</div>
        </div>
        """), unsafe_allow_html=True)
        st.button("Open lung analysis", key="card_lung", width="stretch",
                  on_click=go_to, args=("Lung Analysis",))
    with card_history:
        st.markdown(H(f"""
        <div class="glass lift">
          <div class="card-icon">🗂️</div>
          <div class="card-title">History</div>
          <div class="card-text">{total_detections} saved analyses · {breast_total} breast · {lung_total} lung. Export as CSV at any time.</div>
        </div>
        """), unsafe_allow_html=True)
        st.button("Open history", key="card_history", width="stretch",
                  on_click=go_to, args=("History",))

    st.write("")
    st.markdown("#### How it works")
    steps = [
        ("01", "Upload", "Add a PDF or any common image of a scan."),
        ("02", "Validate", "A validator confirms the image type before analysis."),
        ("03", "Analyse", "The selected model returns class scores."),
        ("04", "Review", "Check confidence, explanations and saved history."),
    ]
    step_cols = st.columns(4, gap="medium")
    for col, (num, title, text) in zip(step_cols, steps):
        with col:
            st.markdown(
                H(f'<div><div class="step-num">{num}</div><div class="step-title">{esc(title)}</div>'
                  f'<div class="step-text">{esc(text)}</div></div>'),
                unsafe_allow_html=True,
            )

    st.caption(
        "CancerScan AI is a research and decision-support prototype. It is not a diagnostic "
        "device and must not replace radiologist interpretation or medical advice."
    )


# =========================================================
# BREAST AND LUNG ANALYSIS
# =========================================================

elif page in ("Breast Analysis", "Lung Analysis"):
    module = "Breast" if page == "Breast Analysis" else "Lung"
    cfg = MODEL_CONFIG[module]

    st.markdown(
        hero_html(
            "Image analysis" + (" · mammography" if module == "Breast" else " · chest X-ray"),
            ("🎗️ " if module == "Breast" else "🫁 ") + f"{module} cancer detection",
            cfg["description"],
            chips=[cfg["architecture"]],
        ),
        unsafe_allow_html=True,
    )

    if not cfg["path"].is_file() and module != "Breast":
        st.error(
            f"The configured {module.lower()} model is not available. "
            f"Expected filename: `{cfg['path'].name}`"
        )
        st.info(
            "Train the ResNet18 baseline first, or place its compatible checkpoint at the configured path."
        )
        st.stop()

    breast_models = None
    if module == "Breast":
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            breast_models = load_breast_ensemble()
            labels = ["BENIGN", "MALIGNANT"]
            image_size = 224
            model = None
            preprocessing = None
        except Exception as exc:
            st.error("The breast classification ensemble could not be loaded.")
            st.caption(str(exc))
            st.stop()
    else:
        try:
            model, device, labels, image_size, preprocessing = load_model(
                str(cfg["path"]),
                cfg["architecture"],
                module,
                cfg["labels"],
            )
        except Exception as exc:
            st.error(
                "The model could not be loaded. Check the checkpoint format, "
                "class names, architecture, and configuration."
            )
            st.caption(str(exc))
            st.stop()

    left, right = st.columns([1.7, 1], gap="large")

    with right:
        st.markdown(H(f"""
        <div class="glass">
          <div class="eyebrow">Model</div>
          <h3 style="margin:8px 0 14px">{esc(module)} pipeline</h3>
          <p class="muted" style="margin:6px 0"><b>Device</b> · {esc(str(device))}</p>
          <p class="muted" style="margin:6px 0"><b>Input</b> · {image_size} × {image_size}</p>
          <p class="muted" style="margin:6px 0"><b>Classes</b> · {esc(', '.join(labels))}</p>
          <p class="muted" style="margin:6px 0"><b>Validation</b> · {'Mammogram validator' if module == 'Breast' else 'Chest X-ray validator'}</p>
        </div>
        """), unsafe_allow_html=True)

    with left:
        st.markdown(H("""
        <div class="glass">
          <div class="eyebrow">Step 1</div>
          <h3 style="margin:6px 0 4px">Upload a scan</h3>
          <p class="muted" style="margin:0">Drop a PDF or any common image format. Maximum 15 MB.</p>
        </div>
        """), unsafe_allow_html=True)

        upload_file = st.file_uploader(
            f"Upload {module.lower()} image or PDF",
            key=f"upload_{module}",
            help="PDF (first page is analysed), JPG, PNG, TIFF, WEBP, BMP and other common image formats. Maximum 15 MB.",
            label_visibility="collapsed",
        )

        upload = upload_file

    if upload is not None:

        if len(upload.getvalue()) > MAX_UPLOAD_MB * 1024 * 1024:
            st.error("File exceeds the 15 MB upload limit.")
            st.stop()

        try:
            image = load_upload_as_image(upload)
        except Exception as exc:
            st.error("This file could not be read as an image or PDF.")
            st.caption(str(exc))
            st.stop()

        st.markdown(file_card_html(upload), unsafe_allow_html=True)
        st.progress(1.0, text="Upload complete · ready for analysis")

        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.image(
                image,
                caption=f"Uploaded image · {image.width} × {image.height}",
                width=300,
            )
        with col2:
            preview = resize_with_padding(image)
            st.image(
                preview,
                caption=(
                    "224 × 224 padded preview"
                    if module == "Breast"
                    else f"Model preview · {image_size} × {image_size}"
                ),
                width=300,
            )

        if st.button(
            f"Run {module.lower()} detection",
            type="primary",
            width="stretch",
            key=f"analyze_{module}",
        ):

            # Lung uploads must pass chest X-ray validation first.
            if module == "Lung":
                try:
                    with st.spinner("Checking whether this is a chest X-ray..."):
                        (
                            validator_model,
                            validator_device,
                            validator_labels,
                            validator_size,
                            validator_preprocessing,
                        ) = load_chest_xray_validator(str(CHEST_VALIDATOR_PATH))

                        validator_results, validator_elapsed = run_inference(
                            image,
                            validator_model,
                            validator_device,
                            validator_labels,
                            validator_preprocessing,
                        )

                    validator_scores = dict(validator_results)
                    chest_score = validator_scores.get("chest_xray", 0.0)

                    st.subheader("Chest X-ray Validation")
                    st.write(f"Chest X-ray score: **{chest_score:.2%}**")
                    st.progress(float(chest_score))

                    if chest_score < CHEST_VALIDATOR_THRESHOLD:
                        st.error(
                            "Image not accepted. Please upload a chest X-ray. "
                            "The lung cancer classifier was not run."
                        )
                        st.caption(
                            f"Validator threshold: {CHEST_VALIDATOR_THRESHOLD:.0%}. "
                            "Images below this threshold are rejected or treated "
                            "as uncertain. This experimental validator is not a "
                            "guaranteed medical image detector."
                        )
                        st.stop()

                    st.success(
                        f"Chest X-ray accepted by the experimental validator "
                        f"({chest_score:.2%}). Proceeding to the lung classifier."
                    )

                except Exception as exc:
                    st.error("Chest X-ray validation could not be completed.")
                    st.caption(str(exc))
                    st.stop()

            # Breast uploads must pass the mammogram validator before
            # predict_single_breast() or any breast localization is executed.
            if module == "Breast":
                try:
                    with st.spinner("Checking whether this is a mammogram..."):
                        (
                            validator_model,
                            validator_device,
                            validator_labels,
                            validator_preprocessing,
                            validator_threshold,
                        ) = load_breast_validator(str(BREAST_VALIDATOR_PATH))

                        validator_results, validator_elapsed = run_inference(
                            image,
                            validator_model,
                            validator_device,
                            validator_labels,
                            validator_preprocessing,
                        )

                    validator_scores = dict(validator_results)
                    mammogram_score = float(validator_scores.get("mammogram", 0.0))
                    non_mammogram_score = float(validator_scores.get("non_mammogram", 0.0))

                    st.subheader("Mammogram Image Validation")
                    st.write(f"Mammogram score: **{mammogram_score:.2%}**")
                    st.write(f"Non-mammogram score: **{non_mammogram_score:.2%}**")
                    st.progress(max(0.0, min(1.0, mammogram_score)))

                    if non_mammogram_score >= validator_threshold:
                        st.error(
                            "Image rejected. Please upload a mammogram image. "
                            "Breast cancer classification was not run."
                        )
                        st.caption(
                            f"Non-mammogram rejection threshold: {validator_threshold:.0%}."
                        )
                        st.stop()

                    st.success(
                        "Image passed the mammogram validator. Proceeding to breast image analysis."
                    )

                except Exception as exc:
                    st.error("Mammogram validation could not be completed.")
                    st.caption(str(exc))
                    st.stop()

            breast_result = None
            breast_localization_result = None
            breast_localization_error = None
            component_probs = {}
            with st.spinner("Running detection..."):
                try:
                    if module == "Breast":
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        inference_start = time.perf_counter()

                        breast_result = predict_single_breast(
                            image=image,
                            models_dict=breast_models,
                            device=device,
                            use_tta=True,
                            optimal_threshold=0.4910,
                        )

                        # Run the U-Net as a separate experimental segmentation task.
                        # A localization failure must not discard a valid classifier output.
                        try:
                            unet_model, unet_size, _unet_checkpoint = (
                                load_breast_localization_model(str(BREAST_UNET_CHECKPOINT))
                            )
                            breast_localization_result = predict_breast_roi(
                                image=image,
                                model=unet_model,
                                device=device,
                                image_size=unet_size,
                                threshold=0.5,
                                min_component_area=64,
                            )
                        except Exception as localization_exc:
                            breast_localization_error = str(localization_exc)

                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        elapsed = time.perf_counter() - inference_start

                        labels = breast_result["classes"]
                        results = list(zip(labels, breast_result["probs"]))
                        predicted_class = breast_result["prediction"]
                        component_probs = breast_result.get("component_probs", {})
                        target_index = (
                            labels.index(predicted_class)
                            if predicted_class in labels else 1
                        )
                        try:
                            gradcam_result = generate_breast_gradcam(
                                breast_models, image, device, target_index
                            )
                        except Exception:
                            # Keep the classifier result even if explanation fails.
                            gradcam_result = None

                    else:
                        results, elapsed = run_inference(
                            image,
                            model,
                            device,
                            labels,
                            preprocessing,
                        )

                        predicted_class = results[0][0]
                        gradcam_result = None
                        predicted_label = predicted_class.strip().casefold()

                        # Keep the existing lung Grad-CAM behavior.
                        if module == "Lung" and predicted_label == "cancer":
                            gradcam_tensor = (
                                preprocessing(image).unsqueeze(0).to(device)
                            )
                            target_index = labels.index(predicted_class)
                            gradcam_result = generate_gradcam(
                                model=model,
                                input_tensor=gradcam_tensor,
                                original_image=image,
                                target_class=target_index,
                            )

                except Exception as exc:
                    st.error(
                        "Detection failed. Verify the checkpoint, preprocessing, "
                        "and Grad-CAM code."
                    )
                    st.caption(str(exc))
                    st.stop()

            top_score = max(float(score) for _, score in results)

            st.session_state["last_result"] = {
                "module": module,
                "filename": Path(upload.name).name,
                "predicted_class": predicted_class,
                "scores": dict(results),
                "elapsed": elapsed,
                "gradcam": gradcam_result,
                "component_probs": component_probs,
                "breast_localization": breast_localization_result,
                "breast_localization_error": breast_localization_error,
                "risk_level": (
                    breast_result.get("risk_level") if breast_result else None
                ),
                "recommendation": (
                    breast_result.get("recommendation") if breast_result else None
                ),
                "original_image": image.copy(),
            }

            try:
                save_prediction(
                    module=module,
                    filename=Path(upload.name).name,
                    predicted_class=predicted_class,
                    scores=dict(results),
                    inference_seconds=elapsed,
                    model_path=cfg["path"],
                )

            except sqlite3.Error:
                st.error("Detection completed, but history could not be saved.")
                st.stop()

            st.success("Detection completed and history saved.")

        last = st.session_state.get("last_result")

        if last and last["module"] == module:

            st.divider()
            st.markdown("### Detection result")

            st.markdown(H(f"""
            <div class="glass">
              <div class="eyebrow">Detection output · {esc(module)}</div>
              <div class="result-title">{esc(str(last["predicted_class"]))}</div>
              <p class="muted" style="margin:4px 0">Highest model score: {max(last["scores"].values()):.2%}</p>
              <p class="muted" style="margin:4px 0">Inference time: {last["elapsed"]:.3f} seconds</p>
            </div>
            """), unsafe_allow_html=True)

            st.markdown("#### Class scores")

            for label, score in last["scores"].items():
                st.write(f"**{label}** — {score:.2%}")
                st.progress(float(score))

            if module == "Breast":
                if last.get("risk_level"):
                    st.markdown(f"**Model risk heuristic:** `{last['risk_level']}`")
                st.caption(
                    "This is an experimental model output, not a BI-RADS "
                    "assessment or clinical diagnosis."
                )
                if last.get("component_probs"):
                    with st.expander("Breast ensemble component classification"):
                        for model_name, probability in last["component_probs"].items():
                            value = float(probability)
                            st.write(f"**{model_name}:** {value:.2%} malignant classification")
                            st.progress(max(0.0, min(1.0, value)))

                st.divider()
                st.subheader("Breast Grad-CAM")
                if last.get("gradcam") is None:
                    st.info("Grad-CAM could not be generated for the DenseNet component.")
                else:
                    cam_result = last["gradcam"]
                    cam_col1, cam_col2 = st.columns(2)
                    with cam_col1:
                        st.image(
                            cam_result["heatmap"],
                            caption="Grad-CAM heatmap · DenseNet121 component",
                            width=300,
                        )
                    with cam_col2:
                        st.image(
                            cam_result["overlay"],
                            caption="Grad-CAM overlay",
                            width=300,
                        )

                    boxed_cam, cam_size = generate_bounding_box(
                        cam_result["cam"],
                        last["original_image"],
                        threshold=0.60,
                    )
                    if boxed_cam is not None:
                        st.image(
                            boxed_cam,
                            caption="Grad-CAM activation bounding box",
                            width=300,
                        )
                        cam_size_cols = st.columns(3)
                        cam_size_cols[0].metric("Box width", f"{cam_size['width_pixels']} px")
                        cam_size_cols[1].metric("Box height", f"{cam_size['height_pixels']} px")
                        cam_size_cols[2].metric("Box area", f"{cam_size['area_pixels']:,} px²")
                    else:
                        st.info("No activation box was generated from this heatmap.")

                    st.caption(
                        "Grad-CAM is generated from the DenseNet121 CC auxiliary head, "
                        "not from the complete ensemble. Box dimensions are image pixels."
                    )

                st.divider()
                st.subheader("Breast Region Localization")

                if last.get("breast_localization_error"):
                    st.error("Breast ROI segmentation could not be generated.")
                    st.caption(last["breast_localization_error"])
                elif last.get("breast_localization") is None:
                    st.info("No breast ROI output is available for this detection.")
                else:
                    loc = last["breast_localization"]
                    loc_col1, loc_col2 = st.columns(2)
                    with loc_col1:
                        st.image(loc["mask"], caption="U-Net mask", width=300)
                    with loc_col2:
                        st.image(loc["overlay"], caption="ROI overlay", width=300)

                    if loc.get("boxes"):
                        boxed = last["original_image"].convert("RGB").copy()
                        draw = ImageDraw.Draw(boxed)
                        box_metrics = []
                        for box_index, box in enumerate(loc["boxes"], start=1):
                            x1, y1, x2, y2 = [int(v) for v in box]
                            draw.rectangle((x1, y1, x2, y2), outline=(124, 58, 237), width=3)
                            box_metrics.append((box_index, max(0, x2 - x1), max(0, y2 - y1)))
                        st.image(
                            boxed,
                            caption=f"ROI bounding boxes · {len(loc['boxes'])} candidate region(s)",
                            width=340,
                        )
                        for box_index, box_width, box_height in box_metrics:
                            st.write(f"**Region {box_index}**")
                            dim_cols = st.columns(3)
                            dim_cols[0].metric("Width", f"{box_width} px")
                            dim_cols[1].metric("Height", f"{box_height} px")
                            dim_cols[2].metric("Area", f"{box_width * box_height:,} px²")
                    else:
                        st.info("No connected ROI region passed the configured threshold.")

                    st.caption("ROI box dimensions are reported in pixels on the uploaded image.")

            # Grad-CAM and approximate localization: shown only for the Cancer class.

            if module == "Lung":

                predicted_label = last["predicted_class"].strip().casefold()

                if predicted_label == "normal":
                    st.info(
                        "Detection is NORMAL. Grad-CAM heatmap and "
                        "approximate bounding box are not displayed."
                    )

                elif predicted_label == "cancer":

                    if last.get("gradcam") is None:
                        st.warning(
                            "Cancer detection completed, but Grad-CAM could not "
                            "be generated. Check the Grad-CAM implementation."
                        )

                    else:
                        st.divider()
                        st.subheader("Grad-CAM Explainability")

                        st.caption(
                            "The heatmap highlights image regions that influenced "
                            "the Cancer classification. It is not a verified tumour "
                            "location, segmentation mask, or tumour measurement."
                        )

                        cam_col1, cam_col2 = st.columns(2)

                        with cam_col1:
                            st.image(
                                last["gradcam"]["heatmap"],
                                caption="Grad-CAM heatmap",
                                width=300,
                            )

                        with cam_col2:
                            st.image(
                                last["gradcam"]["overlay"],
                                caption="Heatmap overlay on original X-ray",
                                width=300,
                            )

                        if "cam" in last["gradcam"]:

                            boxed_image, size_info = generate_bounding_box(
                                last["gradcam"]["cam"],
                                last["original_image"],
                                threshold=0.85
                            )

                            st.subheader("Approximate Activation Region")

                            st.caption(
                                "This box represents a high Grad-CAM activation "
                                "region. It is not a confirmed tumour boundary "
                                "or clinical measurement."
                            )

                            if boxed_image is None:
                                st.warning("No significant activation region found.")

                            else:
                                st.image(
                                    boxed_image,
                                    caption="Approximate Grad-CAM activation bounding box",
                                    width=300,
                                )

                                size_col1, size_col2, size_col3 = st.columns(3)

                                size_col1.metric("Box width", f"{size_info['width_pixels']} px")
                                size_col2.metric("Box height", f"{size_info['height_pixels']} px")
                                size_col3.metric("Box area", f"{size_info['area_pixels']:,} px²")

                        else:
                            st.warning(
                                'Raw Grad-CAM values are missing. Add '
                                '"cam": cam to the return dictionary '
                                'in tumour_localization/gradcam.py.'
                            )

                else:
                    st.info(
                        "Grad-CAM display is currently enabled only for "
                        "the Cancer class. Detected class: "
                        f"{last['predicted_class']}"
                    )


# =========================================================
# HISTORY
# =========================================================

elif page == "History":
    st.markdown(
        hero_html(
            "Local records",
            "Detection history",
            "Stored on this device. Uploaded image contents are never saved; only metadata and scores are kept.",
        ),
        unsafe_allow_html=True,
    )

    history = load_history()

    if history.empty:
        st.info("No detection history available yet.")
    else:
        display = history.drop(columns=["scores_json", "model_path"]).rename(
            columns={"predicted_class": "detected_class"}
        )
        st.dataframe(display, width="stretch", hide_index=True)

        st.download_button(
            "Download history as CSV",
            data=display.to_csv(index=False).encode("utf-8"),
            file_name="cancerscan_detection_history.csv",
            mime="text/csv",
        )

        with st.expander("View saved class scores"):
            for _, row in history.iterrows():
                st.write(f"**{row['timestamp']} · {row['module']} · {row['filename']}**")
                st.json(json.loads(row["scores_json"]))

        if st.button("Delete all history", type="secondary"):
            with connect_db() as con:
                con.execute("DELETE FROM predictions")
            load_history.clear()
            st.success("Detection history deleted.")
            st.rerun()


# =========================================================
# MODEL INFORMATION
# =========================================================

elif page == "Model Info":
    st.markdown(
        hero_html(
            "Configuration",
            "Model information",
            "Architectures, input sizes, class mappings and checkpoint availability for each module.",
        ),
        unsafe_allow_html=True,
    )

    for module, cfg in MODEL_CONFIG.items():
        exists = cfg["path"].is_file()

        with st.expander(f"{module} · {cfg['architecture']}", expanded=True):
            st.write("**Architecture:**", cfg["architecture"])
            st.write("**Input size:**", f"{cfg['image_size']} × {cfg['image_size']}")
            st.write("**Configured classes:**", ", ".join(cfg["labels"]))
            st.write("**Checkpoint available:**", "Yes" if exists else "No")
            if module == "Breast":
                st.write("**Breast pipeline components:**")
                for component, checkpoint_path in BREAST_CHECKPOINTS.items():
                    st.write(
                        f"- `{component}`: `{checkpoint_path.name}` "
                        f"({'available' if checkpoint_path.is_file() else 'missing'})"
                    )
                st.write(
                    "**Additional techniques:** IVAF, multiview learning and "
                    "self-supervised learning (SSL), as implemented by the "
                    "loaded breast-model pipeline."
                )
            else:
                st.write("**Model file:**", cfg["path"].name)

            if not exists:
                st.warning("No compatible checkpoint found at the configured path.")


# =========================================================
# ABOUT
# =========================================================

elif page == "About":
    st.markdown(
        hero_html(
            "About the platform",
            "About CancerScan-AI",
            "An educational and research-oriented application for image classification experiments.",
        ),
        unsafe_allow_html=True,
    )

    st.markdown(H("""
    <div class="glass">
      <div class="eyebrow">Classification pipeline</div>
      <p class="muted"><b>Breast:</b> ResNet50 and DenseNet121 branches, with IVAF, multiview learning and SSL components handled by the breast-model implementation.</p>
      <p class="muted"><b>Lung:</b> ResNet18 chest X-ray classifier.</p>
    </div>
    <div class="glass">
      <div class="eyebrow">Technology stack</div>
      <p class="muted">Python and Streamlit · PyTorch and Torchvision · Pillow for image handling · PyMuPDF for PDF pages · Pandas and SQLite for detection history</p>
    </div>
    <div class="glass">
      <div class="eyebrow">Privacy</div>
      <p class="muted">Uploaded image contents are not stored in the history database. History records contain filenames, detected classes, scores, timestamps, model paths and inference durations. Detection history is stored locally in the project's <code>outputs</code> directory.</p>
    </div>
    """), unsafe_allow_html=True)


st.markdown(
    '<div class="footer">CancerScan-AI · Not for clinical diagnosis</div>',
    unsafe_allow_html=True,
)

"""
Smart Dermatology Assistant — Production API
Adapted from the Phase 3 fusion-training Colab notebook for standalone
deployment on Hugging Face Spaces (Docker). Loads the image model, text
model, and fusion layer from local files baked into the container image
instead of Google Drive.

Architecture:
    Face image  -> EfficientNetB3  -> 9-class probability vector
    Description -> DistilBERT      -> 9-class probability vector + 16 concern flags
    Fusion layer combines the two 9-class vectors into one final diagnosis.

The product/routine recommendation database is not wired in yet — the
`note` field on /predict-fusion marks where that will plug in later.
"""

import os
import json
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import joblib
import torch
import torch.nn as nn
from PIL import Image as PILImage
from tensorflow.keras.applications.efficientnet import preprocess_input
import tensorflow as tf
from transformers import AutoTokenizer, AutoModel

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from pydantic import BaseModel, Field

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
MODEL_DIR  = Path(os.getenv("MODEL_DIR", "/app/models"))
FUSION_DIR = MODEL_DIR / "fusion_model"

# ─────────────────────────────────────────────────────────────────────────────
# Stage 2A — Image model (EfficientNetB3)
# ─────────────────────────────────────────────────────────────────────────────
IMAGE_MODEL_PATH  = MODEL_DIR / "skin_model_efficientnetb3_finetuned.keras"
IMAGE_LABELS_PATH = MODEL_DIR / "label_classes.json"
IMAGE_META_PATH   = MODEL_DIR / "image_model_meta.json"

print("Loading image model (EfficientNetB3)...")
image_model = tf.keras.models.load_model(str(IMAGE_MODEL_PATH))

with open(IMAGE_LABELS_PATH) as f:
    IMAGE_CLASSES = json.load(f)["classes"]

with open(IMAGE_META_PATH) as f:
    image_meta = json.load(f)
IMG_SIZE = tuple(image_meta["img_size"])
print(f"Image model loaded. Classes={IMAGE_CLASSES}  ImgSize={IMG_SIZE}")

# ─────────────────────────────────────────────────────────────────────────────
# Stage 2B — Text model (DistilBERT, multi-task: condition + concerns)
# ─────────────────────────────────────────────────────────────────────────────
TEXT_MODEL_PATH  = MODEL_DIR / "distilbert_dermatology_text_model.pt"
TEXT_LABELS_PATH = MODEL_DIR / "label_classes_text.json"
TEXT_META_PATH   = MODEL_DIR / "text_model_meta.json"
TOKENIZER_DIR    = MODEL_DIR / "tokenizer"

with open(TEXT_LABELS_PATH) as f:
    text_label_data = json.load(f)
TEXT_MAIN_CLASSES = text_label_data["main_condition_classes"]
CONCERN_CLASSES   = text_label_data["additional_concern_classes"]

with open(TEXT_META_PATH) as f:
    text_meta = json.load(f)
MAX_LENGTH        = text_meta["max_length"]
CONCERN_THRESHOLD = text_meta["concern_threshold"]

assert TEXT_MAIN_CLASSES == IMAGE_CLASSES, (
    "Image and text label spaces do not match — check both label files."
)
CLASSES = IMAGE_CLASSES
NUM_CLASSES = len(CLASSES)

DEVICE = torch.device("cpu")  # HF free-tier Spaces are CPU-only


class DermatologyTextModel(nn.Module):
    """DO NOT modify — must match the training notebook exactly or load_state_dict breaks."""

    def __init__(self, model_name, num_main_classes, num_concerns, dropout=0.3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.main_condition_head = nn.Linear(hidden_size, num_main_classes)
        self.concerns_head = nn.Linear(hidden_size, num_concerns)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(out.last_hidden_state[:, 0])
        return self.main_condition_head(pooled), self.concerns_head(pooled)


print("Loading text model (DistilBERT)...")
tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
text_model = DermatologyTextModel("distilbert-base-uncased", NUM_CLASSES, len(CONCERN_CLASSES))
text_model.load_state_dict(torch.load(TEXT_MODEL_PATH, map_location=DEVICE))
text_model.to(DEVICE)
text_model.eval()
print(f"Text model loaded. Main classes={NUM_CLASSES}  Concern classes={len(CONCERN_CLASSES)}")

# ─────────────────────────────────────────────────────────────────────────────
# Stage 2C — Fusion layer (trained on REAL held-out model outputs)
# ─────────────────────────────────────────────────────────────────────────────
with open(FUSION_DIR / "fusion_meta.json") as f:
    fusion_meta = json.load(f)

BEST_FUSION_METHOD = fusion_meta["best_method"]
wa_w_img = fusion_meta["weighted_average_weights"]["image"]
wa_w_txt = fusion_meta["weighted_average_weights"]["text"]

fusion_scaler = joblib.load(FUSION_DIR / "fusion_scaler.pkl")
lr_meta       = joblib.load(FUSION_DIR / "fusion_lr.pkl")


class FusionMLP(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, x):
        return self.net(x)


mlp_fusion = FusionMLP(2 * NUM_CLASSES, NUM_CLASSES)
mlp_fusion.load_state_dict(torch.load(FUSION_DIR / "fusion_mlp.pt", map_location="cpu"))
mlp_fusion.eval()
print(f"Fusion layer loaded. Selected method: {BEST_FUSION_METHOD}")

# ─────────────────────────────────────────────────────────────────────────────
# Inference helpers (mirror the Phase 3 notebook's predict functions)
# ─────────────────────────────────────────────────────────────────────────────
def run_image_model(image_bytes):
    import io
    img = PILImage.open(io.BytesIO(image_bytes)).convert("RGB").resize(IMG_SIZE)
    arr = preprocess_input(np.expand_dims(np.array(img).astype(np.float32), axis=0))
    probs = image_model.predict(arr, verbose=0)[0]
    pred = CLASSES[int(np.argmax(probs))]
    return probs, pred, round(float(np.max(probs)) * 100, 2)


def run_text_model(text):
    text_model.eval()
    enc = tokenizer(text, truncation=True, padding="max_length",
                     max_length=MAX_LENGTH, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        main_logits, concern_logits = text_model(enc["input_ids"], enc["attention_mask"])
        main_probs = torch.softmax(main_logits, dim=1).cpu().numpy()[0]
        concern_probs = torch.sigmoid(concern_logits).cpu().numpy()[0]
    pred = CLASSES[int(np.argmax(main_probs))]
    concerns = [CONCERN_CLASSES[i] for i, p in enumerate(concern_probs) if p >= CONCERN_THRESHOLD]
    return main_probs, pred, round(float(np.max(main_probs)) * 100, 2), concerns


def run_fusion(img_probs=None, txt_probs=None, method=BEST_FUSION_METHOD):
    """Mirrors fuse_probs() from the Phase 3 notebook, plus graceful single-modality fallback."""
    if img_probs is None and txt_probs is None:
        raise ValueError("At least one modality (image or text) must be provided.")
    if img_probs is None:
        return txt_probs, CLASSES[int(np.argmax(txt_probs))], "Single modality (text only)"
    if txt_probs is None:
        return img_probs, CLASSES[int(np.argmax(img_probs))], "Single modality (image only)"

    x = np.concatenate([img_probs, txt_probs]).reshape(1, -1)
    if method == "Weighted Average":
        probs = wa_w_img * img_probs + wa_w_txt * txt_probs
    elif method == "Stacked LR":
        probs = lr_meta.predict_proba(fusion_scaler.transform(x))[0]
    else:  # Stacked MLP
        mlp_fusion.eval()
        with torch.no_grad():
            logits = mlp_fusion(torch.FloatTensor(fusion_scaler.transform(x)))
            probs = torch.softmax(logits, dim=1).numpy()[0]
    return probs, CLASSES[int(np.argmax(probs))], method


def probs_to_dict(probs):
    return {cls: round(float(p) * 100, 2) for cls, p in zip(CLASSES, probs)}


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic schemas
# ─────────────────────────────────────────────────────────────────────────────
class TextRequest(BaseModel):
    description: str = Field(..., description="Free-text description of the skin concern")


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Smart Dermatology Assistant",
    description=(
        "Multimodal skin condition assessment. Combines a fine-tuned "
        "EfficientNetB3 image model and a DistilBERT text model through a "
        "fusion layer trained on real held-out predictions from both models."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


@app.get("/", tags=["System"])
async def root():
    return {"message": "Smart Dermatology Assistant API. See /docs for usage."}


@app.get("/health", tags=["System"])
async def health():
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": "1.0.0",
        "models_loaded": {
            "image": image_model is not None,
            "text": text_model is not None,
            "fusion": mlp_fusion is not None,
        },
        "fusion_method": BEST_FUSION_METHOD,
    }


@app.get("/model-info", tags=["System"])
async def model_info():
    return {
        "image_model": {
            "architecture": "EfficientNetB3 (fine-tuned)",
            "input_size": f"{IMG_SIZE[0]}x{IMG_SIZE[1]} RGB",
            "output_classes": CLASSES,
        },
        "text_model": {
            "architecture": "DistilBERT (multi-task: condition + concerns)",
            "output_classes": CLASSES,
            "concern_classes": CONCERN_CLASSES,
            "concern_threshold": CONCERN_THRESHOLD,
        },
        "fusion_layer": {
            "method": BEST_FUSION_METHOD,
            "weighted_average_weights": {"image": wa_w_img, "text": wa_w_txt},
            "training_data": (
                "Real held-out test-set probability outputs of the image and "
                "text models, paired by matching ground-truth class (no single "
                "patient exists with both a real photo and a real description "
                "in the two source datasets)."
            ),
            "training_samples": fusion_meta.get("training_samples"),
            "test_accuracy": fusion_meta.get("test_accuracy"),
            "test_macro_f1": fusion_meta.get("test_macro_f1"),
        },
    }


@app.post("/predict-image", tags=["Prediction"])
async def predict_image_endpoint(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=422, detail="File must be an image (JPEG or PNG).")
    try:
        img_bytes = await file.read()
        probs, pred, conf = run_image_model(img_bytes)
        return {
            "status": "ok", "modality": "image",
            "predicted_condition": pred, "confidence_pct": conf,
            "probabilities": probs_to_dict(probs),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image inference error: {e}")


@app.post("/predict-text", tags=["Prediction"])
async def predict_text_endpoint(request: TextRequest):
    if not request.description.strip():
        raise HTTPException(status_code=422, detail="description field must not be empty.")
    try:
        probs, pred, conf, concerns = run_text_model(request.description)
        return {
            "status": "ok", "modality": "text",
            "predicted_condition": pred, "confidence_pct": conf,
            "additional_concerns": concerns,
            "probabilities": probs_to_dict(probs),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Text inference error: {e}")


@app.post("/predict-fusion", tags=["Prediction"])
async def predict_fusion_endpoint(
    description: str = Form(...),
    file: Optional[UploadFile] = File(None),
):
    if not description.strip():
        raise HTTPException(status_code=422, detail="description field must not be empty.")
    try:
        img_probs = img_pred = img_conf = None
        if file is not None and file.content_type and file.content_type.startswith("image/"):
            img_bytes = await file.read()
            img_probs, img_pred, img_conf = run_image_model(img_bytes)

        txt_probs, txt_pred, txt_conf, concerns = run_text_model(description)
        fused_probs, fused_condition, method = run_fusion(img_probs, txt_probs)

        return {
            "status": "ok",
            "final_condition": fused_condition,
            "final_confidence_pct": round(float(np.max(fused_probs)) * 100, 2),
            "additional_concerns": concerns,
            "fusion_method": method,
            "probabilities": probs_to_dict(fused_probs),
            "image_model": (
                {"predicted_condition": img_pred, "confidence_pct": img_conf}
                if img_pred is not None else {"available": False, "reason": "No image provided."}
            ),
            "text_model": {"predicted_condition": txt_pred, "confidence_pct": txt_conf},
            "note": "Product/routine recommendation engine not wired in yet — coming in Phase 4.",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fusion inference error: {e}")

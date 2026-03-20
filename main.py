import streamlit as st
import cv2
import numpy as np
from PIL import Image
import re
import json
from datetime import datetime
import torch
import pandas as pd
import requests

from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModelForImageClassification
import easyocr

# ================= PAGE CONFIG =================
st.set_page_config(page_title="Aadhaar Deepfake Inspector", layout="wide")
st.title("🛡 ID Deepfake Inspection System v4.1")
st.caption("5-Model Face Forensics + Robust OCR + Explainable OSINT (No Gemini)")

# ================= LOAD MODELS =================
@st.cache_resource
def load_models():
    reader = easyocr.Reader(['en'], gpu=False)
    yolo = YOLO("yolov8n.pt")

    models = [
        "prithivMLmods/Deep-Fake-Detector-v2-Model",
        "google/vit-base-patch16-224",
        "microsoft/swin-tiny-patch4-window7-224",
        "facebook/deit-base-distilled-patch16-224",
        "google/vit-large-patch16-224",
    ]

    processors = []
    classifiers = []

    for m in models:
        proc = AutoImageProcessor.from_pretrained(m)
        model = AutoModelForImageClassification.from_pretrained(m)
        model.eval()
        processors.append(proc)
        classifiers.append(model)

    return reader, yolo, processors, classifiers

# ============== UTILITIES =================

def model_fake_score(face_np, processor, model):
    img = Image.fromarray(face_np)
    inputs = processor(images=img, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)

    return float(1.0 - probs.max().item())

def blur_score(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

# ===== PIXEL LEVEL ANALYSIS =====
def pixel_analysis(region):
    mean = np.mean(region, axis=(0,1))
    std = np.std(region, axis=(0,1))
    contrast = float(std.mean())

    return {
        "mean_rgb": mean.tolist(),
        "std_rgb": std.tolist(),
        "contrast_score": round(contrast, 3)
    }

# ===== CROP LIKELY NAME REGION (Aadhaar layout) =====
def crop_name_region(image_np):
    h, w, _ = image_np.shape
    y1, y2 = int(h * 0.35), int(h * 0.55)
    x1, x2 = int(w * 0.15), int(w * 0.85)
    return image_np[y1:y2, x1:x2]

# ===== STRONG OCR PREPROCESSING =====
def preprocess_for_ocr(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    gray = cv2.filter2D(gray, -1, kernel)

    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )
    return binary

# ===== CLEAN NAME FILTER =====
def clean_name(text):
    text = re.sub(r"[^A-Za-z ]", "", text)
    text = text.strip()
    if len(text) > 3:
        return text.upper()
    return None

# ===== LIGHTWEIGHT OSINT (NO BS4) =====
def osint_signals(name):

    signals = {}

    # ---- Signal 1: Name structure ----
    words = name.split()
    signals["has_first_last"] = len(words) >= 2

    # ---- Signal 2: Web footprint proxy ----
    try:
        query = f"https://duckduckgo.com/html/?q={name.replace(' ', '+')}"
        r = requests.get(query, timeout=10)

        page_size = len(r.text)
        signals["search_hits"] = min(int(page_size / 5000), 10)

    except Exception:
        signals["search_hits"] = 0

    # ---- Signal 3: Social presence proxy ----
    signals["likely_social_presence"] = signals["search_hits"] > 2

    # ---- Compute credibility ----
    credibility = 0

    if signals["has_first_last"]:
        credibility += 0.3
    if signals["search_hits"] >= 3:
        credibility += 0.4
    if signals["likely_social_presence"]:
        credibility += 0.3

    signals["credibility_score"] = round(credibility, 2)
    signals["osint_risk"] = round(1 - credibility, 2)

    return signals

# ============== ANALYSIS PIPELINE =================
def analyze_document(image_np, reader, yolo, processors, models):

    results = yolo(image_np)[0]

    face_result = None
    face_scores = []

    # ---- FACE ANALYSIS ----
    for box in results.boxes:
        x1,y1,x2,y2 = map(int, box.xyxy[0])
        crop = image_np[y1:y2, x1:x2]

        if crop.shape[0] > 120 and crop.shape[1] > 120:

            scores = []
            for proc, model in zip(processors, models):
                scores.append(model_fake_score(crop, proc, model))

            aggregated = float(np.mean(scores))

            face_result = {
                "m1": round(scores[0],3),
                "m2": round(scores[1],3),
                "m3": round(scores[2],3),
                "m4": round(scores[3],3),
                "m5": round(scores[4],3),
                "aggregated": round(aggregated,3),
                "verdict": "FAKE" if aggregated > 0.80 else "REAL",
                "pixel_analysis": pixel_analysis(crop)
            }

            face_scores.append(aggregated)
            break

    # ---- IMPROVED OCR NAME ----
    name_crop = crop_name_region(image_np)
    processed = preprocess_for_ocr(name_crop)
    ocr_results = reader.readtext(processed)

    extracted_name = None
    best_conf = 0

    for r in ocr_results:
        text = r[1]
        conf = float(r[2])

        clean = clean_name(text)
        if clean and conf > best_conf:
            extracted_name = clean
            best_conf = conf

    if extracted_name:
        osint_info = osint_signals(extracted_name)
        name_result = {
            "ocr_confidence": round(best_conf,2),
            "blur_score": round(blur_score(image_np),2),
            "pixel_analysis": pixel_analysis(image_np),
            "osint_analysis": osint_info
        }
    else:
        name_result = None
        osint_info = {"osint_risk": 0}

    # ---- FINAL DECISION ----
    final_face_score = max(face_scores) if face_scores else 0
    combined_risk = max(final_face_score, osint_info["osint_risk"])

    if final_face_score > 0.85:
        final_verdict = "❌ HIGH RISK: LIKELY DEEPFAKE"
    elif combined_risk > 0.7:
        final_verdict = "⚠️ MEDIUM RISK: POSSIBLE TEXT OR ID ISSUE"
    else:
        final_verdict = "✅ LOW RISK: LIKELY AUTHENTIC"

    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "final_verdict": final_verdict,
        "risk_score": round(combined_risk,2),
        "face_analysis": face_result,
        "name_analysis": name_result
    }

# ============== STREAMLIT UI =================

uploaded = st.file_uploader("📤 Upload ID Image", ["jpg","jpeg","png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    img_np = np.array(image)

    st.image(image, caption="Uploaded Document", width=600)

    reader, yolo, processors, models = load_models()

    with st.spinner("🔍 Running forensic scan..."):
        report = analyze_document(img_np, reader, yolo, processors, models)

    # ===== FINAL VERDICT =====
    st.subheader("📌 Final Verdict")
    if "HIGH RISK" in report["final_verdict"]:
        st.error(report["final_verdict"])
    elif "MEDIUM RISK" in report["final_verdict"]:
        st.warning(report["final_verdict"])
    else:
        st.success(report["final_verdict"])

    st.metric("Document Risk Score", f"{int(report['risk_score']*100)}%")
    st.divider()

    # ===== RESEARCH RESULTS TABLE =====
    face = report["face_analysis"]
    name = report["name_analysis"]

    df = pd.DataFrame({
        "Image Type": ["Uploaded Aadhaar"],
        "Model 1": [face["m1"] if face else None],
        "Model 2": [face["m2"] if face else None],
        "Model 3": [face["m3"] if face else None],
        "Model 4": [face["m4"] if face else None],
        "Model 5": [face["m5"] if face else None],
        "Aggregated Face": [face["aggregated"] if face else None],
        "OCR Conf": [name["ocr_confidence"] if name else None],
        "Contrast": [face["pixel_analysis"]["contrast_score"] if face else None],
        "OSINT Risk": [name["osint_analysis"]["osint_risk"] if name else None],
        "Verdict": ["Tampered" if "HIGH" in report["final_verdict"] else "Authentic"]
    })

    st.subheader("📊 Research Results Table")
    st.table(df)
    st.divider()

    # ===== FACE ANALYSIS =====
    st.subheader("🖼 PHOTO (FACE) ANALYSIS")

    if face:
        st.write("### Per-Model Scores")
        st.json({
            "Model 1": face["m1"],
            "Model 2": face["m2"],
            "Model 3": face["m3"],
            "Model 4": face["m4"],
            "Model 5": face["m5"]
        })

        st.metric("Combined Face Score", face["aggregated"])
        st.write(f"Verdict: **{face['verdict']}**")

        st.metric("Face Contrast", face["pixel_analysis"]["contrast_score"])
        st.json(face["pixel_analysis"])
    else:
        st.warning("No face detected.")

    st.divider()

    # ===== NAME + OSINT (EVIDENCE BASED) =====
    st.subheader("📝 NAME + OSINT ANALYSIS")

    if name:
        st.write("### 🔍 OSINT Evidence (Real Signals)")
        st.json(name["osint_analysis"])
        st.metric("OSINT Risk Score", name["osint_analysis"]["osint_risk"])
    else:
        st.info("No valid name detected.")

    st.divider()

    with st.expander("View Full JSON Report"):
        st.json(report)

    st.download_button(
        label="📥 Download Report",
        data=json.dumps(report, indent=4),
        file_name=f"aadhaar_report_{datetime.now().strftime('%H%M%S')}.json",
        mime="application/json"
    )

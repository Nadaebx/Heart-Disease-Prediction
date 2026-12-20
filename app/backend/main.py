"""
Heart Disease Prediction — FastAPI Backend
==========================================
Endpoints:
  GET  /health    → service health check
  POST /predict   → returns heart-disease probability and class
  GET  /docs      → auto-generated Swagger UI (built-in)
"""

import os
import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(BASE_DIR, "..", "..", "models")
MODEL_PATH  = os.path.join(MODELS_DIR, "heart_disease_model.pkl")
META_PATH   = os.path.join(MODELS_DIR, "model_meta.pkl")

# ── Load model once at startup ────────────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found at {MODEL_PATH}. "
        "Run notebooks/train.py first."
    )

pipeline = joblib.load(MODEL_PATH)
meta     = joblib.load(META_PATH)

FEATURES = meta["features"]

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Heart Disease Prediction API",
    description=(
        "Predicts the probability of heart disease from clinical features "
        "using a Gradient Boosting Classifier trained on the Heart Failure "
        "Prediction Dataset (Kaggle, 918 patients)."
    ),
    version="1.0.0",
)

# Allow requests from any origin so the HTML frontend works without a proxy
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request schema ────────────────────────────────────────────────────────────
class PatientInput(BaseModel):
    Age:            int   = Field(..., ge=1,    le=120,  example=54,    description="Age in years")
    Sex:            str   = Field(...,                   example="M",   description="M or F")
    ChestPainType:  str   = Field(...,                   example="ATA", description="ATA | NAP | ASY | TA")
    RestingBP:      int   = Field(..., ge=1,    le=300,  example=130,   description="Resting blood pressure (mm Hg)")
    Cholesterol:    float = Field(..., ge=0,    le=700,  example=250,   description="Serum cholesterol (mg/dL); 0 means unmeasured")
    FastingBS:      int   = Field(..., ge=0,    le=1,    example=0,     description="Fasting blood sugar > 120 mg/dL (1=Yes, 0=No)")
    RestingECG:     str   = Field(...,                   example="Normal", description="Normal | ST | LVH")
    MaxHR:          int   = Field(..., ge=60,   le=220,  example=150,   description="Maximum heart rate achieved")
    ExerciseAngina: str   = Field(...,                   example="N",   description="Exercise-induced angina (Y or N)")
    Oldpeak:        float = Field(..., ge=-5.0, le=10.0, example=1.0,   description="ST depression induced by exercise")
    ST_Slope:       str   = Field(...,                   example="Flat", description="Up | Flat | Down")

    @field_validator("Sex")
    @classmethod
    def validate_sex(cls, v):
        if v not in ("M", "F"):
            raise ValueError("Sex must be 'M' or 'F'")
        return v

    @field_validator("ChestPainType")
    @classmethod
    def validate_cpt(cls, v):
        if v not in ("ATA", "NAP", "ASY", "TA"):
            raise ValueError("ChestPainType must be one of: ATA, NAP, ASY, TA")
        return v

    @field_validator("RestingECG")
    @classmethod
    def validate_ecg(cls, v):
        if v not in ("Normal", "ST", "LVH"):
            raise ValueError("RestingECG must be one of: Normal, ST, LVH")
        return v

    @field_validator("ExerciseAngina")
    @classmethod
    def validate_angina(cls, v):
        if v not in ("Y", "N"):
            raise ValueError("ExerciseAngina must be 'Y' or 'N'")
        return v

    @field_validator("ST_Slope")
    @classmethod
    def validate_slope(cls, v):
        if v not in ("Up", "Flat", "Down"):
            raise ValueError("ST_Slope must be one of: Up, Flat, Down")
        return v


# ── Response schema ───────────────────────────────────────────────────────────
class PredictionOutput(BaseModel):
    prediction:          int   = Field(..., description="0 = No Disease, 1 = Heart Disease")
    prediction_label:    str   = Field(..., description="Human-readable label")
    probability_disease: float = Field(..., description="Probability of heart disease (0–1)")
    confidence:          str   = Field(..., description="Low / Medium / High")


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health", summary="Health check")
def health():
    return {
        "status": "ok",
        "model":  "GradientBoostingClassifier",
        "cv_roc_auc": f"{meta['cv_roc_auc_mean']:.4f} +/- {meta['cv_roc_auc_std']:.4f}",
        "test_roc_auc": f"{meta['test_roc_auc']:.4f}",
        "test_f1":      f"{meta['test_f1']:.4f}",
    }


@app.post("/predict", response_model=PredictionOutput, summary="Predict heart disease")
def predict(patient: PatientInput):
    try:
        # Build a single-row DataFrame in the same column order as training
        row = pd.DataFrame([patient.model_dump()])[FEATURES]

        # Impute zero cholesterol with training median
        if row["Cholesterol"].iloc[0] == 0:
            row["Cholesterol"] = meta["chol_median"]

        pred   = int(pipeline.predict(row)[0])
        proba  = float(pipeline.predict_proba(row)[0][1])

        if proba >= 0.75:
            conf = "High"
        elif proba >= 0.50:
            conf = "Medium"
        else:
            conf = "Low"

        return PredictionOutput(
            prediction=pred,
            prediction_label="Heart Disease" if pred == 1 else "No Heart Disease",
            probability_disease=round(proba, 4),
            confidence=conf,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Dev entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)

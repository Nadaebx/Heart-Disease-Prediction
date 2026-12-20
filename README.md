# Heart Disease Prediction — CET351 Machine Learning Project

**Dataset:** Heart Failure Prediction Dataset  
**Source:** https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction  
**License:** Open Database License (ODbL)  
**Model:** Gradient Boosting Classifier  
**Test ROC-AUC:** 0.9250 | **Test F1:** 0.9029 | **Test Accuracy:** 0.8913

---

## Folder Structure

```
archive/
├── report.pdf
├── slides.pdf
├── README.md
├── requirements.txt
├── data/
│   └── heart.csv
├── notebooks/
│   └── heart_disease_prediction.ipynb  ← EDA, training, evaluation
├── models/
│   ├── heart_disease_model.pkl
│   ├── model_meta.pkl
│   └── plots/            ← EDA and evaluation figures
└── app/
    ├── backend/
    │   └── main.py       ← FastAPI app
    └── frontend/
        └── index.html    ← HTML/JS frontend
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

Open and run the notebook from top to bottom:

```bash
python -m jupyter notebook notebooks/heart_disease_prediction.ipynb
```

Or in VS Code, open the `.ipynb` file and click **Run All**.

---

## Run the Application

### Start the backend (FastAPI)

```bash
uvicorn app.backend.main:app --host 0.0.0.0 --port 8000
```

The API will be available at:
- **Predict endpoint:** `POST http://127.0.0.1:8000/predict`
- **Health check:**     `GET  http://127.0.0.1:8000/health`
- **API docs (Swagger):** `http://127.0.0.1:8000/docs`

### Open the frontend

Open `app/frontend/index.html` directly in a browser (no server required).  
Make sure the backend is already running on port 8000.

---

## API Usage Example

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 54,
    "Sex": "M",
    "ChestPainType": "ASY",
    "RestingBP": 130,
    "Cholesterol": 250,
    "FastingBS": 0,
    "RestingECG": "Normal",
    "MaxHR": 150,
    "ExerciseAngina": "N",
    "Oldpeak": 1.0,
    "ST_Slope": "Flat"
  }'
```

**Response:**
```json
{
  "prediction": 1,
  "prediction_label": "Heart Disease",
  "probability_disease": 0.8721,
  "confidence": "High"
}
```

---

## Feature Descriptions

| Feature         | Type        | Description |
|-----------------|-------------|-------------|
| Age             | int         | Age in years |
| Sex             | M / F       | Biological sex |
| ChestPainType   | ATA/NAP/ASY/TA | Chest pain category |
| RestingBP       | int (mm Hg) | Resting blood pressure |
| Cholesterol     | float (mg/dL) | Serum cholesterol; 0 = unmeasured |
| FastingBS       | 0 / 1       | Fasting blood sugar > 120 mg/dL |
| RestingECG      | Normal/ST/LVH | Resting ECG result |
| MaxHR           | int (bpm)   | Maximum heart rate achieved |
| ExerciseAngina  | Y / N       | Exercise-induced angina |
| Oldpeak         | float       | ST depression (exercise vs. rest) |
| ST_Slope        | Up/Flat/Down | Slope of peak exercise ST segment |

---

## Model Performance Summary

| Metric              | Baseline (LR) | GBM (best) |
|---------------------|--------------|------------|
| Validation ROC-AUC  | 0.8997       | 0.9186     |
| CV ROC-AUC (mean±std) | —          | 0.9308 ± 0.0101 |
| Test ROC-AUC        | —            | **0.9250** |
| Test F1             | —            | **0.9029** |
| Test Accuracy       | —            | **0.8913** |

---

## AI Tool Usage

GitHub Copilot and Claude (Anthropic) were used to assist with code structure 
and documentation. All logic, design decisions, preprocessing justifications, 
and results analysis are the student's own work.

# # main.py
# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel
# from typing import List, Dict, Optional
# import joblib, numpy as np, json, os
# from fastapi.middleware.cors import CORSMiddleware

# app = FastAPI(title="Career Pathfinder API")
# origins = ["http://localhost:8080","http://localhost:5173","http://127.0.0.1:5173"]
# app.add_middleware(CORSMiddleware, allow_origins='*', allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# MODEL_DIR = "./Models"

# SCALER_PATH = os.path.join(MODEL_DIR, "quiz_scaler.joblib")
# MODEL_PATH = os.path.join(MODEL_DIR, "quiz_model.joblib")

# if not os.path.exists(SCALER_PATH) or not os.path.exists(MODEL_PATH):
#     raise RuntimeError("Scaler or Model not found. Run train_model.py first.")

# scaler = joblib.load(SCALER_PATH)
# model = joblib.load(MODEL_PATH)


# class PredictRequest(BaseModel):
#     answers: List[int]
#     district: Optional[str] = None
#     student_class: Optional[str] = None

# class PredictResponse(BaseModel):
#     recommended_stream: str
#     confidence: float
#     probabilities: Dict[str, float]

# @app.post("/api/predict", response_model=PredictResponse)
# def predict(payload: PredictRequest):
#     answers = payload.answers
#     if not answers:
#         raise HTTPException(status_code=400, detail="Empty answers")
#     X = np.array(answers).reshape(1, -1)
#     if hasattr(model, "predict_proba"):
#         probs = model.predict_proba(X)[0]
#         classes = model.classes_
#         idx = int(np.argmax(probs))
#         best = str(classes[idx])
#         probs_map = {str(classes[i]): float(probs[i]) for i in range(len(classes))}
#         return {"recommended_stream": best, "confidence": float(probs[idx]), "probabilities": probs_map}
#     else:
#         pred = model.predict(X)[0]
#         return {"recommended_stream": str(pred), "confidence": 1.0, "probabilities": {str(pred): 1.0}}

# COLLEGES_FILE = "./college_sample.json"
# @app.get("/api/colleges")
# def get_colleges(stream: Optional[str] = None, district: Optional[str] = None):
#     with open(COLLEGES_FILE, "r", encoding="utf-8") as f:
#         db = json.load(f)
#     results = []
#     if stream:
#         results = db.get(stream.lower(), [])
#     else:
#         for v in db.values():
#             results += v
#     if district:
#         results = [c for c in results if c.get("district","").lower() == district.lower()]
#     return {"count": len(results), "colleges": results}

# import pandas as pd

# EXCEL_FILE = "./colleges_j&k.xlsx"

# @app.get("/api/colleges-excel")
# def get_colleges_excel(search: Optional[str] = None, district: Optional[str] = None, 
#                        university: Optional[str] = None, type: Optional[str] = None):
#     # Load Excel
#     df = pd.read_excel(EXCEL_FILE, sheet_name="Sheet1")  # your sheet name

#     filtered = df.copy()

#     if search:
#         filtered = filtered[filtered["College Name"].str.lower().str.contains(search.lower())]
#     if district:
#         filtered = filtered[filtered["District Name"].str.lower().str.contains(district.lower())]
#     if university:
#         filtered = filtered[filtered["University Name"].str.lower().str.contains(university.lower())]
#     if type:
#         filtered = filtered[filtered["College Type"].str.lower().str.contains(type.lower())]

#     return {"count": len(filtered), "colleges": filtered.to_dict(orient="records")}
# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
import joblib, numpy as np, json, os
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware

# ======================
# FastAPI Setup
# ======================
app = FastAPI(title="Career Pathfinder API")

origins = ["http://localhost:8080", "http://localhost:5173", "http://127.0.0.1:5173"]
app.add_middleware(
    CORSMiddleware,
    allow_origins="*",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# ======================
# Load Model + Scaler
# ======================
MODEL_DIR = "./Models"
SCALER_PATH = os.path.join(MODEL_DIR, "quiz_scaler.joblib")
MODEL_PATH = os.path.join(MODEL_DIR, "quiz_model.joblib")
CLASSES_PATH = os.path.join(MODEL_DIR, "quiz_classes.joblib")

if not os.path.exists(SCALER_PATH) or not os.path.exists(MODEL_PATH):
    raise RuntimeError("Scaler or Model not found. Run train_model.py first.")

scaler = joblib.load(SCALER_PATH)
model = joblib.load(MODEL_PATH)
class_names = joblib.load(CLASSES_PATH)

# ======================
# Request/Response Schemas
# ======================
class PredictRequest(BaseModel):
    answers: List[int]
    district: Optional[str] = None
    student_class: Optional[str] = None

class PredictResponse(BaseModel):
    recommended_stream: str
    confidence: float
    probabilities: Dict[str, float]

# ======================
# Prediction Endpoint
# ======================
@app.post("/api/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    answers = payload.answers

    if not answers or len(answers) != 10:
        raise HTTPException(status_code=400, detail="You must provide exactly 10 answers")

    try:
        X = np.array(answers).reshape(1, -1)
        X_scaled = scaler.transform(X)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid input format: {str(e)}")

    # if hasattr(model, "predict_proba"):
    #     probs = model.predict_proba(X_scaled)[0]
    #     classes = label_encoder.inverse_transform(model.classes_)  
    #     idx = int(np.argmax(probs))
    #     best = str(classes[idx])
    #     probs_map = {str(classes[i]): float(probs[i]) for i in range(len(classes))}
    #     return {
    #         "recommended_stream": best,
    #         "confidence": float(probs[idx]),
    #         "probabilities": probs_map
    #     }
    # else:
    #     pred = model.predict(X_scaled)[0]
    #     pred_label = label_encoder.inverse_transform([pred])[0]
    #     return {
    #         "recommended_stream": pred_label,
    #         "confidence": 1.0,
    #         "probabilities": {pred_label: 1.0}
    #     }
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_scaled)[0]
        classes = class_names   # <-- use your saved list
        idx = int(np.argmax(probs))
        best = str(classes[idx])
        probs_map = {str(classes[i]): float(probs[i]) for i in range(len(classes))}
        return {
            "recommended_stream": best,
            "confidence": float(probs[idx]),
            "probabilities": probs_map
            }
    else:
        pred = model.predict(X_scaled)[0]
        best = str(class_names[pred])
        return {
        "recommended_stream": best,
        "confidence": 1.0,
        "probabilities": {best: 1.0}
    }

    

# ======================
# JSON-based Colleges
# ======================
COLLEGES_FILE = "./college_sample.json"

@app.get("/api/colleges")
def get_colleges(stream: Optional[str] = None, district: Optional[str] = None):
    with open(COLLEGES_FILE, "r", encoding="utf-8") as f:
        db = json.load(f)

    results = []
    if stream:
        results = db.get(stream.lower(), [])
    else:
        for v in db.values():
            results += v

    if district:
        results = [c for c in results if c.get("district", "").lower() == district.lower()]

    return {"count": len(results), "colleges": results}

# ======================
# Excel-based Colleges
# ======================
EXCEL_FILE = "./colleges_j&k.xlsx"

@app.get("/api/colleges-excel")
def get_colleges_excel(search: Optional[str] = None, district: Optional[str] = None,
                       university: Optional[str] = None, type: Optional[str] = None):
    if not os.path.exists(EXCEL_FILE):
        raise HTTPException(status_code=500, detail="Excel file not found")

    df = pd.read_excel(EXCEL_FILE, sheet_name="Sheet1")  # Adjust sheet if needed
    filtered = df.copy()

    if search:
        filtered = filtered[filtered["College Name"].str.lower().str.contains(search.lower())]
    if district:
        filtered = filtered[filtered["District Name"].str.lower().str.contains(district.lower())]
    if university:
        filtered = filtered[filtered["University Name"].str.lower().str.contains(university.lower())]
    if type:
        filtered = filtered[filtered["College Type"].str.lower().str.contains(type.lower())]

    return {"count": len(filtered), "colleges": filtered.to_dict(orient="records")}

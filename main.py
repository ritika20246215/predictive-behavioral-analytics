from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pandas as pd
import joblib
import os
import subprocess

app = FastAPI(title="AcadPredict API")

# --- 1. LOAD MODELS DYNAMICALLY ---
gbr, rfc, scaler, meta, target_encoder = None, None, None, None, None

def load_ml_assets():
    global gbr, rfc, scaler, meta, target_encoder
    try:
        gbr = joblib.load("models/gbr_exam_model.pkl")
        rfc = joblib.load("models/rfc_package_model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        meta = joblib.load("models/features_meta.pkl")
        target_encoder = joblib.load("models/target_encoder.pkl")
        print("Models successfully loaded into memory.")
    except Exception as e:
        print(f"Error loading models: {e}. Make sure you ran train.py first!")

load_ml_assets()

# --- 2. DATA SCHEMAS ---
class StudentInput(BaseModel):
    cgpa: float
    attendance: float
    study_time: float
    lms_engagement: float
    backlogs: int
    internships: int

class RetrainInput(StudentInput):
    actual_exam: float
    actual_pkg: str

# --- 3. PAGE ROUTING ---

# Route 1: The Landing Page
@app.get("/", response_class=HTMLResponse)
async def serve_landing_page():
    if not os.path.exists("index.html"):
        return "<h1>Error: index.html (Landing Page) not found</h1>"
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

# Route 2: The Actual App Dashboard
@app.get("/dashboard", response_class=HTMLResponse)
async def serve_dashboard():
    if not os.path.exists("dashboard.html"):
        return "<h1>Error: dashboard.html not found. Did you rename your old index.html?</h1>"
    with open("dashboard.html", "r", encoding="utf-8") as f:
        return f.read()

# Route 3: Pricing Page
@app.get("/pricing", response_class=HTMLResponse)
async def serve_pricing():
    if not os.path.exists("pricing.html"):
        return "<h1>Error: pricing.html not found. Make sure it is in the project folder.</h1>"
    with open("pricing.html", "r", encoding="utf-8") as f:
        return f.read()

# Route 4: Contact Page
@app.get("/contact", response_class=HTMLResponse)
async def serve_contact():
    if not os.path.exists("contact.html"):
        return "<h1>Error: contact.html not found. Make sure it is in the project folder.</h1>"
    with open("contact.html", "r", encoding="utf-8") as f:
        return f.read()

# --- 4. PREDICT API ---
@app.post("/api/predict")
async def predict_performance(student: StudentInput):
    data = {
        'Attendance %': student.attendance, 'Study Time (Hrs/Wk)': student.study_time, 'LMS Engagement Score': student.lms_engagement,
        'SGPA Sem 1': student.cgpa, 'SGPA Sem 2': student.cgpa, 'SGPA Sem 3': student.cgpa, 'SGPA Sem 4': student.cgpa,
        'SGPA Sem 5': student.cgpa, 'SGPA Sem 6': student.cgpa, 'SGPA Sem 7': student.cgpa, 'SGPA Sem 8': student.cgpa,
        'CGPA': student.cgpa, 'Active Backlogs': student.backlogs, 'Internships Completed': student.internships
    }
    
    df_input = pd.DataFrame([data])
    df_input[meta['numeric_cols']] = scaler.transform(df_input[meta['numeric_cols']])
    
    pred_exam = gbr.predict(df_input)[0]
    pred_pkg = target_encoder.inverse_transform(rfc.predict(df_input))[0]
    
    return {
        "status": "success",
        "predicted_exam_score": round(float(pred_exam), 1),
        "predicted_package": str(pred_pkg)
    }

# --- 5. RETRAIN API ---
@app.post("/api/retrain")
async def retrain_models(data: RetrainInput):
    try:
        new_row = {
            'Attendance %': data.attendance, 'Study Time (Hrs/Wk)': data.study_time, 'LMS Engagement Score': data.lms_engagement,
            'SGPA Sem 1': data.cgpa, 'SGPA Sem 2': data.cgpa, 'SGPA Sem 3': data.cgpa, 'SGPA Sem 4': data.cgpa,
            'SGPA Sem 5': data.cgpa, 'SGPA Sem 6': data.cgpa, 'SGPA Sem 7': data.cgpa, 'SGPA Sem 8': data.cgpa,
            'CGPA': data.cgpa, 'Active Backlogs': data.backlogs, 'Internships Completed': data.internships,
            'Exam Score': data.actual_exam, 'Placement Package': data.actual_pkg
        }
        
        csv_file = "student_data.csv"
        df = pd.read_csv(csv_file)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(csv_file, index=False)
        
        subprocess.run(["python", "train.py"], check=True)
        load_ml_assets()
        
        return {"status": "success", "message": f"Successfully appended to DB. Total records: {len(df)}. Models recompiled and reloaded."}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
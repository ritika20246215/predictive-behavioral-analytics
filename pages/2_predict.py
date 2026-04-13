import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.markdown("<h2>Academic Interaction Profile</h2>", unsafe_allow_html=True)
st.markdown("<p style='color: #8C92A6; font-size: 0.9rem;'>Dynamic prediction portal</p>", unsafe_allow_html=True)

def load_assets():
    try:
        gbr = joblib.load("models/gbr_exam_model.pkl")
        rfc = joblib.load("models/rfc_package_model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        meta = joblib.load("models/features_meta.pkl")
        target_encoder = joblib.load("models/target_encoder.pkl")
        label_encoders = joblib.load("models/label_encoders.pkl")
        return gbr, rfc, scaler, meta, target_encoder, label_encoders
    except:
        return None, None, None, None, None, None

gbr, rfc, scaler, meta, target_encoder, label_encoders = load_assets()

if gbr is None:
    st.error("Models missing.")
    st.stop()

st.markdown("<div class='sidebar-category'>1. YOUR ACADEMIC STATUS</div>", unsafe_allow_html=True)
status = st.radio("Are you currently enrolled or graduated?", ["Currently Enrolled", "B.Tech Completed"], label_visibility="collapsed")

current_sem = 8
if status == "Currently Enrolled":
    st.markdown("<div class='sidebar-category'>2. YOUR PROGRESSION</div>", unsafe_allow_html=True)
    current_sem = st.slider("What is your Current Semester?", 1, 7, 3)

with st.form("predict_form"):
    st.markdown("<div class='sidebar-category'>BEHAVIORAL ENGAGEMENT</div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    att = c1.number_input("Attendance %", 0, 100, 75)
    study = c2.number_input("Study Time (Hrs/Wk)", 0.0, 40.0, 15.0)
    lms = c3.number_input("LMS Engagement Score", 0, 100, 70)
    
    st.markdown("<div class='sidebar-category'>ACADEMIC PERFORMANCE</div>", unsafe_allow_html=True)
    
    sgpas = [7.0] * 8 # Default padded
    
    if status == "Currently Enrolled":
        st.caption(f"Please enter your SGPAs up to Sem {current_sem}.")
        cols = st.columns(min(current_sem, 4))
        for i in range(current_sem):
            if i == 4 and current_sem > 4:
                cols = st.columns(current_sem - 4)
            sgpas[i] = cols[i % 4].number_input(f"SGPA Sem {i+1}", 0.0, 10.0, 7.0)
        
        # Calculate dynamic CGPA from visible SGPAs
        visible_sgpas = sgpas[:current_sem]
        cgpa = sum(visible_sgpas) / current_sem if current_sem > 0 else 0.0
        
        # Pad future SGPAs with current CGPA to impute
        for i in range(current_sem, 8):
            sgpas[i] = cgpa
            
        backlogs = 0
        interns = 0
        prediction_target = "Exam Score"
        
    else: # Graduated
        c4, c5, c6, c7 = st.columns(4)
        sgpas[0] = c4.number_input("SGPA Sem 1", 0.0, 10.0, 7.5)
        sgpas[1] = c5.number_input("SGPA Sem 2", 0.0, 10.0, 7.2)
        sgpas[2] = c6.number_input("SGPA Sem 3", 0.0, 10.0, 6.8)
        sgpas[3] = c7.number_input("SGPA Sem 4", 0.0, 10.0, 7.1)
        
        cb4, cb5, cb6, cb7 = st.columns(4)
        sgpas[4] = cb4.number_input("SGPA Sem 5", 0.0, 10.0, 7.3)
        sgpas[5] = cb5.number_input("SGPA Sem 6", 0.0, 10.0, 7.5)
        sgpas[6] = cb6.number_input("SGPA Sem 7", 0.0, 10.0, 8.0)
        sgpas[7] = cb7.number_input("SGPA Sem 8", 0.0, 10.0, 8.2)
        
        cgpa = sum(sgpas) / 8.0
        
        st.markdown("<div class='sidebar-category'>MILESTONES & BLOCKERS</div>", unsafe_allow_html=True)
        c8, c9 = st.columns(2)
        backlogs = c8.number_input("Active Backlogs at Graduation", 0, 5, 0)
        interns = c9.number_input("Internships Completed (Sem 6+)", 0, 3, 1)
        prediction_target = "Placement Package"

    submit = st.form_submit_button(f"Predict {prediction_target} →", type="primary")

if submit:
    # Build dataframe strictly matching the 14 features order
    data = {
        'Attendance %': att,
        'Study Time (Hrs/Wk)': study,
        'LMS Engagement Score': lms,
        'SGPA Sem 1': sgpas[0],
        'SGPA Sem 2': sgpas[1],
        'SGPA Sem 3': sgpas[2],
        'SGPA Sem 4': sgpas[3],
        'SGPA Sem 5': sgpas[4],
        'SGPA Sem 6': sgpas[5],
        'SGPA Sem 7': sgpas[6],
        'SGPA Sem 8': sgpas[7],
        'CGPA': cgpa,
        'Active Backlogs': backlogs,
        'Internships Completed': interns
    }
    
    df_input = pd.DataFrame([data])
    num_cols = meta['numeric_cols']
    df_input[num_cols] = scaler.transform(df_input[num_cols])
    
    pred_exam = gbr.predict(df_input)[0]
    pred_pkg_encoded = rfc.predict(df_input)
    pred_pkg = target_encoder.inverse_transform(pred_pkg_encoded)[0]
    
    st.success("Target analysis complete!")
    
    if status == "Currently Enrolled":
        st.markdown(f"""
        <div class="metric-card gbr">
            <div class="metric-title" style="color: #F9D423;">Predicted Next Exam Score</div>
            <div class="metric-value yellow">{pred_exam:.1f} <span style="font-size: 1rem; color: #8C92A6;">/ 100</span></div>
            <div class="metric-sub">based on habits and SGPAs up to Sem {current_sem}</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.warning("⚠️ Placement Package predictions are heavily restricted to students who have completed B.Tech (Sem 8).")
    else:
        st.markdown(f"""
        <div class="metric-card rfc">
            <div class="metric-title" style="color: #00F2FE;">Predicted Placement Package</div>
            <div class="metric-value cyan">{pred_pkg}</div>
            <div class="metric-sub">based on your completed 8-semester profile</div>
        </div>
        """, unsafe_allow_html=True)

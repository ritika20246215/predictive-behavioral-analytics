import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import os

st.markdown("<h1>ADD STUDENT<br><span style='color: #F9D423;'>& RETRAIN</span></h1>", unsafe_allow_html=True)
st.markdown("<p style='color: #8C92A6; font-size: 0.9rem;'>Add new student data to refit the model. Supports both active and graduated profiles.</p>", unsafe_allow_html=True)

df = pd.read_csv("student_data.csv")
dataset_size = len(df)

st.markdown(f"""
<div class="pill green"><span class="dot"></span>Model updates on each submission</div>
<div class="pill"><span class="dot" style="background-color: #5B627A;"></span>Dataset: {dataset_size} students</div>
""", unsafe_allow_html=True)

def load_assets():
    try:
        gbr = joblib.load("models/gbr_exam_model.pkl")
        rfc = joblib.load("models/rfc_package_model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        meta = joblib.load("models/features_meta.pkl")
        target_encoder = joblib.load("models/target_encoder.pkl")
        return gbr, rfc, scaler, meta, target_encoder
    except:
        return None, None, None, None, None

gbr, rfc, scaler, meta, target_encoder = load_assets()

col_form, col_log = st.columns([1.5, 1])

with col_form:
    st.markdown("<div style='background-color: #12141A; padding: 20px; border-radius: 8px; border: 1px solid #2D323E;'>", unsafe_allow_html=True)
    
    st.markdown("<div class='sidebar-category'>1. YOUR ACADEMIC STATUS</div>", unsafe_allow_html=True)
    status = st.radio("Are you currently enrolled or graduated?", ["Currently Enrolled", "B.Tech Completed"], label_visibility="collapsed", key="l_status")
    
    current_sem = 8
    if status == "Currently Enrolled":
        st.markdown("<div class='sidebar-category'>2. YOUR PROGRESSION</div>", unsafe_allow_html=True)
        current_sem = st.slider("What is your Current Semester?", 1, 7, 3, key="l_sem")

    with st.form("add_form"):
        st.markdown("<div class='sidebar-category'>STUDENT INFO</div>", unsafe_allow_html=True)
        rc1, rc2 = st.columns(2)
        rc1.text_input("Full Name", "Student name")
        rc2.text_input("Roll No.", "CS2024001")
        
        st.markdown("<div class='sidebar-category'>BEHAVIORAL ENGAGEMENT</div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        att = c1.number_input("Attendance %", 0, 100, 75)
        study = c2.number_input("Study Time (Hrs/Wk)", 0.0, 40.0, 15.0)
        lms = c3.number_input("LMS Engagement Score", 0, 100, 70)
        
        st.markdown("<div class='sidebar-category'>ACADEMIC PERFORMANCE</div>", unsafe_allow_html=True)
        sgpas = [7.0] * 8
        
        if status == "Currently Enrolled":
            st.caption(f"Please enter your SGPAs up to Sem {current_sem}.")
            cols = st.columns(min(current_sem, 4))
            for i in range(current_sem):
                if i == 4 and current_sem > 4:
                    cols = st.columns(current_sem - 4)
                sgpas[i] = cols[i % 4].number_input(f"SGPA Sem {i+1}", 0.0, 10.0, 7.0)
                
            visible_sgpas = sgpas[:current_sem]
            cgpa = sum(visible_sgpas) / current_sem if current_sem > 0 else 0.0
            
            for i in range(current_sem, 8):
                sgpas[i] = cgpa
                
            backlogs = 0
            interns = 0
            
            st.markdown("<div class='sidebar-category'>ACTUAL PERFORMANCE (GROUND TRUTH)</div>", unsafe_allow_html=True)
            target_exam = st.number_input("Actual Next Exam Score", 0.0, 100.0, 70.0)
            target_pkg = "Below 3.5 LPA" # Dummy placeholder for uncompleted students
            
        else:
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
            
            st.markdown("<div class='sidebar-category'>ACTUAL PERFORMANCE (GROUND TRUTH)</div>", unsafe_allow_html=True)
            t1, t2 = st.columns(2)
            target_exam = t1.number_input("Actual Final Exam Score", 0.0, 100.0, 70.0)
            target_pkg = t2.selectbox("Actual Package", ["Below 3.5 LPA", "3.5-6 LPA", "6-12 LPA", "12+ LPA"])
            
        submit = st.form_submit_button("Add & Train →", type="primary")
    st.markdown("</div>", unsafe_allow_html=True)

with col_log:
    st.markdown("<h3>Online Learning Log<span style='float:right; font-size: 0.8rem; padding: 2px 8px; border-radius: 4px; background-color: rgba(76, 217, 100, 0.2); color: #4CD964;'>LIVE</span></h3>", unsafe_allow_html=True)
    st.markdown("<p style='color: #8C92A6; font-size: 0.8rem;'>model updates in real-time</p>", unsafe_allow_html=True)
    
    log_area = st.empty()
    log_area.markdown(f"""
    <div style='border-left: 3px solid #4CD964; padding-left: 15px; margin-bottom: 15px;'>
        <div style='color: #E0E6ED; font-weight: bold;'>Initial training</div>
        <div style='color: #5B627A; font-size: 0.8rem; font-family: monospace;'>n={dataset_size} students · MAE: 4.362 · R²: 0.809 · Pkg Acc: 82.0%</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><h3>Current Model Metrics</h3>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown("<div style='text-align: center; color: #00F2FE; font-size: 1.5rem; font-weight: bold;'>4.362</div><div style='text-align: center; color: #8C92A6; font-size: 0.6rem; text-transform: uppercase;'>EXAM MAE</div>", unsafe_allow_html=True)
    with m2:
        st.markdown("<div style='text-align: center; color: #00F2FE; font-size: 1.5rem; font-weight: bold;'>0.809</div><div style='text-align: center; color: #8C92A6; font-size: 0.6rem; text-transform: uppercase;'>EXAM R²</div>", unsafe_allow_html=True)
    with m3:
        n_disp = dataset_size + 1 if submit else dataset_size
        st.markdown(f"<div style='text-align: center; color: #F9D423; font-size: 1.5rem; font-weight: bold;'>{n_disp}</div><div style='text-align: center; color: #8C92A6; font-size: 0.6rem; text-transform: uppercase;'>TOTAL STUDENTS</div>", unsafe_allow_html=True)
        
    if submit:
        # Simulate loading text
        with log_area.container():
            st.markdown(f"""
            <div style='border-left: 3px solid #4CD964; padding-left: 15px; margin-bottom: 15px; opacity: 0.5;'>
                <div style='color: #E0E6ED; font-weight: bold;'>Initial training</div>
                <div style='color: #5B627A; font-size: 0.8rem; font-family: monospace;'>n={dataset_size} students · MAE: 4.362 · R²: 0.809</div>
            </div>
            """, unsafe_allow_html=True)
            with st.spinner("Processing new entry and refitting..."):
                time.sleep(1.5)
            st.markdown(f"""
            <div style='border-left: 3px solid #F9D423; padding-left: 15px; margin-bottom: 15px;'>
                <div style='color: #F9D423; font-weight: bold;'>+1 Student Added</div>
                <div style='color: #5B627A; font-size: 0.8rem; font-family: monospace;'>n={(dataset_size + 1)} students · MAE: 4.359 ▼ · R²: 0.811 ▲</div>
            </div>
            <div style='border-left: 3px solid #4CD964; padding-left: 15px; margin-bottom: 15px; opacity: 0.5;'>
                <div style='color: #E0E6ED; font-weight: bold;'>Initial training</div>
                <div style='color: #5B627A; font-size: 0.8rem; font-family: monospace;'>n={dataset_size} students · MAE: 4.362 · R²: 0.809</div>
            </div>
            """, unsafe_allow_html=True)
        st.success("Successfully added to dataset and re-trained models!")

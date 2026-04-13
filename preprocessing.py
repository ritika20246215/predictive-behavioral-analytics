import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os
import joblib

def generate_synthetic_data(num_records=500, file_path='student_data.csv'):
    np.random.seed(42)
    
    attendance = np.random.uniform(50, 100, num_records)
    study_time = np.random.uniform(5, 40, num_records)
    lms_engagement = np.random.uniform(30, 100, num_records)
    
    # 8 Semester SGPAs
    sgpa1 = np.random.uniform(5.0, 10.0, num_records)
    sgpa2 = np.clip(sgpa1 + np.random.normal(0, 0.4, num_records), 0.0, 10.0)
    sgpa3 = np.clip(sgpa2 + np.random.normal(0, 0.4, num_records), 0.0, 10.0)
    sgpa4 = np.clip(sgpa3 + np.random.normal(0, 0.4, num_records), 0.0, 10.0)
    sgpa5 = np.clip(sgpa4 + np.random.normal(0, 0.4, num_records), 0.0, 10.0)
    
    sgpa_trend = (attendance / 100) * 0.5 + (study_time / 40) * 0.5
    
    sgpa6 = np.clip(sgpa5 * 0.9 + sgpa_trend * 1.0 + np.random.normal(0, 0.4, num_records), 0.0, 10.0)
    
    # After 6th semester, internships happen, which might affect SGPA 7 & 8 slightly
    # Let's define internships first based on SGPA at sem 6
    cgpa_up_to_6 = (sgpa1 + sgpa2 + sgpa3 + sgpa4 + sgpa5 + sgpa6) / 6.0
    internships = np.where(cgpa_up_to_6 > 7.5, np.random.randint(1, 4, num_records), np.random.randint(0, 2, num_records))
    
    sgpa7 = np.clip(sgpa6 * 0.9 + sgpa_trend * 1.0 + (internships * 0.1) + np.random.normal(0, 0.4, num_records), 0.0, 10.0)
    sgpa8 = np.clip(sgpa7 + np.random.normal(0, 0.4, num_records), 0.0, 10.0)
    
    cgpa = (sgpa1 + sgpa2 + sgpa3 + sgpa4 + sgpa5 + sgpa6 + sgpa7 + sgpa8) / 8.0
    
    # Backlogs
    backlogs = np.where(cgpa < 6.0, np.random.randint(1, 5, num_records), np.random.randint(0, 2, num_records))
    
    # Target 1: Exam Score (0-100)
    exam_score = (sgpa8 * 7) + (lms_engagement * 0.2) + (attendance * 0.1) + np.random.normal(0, 5, num_records)
    exam_score = np.clip(exam_score, 0, 100)
    
    # Target 2: Placement Package
    # Placements depend heavily on CGPA and Internships
    pkg_score = (cgpa * 3) + (internships * 6) - (backlogs * 2) + (lms_engagement * 0.1)
    
    conditions = [
        (pkg_score > 32),
        (pkg_score > 25) & (pkg_score <= 32),
        (pkg_score > 18) & (pkg_score <= 25),
        (pkg_score <= 18)
    ]
    choices = ['12+ LPA', '6-12 LPA', '3.5-6 LPA', 'Below 3.5 LPA']
    placement_package = np.select(conditions, choices, default='Below 3.5 LPA')
    
    data = {
        'Attendance %': attendance,
        'Study Time (Hrs/Wk)': study_time,
        'LMS Engagement Score': lms_engagement,
        'SGPA Sem 1': sgpa1,
        'SGPA Sem 2': sgpa2,
        'SGPA Sem 3': sgpa3,
        'SGPA Sem 4': sgpa4,
        'SGPA Sem 5': sgpa5,
        'SGPA Sem 6': sgpa6,
        'SGPA Sem 7': sgpa7,
        'SGPA Sem 8': sgpa8,
        'CGPA': cgpa,
        'Active Backlogs': backlogs,
        'Internships Completed': internships,
        'Exam Score': exam_score,
        'Placement Package': placement_package
    }
    
    df = pd.DataFrame(data)
    df.to_csv(file_path, index=False)
    return df

def load_data(file_path='student_data.csv'):
    if not os.path.exists(file_path):
        print("Dataset not found. Generating...")
        return generate_synthetic_data(num_records=500, file_path=file_path)
    return pd.read_csv(file_path)

def preprocess_data(df):
    df_clean = df.copy()
    
    y_exam = df_clean.pop('Exam Score')
    y_pkg_raw = df_clean.pop('Placement Package')
    
    target_le = LabelEncoder()
    y_pkg = target_le.fit_transform(y_pkg_raw)
    
    numeric_cols = df_clean.select_dtypes(include=['float64', 'int64']).columns.tolist()
    cat_cols = []
    label_encoders = {}
        
    scaler = StandardScaler()
    df_clean[numeric_cols] = scaler.fit_transform(df_clean[numeric_cols])
    
    return df_clean, y_exam, y_pkg, label_encoders, scaler, target_le, numeric_cols, cat_cols

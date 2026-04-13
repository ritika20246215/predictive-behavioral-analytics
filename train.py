import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score

os.makedirs('models', exist_ok=True)

def generate_initial_data(file_path='student_data.csv', num_records=500):
    print("Dataset not found. Generating initial synthetic data...")
    np.random.seed(42)
    attendance = np.random.uniform(50, 100, num_records)
    study_time = np.random.uniform(5, 40, num_records)
    lms_engagement = np.random.uniform(30, 100, num_records)
    
    sgpa1 = np.random.uniform(5.0, 10.0, num_records)
    sgpa2 = np.clip(sgpa1 + np.random.normal(0, 0.4, num_records), 0.0, 10.0)
    sgpa3 = np.clip(sgpa2 + np.random.normal(0, 0.4, num_records), 0.0, 10.0)
    sgpa4 = np.clip(sgpa3 + np.random.normal(0, 0.4, num_records), 0.0, 10.0)
    sgpa5 = np.clip(sgpa4 + np.random.normal(0, 0.4, num_records), 0.0, 10.0)
    
    sgpa_trend = (attendance / 100) * 0.5 + (study_time / 40) * 0.5
    sgpa6 = np.clip(sgpa5 * 0.9 + sgpa_trend * 1.0 + np.random.normal(0, 0.4, num_records), 0.0, 10.0)
    
    cgpa_up_to_6 = (sgpa1 + sgpa2 + sgpa3 + sgpa4 + sgpa5 + sgpa6) / 6.0
    internships = np.where(cgpa_up_to_6 > 7.5, np.random.randint(1, 4, num_records), np.random.randint(0, 2, num_records))
    
    sgpa7 = np.clip(sgpa6 * 0.9 + sgpa_trend * 1.0 + (internships * 0.1) + np.random.normal(0, 0.4, num_records), 0.0, 10.0)
    sgpa8 = np.clip(sgpa7 + np.random.normal(0, 0.4, num_records), 0.0, 10.0)
    cgpa = (sgpa1 + sgpa2 + sgpa3 + sgpa4 + sgpa5 + sgpa6 + sgpa7 + sgpa8) / 8.0
    backlogs = np.where(cgpa < 6.0, np.random.randint(1, 5, num_records), np.random.randint(0, 2, num_records))
    
    exam_score = (sgpa8 * 7) + (lms_engagement * 0.2) + (attendance * 0.1) + np.random.normal(0, 5, num_records)
    exam_score = np.clip(exam_score, 0, 100)
    
    pkg_score = (cgpa * 3) + (internships * 6) - (backlogs * 2) + (lms_engagement * 0.1)
    conditions = [
        (pkg_score > 32),
        (pkg_score > 25) & (pkg_score <= 32),
        (pkg_score > 18) & (pkg_score <= 25),
        (pkg_score <= 18)
    ]
    choices = ['12+ LPA', '6-12 LPA', '3.5-6 LPA', 'Below 3.5 LPA']
    placement_package = np.select(conditions, choices, default='Below 3.5 LPA')
    
    df = pd.DataFrame({
        'Attendance %': attendance, 'Study Time (Hrs/Wk)': study_time, 'LMS Engagement Score': lms_engagement,
        'SGPA Sem 1': sgpa1, 'SGPA Sem 2': sgpa2, 'SGPA Sem 3': sgpa3, 'SGPA Sem 4': sgpa4,
        'SGPA Sem 5': sgpa5, 'SGPA Sem 6': sgpa6, 'SGPA Sem 7': sgpa7, 'SGPA Sem 8': sgpa8,
        'CGPA': cgpa, 'Active Backlogs': backlogs, 'Internships Completed': internships,
        'Exam Score': exam_score, 'Placement Package': placement_package
    })
    df.to_csv(file_path, index=False)
    print(f"Generated base dataset: {file_path}")
    return df

def train_and_save_models():
    if os.path.exists('student_data.csv'):
        df = pd.read_csv('student_data.csv')
        print(f"Loaded dataset with {len(df)} records.")
    else:
        df = generate_initial_data()
    
    y_exam = df['Exam Score']
    y_pkg_raw = df['Placement Package']
    X = df.drop(columns=['Exam Score', 'Placement Package'])
    
    target_encoder = LabelEncoder()
    y_pkg = target_encoder.fit_transform(y_pkg_raw)
    
    scaler = StandardScaler()
    numeric_cols = X.select_dtypes(include=['float64', 'int64']).columns.tolist()
    X_scaled = X.copy()
    X_scaled[numeric_cols] = scaler.fit_transform(X[numeric_cols])
    
    X_train, X_test, ye_train, ye_test, yp_train, yp_test = train_test_split(
        X_scaled, y_exam, y_pkg, test_size=0.2, random_state=42
    )
    
    print("Training GBR (Exam Model)...")
    gbr_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    gbr_model.fit(X_train, ye_train)
    
    print("Training RFC (Package Model)...")
    rfc_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rfc_model.fit(X_train, yp_train)
    
    joblib.dump(gbr_model, "models/gbr_exam_model.pkl")
    joblib.dump(rfc_model, "models/rfc_package_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(target_encoder, "models/target_encoder.pkl")
    joblib.dump({'numeric_cols': numeric_cols, 'cat_cols': []}, "models/features_meta.pkl")
    
    print("--- Training Complete & Models Saved ---")

if __name__ == "__main__":
    train_and_save_models()
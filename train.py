import joblib
from preprocessing import load_data, preprocess_data
from model import build_models
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score
import os

print("Loading data...")
# Force regenerate to fit new schema
if os.path.exists("student_data.csv"):
    os.remove("student_data.csv")
df = load_data()

print("Preprocessing data...")
X, y_exam, y_pkg, label_encoders, scaler, target_le, numeric_cols, cat_cols = preprocess_data(df)

print("Building models...")
X_train, X_test, ye_train, ye_test, yp_train, yp_test, gbr_model, rfc_model = build_models(X, y_exam, y_pkg)

print("Evaluating GBR (Exam Score)...")
exam_preds = gbr_model.predict(X_test)
print(f"Exam MAE: {mean_absolute_error(ye_test, exam_preds):.3f}")
print(f"Exam R2: {r2_score(ye_test, exam_preds):.3f}")

print("Evaluating RFC (Package)...")
pkg_preds = rfc_model.predict(X_test)
print(f"Package Accuracy: {accuracy_score(yp_test, pkg_preds) * 100:.1f}%")

print("Saving models and transformers...")
os.makedirs("models", exist_ok=True)
joblib.dump(gbr_model, "models/gbr_exam_model.pkl")
joblib.dump(rfc_model, "models/rfc_package_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(target_le, "models/target_encoder.pkl")
joblib.dump(label_encoders, "models/label_encoders.pkl")

# Save meta for Streamlit
joblib.dump({'numeric_cols': numeric_cols, 'cat_cols': cat_cols}, "models/features_meta.pkl")

print("Done! You can now run the app.")

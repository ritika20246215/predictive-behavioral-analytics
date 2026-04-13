from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
import pandas as pd

def build_models(X, y_exam, y_pkg):
    """
    Fits Exam Score Regression model and Package Classification model.
    """
    X_train, X_test, ye_train, ye_test, yp_train, yp_test = train_test_split(
        X, y_exam, y_pkg, test_size=0.2, random_state=42
    )
    
    # 1. Exam Score Model (Gradient Boosting Regressor)
    gbr_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    gbr_model.fit(X_train, ye_train)
    
    # 2. Package Prediction Model (Random Forest Classifier)
    rfc_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rfc_model.fit(X_train, yp_train)
    
    return X_train, X_test, ye_train, ye_test, yp_train, yp_test, gbr_model, rfc_model

def get_feature_importance(model, feature_names):
    """Returns a sorted dataframe of feature importances."""
    importances = model.feature_importances_
    df_imp = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    df_imp = df_imp.sort_values(by='Importance', ascending=False)
    return df_imp
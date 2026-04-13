from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def evaluate_model(y_true, y_pred, model_name="Model"):
    """
    Calculates Accuracy, Precision, Recall, F1 Score.
    Note: Using weighted average for multiclass.
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    return {
        'Model': model_name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1 Score': f1
    }

def plot_confusion_matrix(y_true, y_pred, target_names):
    """Generates a confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names, ax=ax)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    return fig

def define_risk_levels(predicted_grades_encoded, target_le):
    """
    Classifies students into risk categories based on their grade.
    Assumes grades are mapped to string values (A, B, C, D, F).
    """
    risk_mapping = {
        'A': 'Low Risk',
        'B': 'Low Risk',
        'C': 'Medium Risk',
        'D': 'High Risk',
        'F': 'High Risk'
    }
    string_grades = target_le.inverse_transform(predicted_grades_encoded)
    return [risk_mapping.get(g, 'Unknown') for g in string_grades]

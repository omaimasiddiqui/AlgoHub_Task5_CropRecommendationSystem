import pandas as pd
import logging
import joblib
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, classification_report, confusion_matrix
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_test_data(filepath: str, le):
    """Recreates the exact test split from Phase 5 using the same random seed."""
    df = pd.read_csv(filepath)
    X = df.drop(columns=['label'])
    y = df['label']
    
    # Encode labels
    y_encoded = le.transform(y)
    
    # Stratified split using random_state=42 matches the training phase
    _, X_test, _, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    return X_test, y_test

def evaluate_model(model, X_test, y_test, model_name, le):
    """Evaluates a model and returns metrics and the classification report."""
    y_pred = model.predict(X_test)
    
    # Calculate core metrics using 'weighted' average for multiclass
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average='weighted'),
        "recall": recall_score(y_test, y_pred, average='weighted'),
        "f1_score": f1_score(y_test, y_pred, average='weighted')
    }
    
    logging.info(f"\n--- {model_name} Evaluation ---")
    logging.info(f"Accuracy: {metrics['accuracy']:.4f}")
    logging.info(f"F1 Score: {metrics['f1_score']:.4f}")
    
    # Generate full string reports for debugging
    class_report = classification_report(y_test, y_pred, target_names=le.classes_)
    cm = confusion_matrix(y_test, y_pred).tolist() # Convert to list for JSON serialization
    
    metrics["classification_report"] = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    metrics["confusion_matrix"] = cm
    
    return metrics

def run_evaluation() -> None:
    logging.info("Starting Model Evaluation Phase...")
    
    try:
        # 1. Load artifacts
        rf = joblib.load("../models/rf_candidate.pkl")
        xgb = joblib.load("../models/xgb_candidate.pkl")
        scaler = joblib.load("../models/scaler.pkl")
        le = joblib.load("../models/label_encoder.pkl")
        
        # 2. Load and prep test data
        X_test_raw, y_test = load_test_data("../data/engineered_crop_data.csv", le)
        X_test = scaler.transform(X_test_raw) # Crucial: only transform, do not fit
        
        # 3. Evaluate both models
        rf_metrics = evaluate_model(rf, X_test, y_test, "Random Forest", le)
        xgb_metrics = evaluate_model(xgb, X_test, y_test, "XGBoost", le)
        
        # 4. Compare and select best
        if rf_metrics["accuracy"] >= xgb_metrics["accuracy"]:
            best_model_name = "Random_Forest"
        else:
            best_model_name = "XGBoost"
            
        logging.info(f"🏆 Best Model Automatically Selected: {best_model_name.replace('_', ' ')}")
        
        # 5. Save metrics
        report = {
            "best_model": best_model_name,
            "models": {
                "Random_Forest": rf_metrics,
                "XGBoost": xgb_metrics
            }
        }
        
        metrics_path = "../models/metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(report, f, indent=4)
            
        logging.info(f"Metrics report saved to {metrics_path}")

    except Exception as e:
        logging.error(f"Evaluation failed: {e}")

if __name__ == "__main__":
    run_evaluation()
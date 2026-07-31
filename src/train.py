import pandas as pd
import numpy as np
import logging
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_data(filepath: str):
    return pd.read_csv(filepath)

def prepare_data(df: pd.DataFrame):
    """Splits data, encodes labels, and scales features."""
    logging.info("Preparing data for training...")
    
    X = df.drop(columns=['label'])
    y = df['label']
    
    # Encode target labels (XGBoost requires numeric targets)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Train-test split (80/20) - Using random_state=42 for reproducibility across scripts
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    return X_train_scaled, y_train, scaler, le

def train_random_forest(X_train, y_train):
    """Trains and tunes a Random Forest Classifier."""
    logging.info("Starting Random Forest Hyperparameter Tuning...")
    
    rf = RandomForestClassifier(random_state=42)
    
    param_dist = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    # RandomizedSearchCV is faster than GridSearchCV and usually just as effective
    rf_search = RandomizedSearchCV(
        estimator=rf, param_distributions=param_dist, 
        n_iter=10, cv=3, scoring='accuracy', n_jobs=-1, random_state=42
    )
    
    rf_search.fit(X_train, y_train)
    logging.info(f"Best RF Parameters: {rf_search.best_params_}")
    return rf_search.best_estimator_

def train_xgboost(X_train, y_train):
    """Trains and tunes an XGBoost Classifier."""
    logging.info("Starting XGBoost Hyperparameter Tuning...")
    
    xgb = XGBClassifier(eval_metric='mlogloss', random_state=42)
    
    param_dist = {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }
    
    xgb_search = RandomizedSearchCV(
        estimator=xgb, param_distributions=param_dist, 
        n_iter=10, cv=3, scoring='accuracy', n_jobs=-1, random_state=42
    )
    
    xgb_search.fit(X_train, y_train)
    logging.info(f"Best XGB Parameters: {xgb_search.best_params_}")
    return xgb_search.best_estimator_

def save_artifacts(rf_model, xgb_model, scaler, le):
    """Temporarily saves models and transformers for the evaluation phase."""
    Path("../models").mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_model, "../models/rf_candidate.pkl")
    joblib.dump(xgb_model, "../models/xgb_candidate.pkl")
    joblib.dump(scaler, "../models/scaler.pkl")
    joblib.dump(le, "../models/label_encoder.pkl")
    logging.info("Candidate models and transformers saved successfully.")

if __name__ == "__main__":
    INPUT_FILE = "../data/engineered_crop_data.csv"
    
    try:
        # Load and prep
        data = load_data(INPUT_FILE)
        X_train, y_train, scaler, le = prepare_data(data)
        
        # Train
        best_rf = train_random_forest(X_train, y_train)
        best_xgb = train_xgboost(X_train, y_train)
        
        # Save
        save_artifacts(best_rf, best_xgb, scaler, le)
        
    except Exception as e:
        logging.error(f"Training pipeline failed: {e}")
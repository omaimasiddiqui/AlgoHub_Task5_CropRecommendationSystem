import joblib
import numpy as np
import pandas as pd
import logging
from backend.config import BEST_MODEL_PATH, SCALER_PATH, ENCODER_PATH

logger = logging.getLogger(__name__)

class CropPredictor:
    def __init__(self):
        try:
            self.model = joblib.load(BEST_MODEL_PATH)
            self.scaler = joblib.load(SCALER_PATH)
            self.encoder = joblib.load(ENCODER_PATH)
            logger.info("Models and transformers loaded into memory successfully.")
        except Exception as e:
            logger.error(f"Error loading model artifacts: {e}")
            raise

    def _engineer_features(self, input_data: dict) -> pd.DataFrame:
        """Applies the exact same feature engineering logic from Phase 3."""
        df = pd.DataFrame([input_data])
        epsilon = 1e-5
        
        df['Total_NPK'] = df['N'] + df['P'] + df['K']
        df['N_Ratio'] = df['N'] / (df['Total_NPK'] + epsilon)
        df['P_Ratio'] = df['P'] / (df['Total_NPK'] + epsilon)
        df['K_Ratio'] = df['K'] / (df['Total_NPK'] + epsilon)
        
        conditions = [
            (df['ph'] < 5.5),
            (df['ph'] >= 5.5) & (df['ph'] <= 7.5),
            (df['ph'] > 7.5)
        ]
        df['pH_Category'] = np.select(conditions, [0, 1, 2], default=1)
        
        df['Moisture_Index'] = (df['humidity'] * df['rainfall']) / 100
        df['Heat_Index'] = (df['temperature'] * df['humidity']) / 100
        
        return df

    def predict(self, input_data: dict) -> dict:
        # 1. Recreate Feature Space
        df_engineered = self._engineer_features(input_data)
        
        # 2. Scale Features
        X_scaled = self.scaler.transform(df_engineered)
        
        # 3. Get Predictions and Probabilities
        pred_idx = self.model.predict(X_scaled)[0]
        probabilities = self.model.predict_proba(X_scaled)[0]
        
        # Extract Top 3 predictions
        top_3_idx = np.argsort(probabilities)[-3:][::-1]
        
        recommended_crop = self.encoder.inverse_transform([pred_idx])[0]
        confidence = float(probabilities[pred_idx])
        
        alternative_crops = []
        for idx in top_3_idx[1:]:
            crop_name = self.encoder.inverse_transform([idx])[0]
            prob = float(probabilities[idx])
            alternative_crops.append({"crop": crop_name, "probability": round(prob, 4)})
            
        return {
            "recommended_crop": recommended_crop,
            "confidence": round(confidence, 4),
            "alternative_crops": alternative_crops
        }
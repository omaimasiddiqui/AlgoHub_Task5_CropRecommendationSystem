import pandas as pd
import numpy as np
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_data(filepath: str) -> pd.DataFrame:
    """Loads the cleaned dataset."""
    return pd.read_csv(filepath)

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers new domain-specific agricultural features based on soil and climate conditions.
    """
    logging.info("Starting Feature Engineering...")
    df_engineered = df.copy()

    # 1. Nutrient Ratios & Balances
    # To avoid division by zero, we add a tiny constant (1e-5)
    epsilon = 1e-5
    df_engineered['Total_NPK'] = df_engineered['N'] + df_engineered['P'] + df_engineered['K']
    
    # Proportion of each nutrient relative to the total soil nutrient profile
    df_engineered['N_Ratio'] = df_engineered['N'] / (df_engineered['Total_NPK'] + epsilon)
    df_engineered['P_Ratio'] = df_engineered['P'] / (df_engineered['Total_NPK'] + epsilon)
    df_engineered['K_Ratio'] = df_engineered['K'] / (df_engineered['Total_NPK'] + epsilon)

    # 2. Soil Acidity/Alkalinity Categorization
    # Plants react differently to categorical soil states than to continuous pH values
    conditions = [
        (df_engineered['ph'] < 5.5),
        (df_engineered['ph'] >= 5.5) & (df_engineered['ph'] <= 7.5),
        (df_engineered['ph'] > 7.5)
    ]
    choices = ['Acidic', 'Neutral', 'Alkaline']
    # We use numerical encoding for tree-based models (0, 1, 2)
    df_engineered['pH_Category'] = np.select(conditions, [0, 1, 2], default=1)

    # 3. Moisture & Climate Indices
    # Interaction between rainfall and humidity heavily impacts crop viability (e.g., fungal growth risk)
    df_engineered['Moisture_Index'] = (df_engineered['humidity'] * df_engineered['rainfall']) / 100
    
    # Interaction between temperature and humidity (approximating a heat index)
    df_engineered['Heat_Index'] = (df_engineered['temperature'] * df_engineered['humidity']) / 100

    logging.info(f"Engineered {len(df_engineered.columns) - len(df.columns)} new features.")
    return df_engineered

def save_data(df: pd.DataFrame, output_path: str) -> None:
    """Saves the engineered dataset."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logging.info(f"Engineered dataset saved to {output_path}. Final shape: {df.shape}")

if __name__ == "__main__":
    INPUT_FILE = "../data/cleaned_crop_data.csv"
    OUTPUT_FILE = "../data/engineered_crop_data.csv"
    
    try:
        data = load_data(INPUT_FILE)
        engineered_data = engineer_features(data)
        save_data(engineered_data, OUTPUT_FILE)
    except Exception as e:
        logging.error(f"Feature engineering failed: {e}")
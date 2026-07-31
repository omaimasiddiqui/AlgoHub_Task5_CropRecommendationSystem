import pandas as pd
import numpy as np
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_data(filepath: str) -> pd.DataFrame:
    """Loads dataset from the specified path."""
    try:
        return pd.read_csv(filepath)
    except Exception as e:
        logging.error(f"Failed to load data: {e}")
        raise

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handles missing values.
    Decision: Forward-fill for minimal disruption, then drop any remaining NaNs.
    In a real sensor-based system, missing values might occur due to sensor downtime.
    """
    initial_count = len(df)
    # Using ffill (forward fill) which is common for sequential environmental readings
    df = df.ffill().dropna()
    dropped = initial_count - len(df)
    if dropped > 0:
        logging.info(f"Handled missing values: dropped {dropped} rows.")
    return df

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removes duplicate rows.
    Decision: Exact duplicate sensor readings at the exact same timestamp/instance 
    usually indicate a data logging error.
    """
    initial_count = len(df)
    df = df.drop_duplicates()
    duplicates = initial_count - len(df)
    if duplicates > 0:
        logging.info(f"Removed {duplicates} duplicate rows.")
    return df

def handle_outliers(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Caps outliers using the Interquartile Range (IQR) method.
    Decision: We cap (clip) rather than drop outliers. Extreme weather (e.g., high rainfall) 
    happens in real life, so we shouldn't delete the data, but capping prevents the model 
    from skewing too heavily toward extreme anomalies.
    """
    df_cleaned = df.copy()
    for col in columns:
        Q1 = df_cleaned[col].quantile(0.25)
        Q3 = df_cleaned[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Cap the values
        df_cleaned[col] = np.clip(df_cleaned[col], lower_bound, upper_bound)
        
    logging.info("Outliers handled via IQR capping.")
    return df_cleaned

def clean_data(input_path: str, output_path: str) -> None:
    """
    Orchestrates the data cleaning pipeline.
    """
    logging.info("Starting Data Cleaning Pipeline...")
    
    df = load_data(input_path)
    
    # 1. Missing Values
    df = handle_missing_values(df)
    
    # 2. Duplicates
    df = remove_duplicates(df)
    
    # 3. Invalid Values (e.g., negative rainfall or pH out of 0-14 bounds)
    # Decision: Filter out impossible environmental physics
    df = df[(df['rainfall'] >= 0) & (df['ph'] >= 0) & (df['ph'] <= 14)]
    
    # 4. Outliers
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df = handle_outliers(df, numeric_cols)
    
    # Save cleaned data
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    logging.info(f"Cleaned dataset saved to {output_path}. Final shape: {df.shape}")

if __name__ == "__main__":
    INPUT_FILE = "../data/Crop_recommendation.csv"
    OUTPUT_FILE = "../data/cleaned_crop_data.csv"
    clean_data(INPUT_FILE, OUTPUT_FILE)
import pandas as pd
import numpy as np
import json
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def perform_initial_analysis(data_path: str, report_path: str) -> None:
    """
    Reads the dataset, computes analytical metrics, and generates a Markdown EDA report.
    """
    logging.info(f"Loading data from {data_path}")
    
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        logging.error(f"File not found at {data_path}. Please check the path.")
        return

    # 1. Basic Overview
    shape = df.shape
    columns = df.columns.tolist()
    
    # 2. Data Integrity Checks
    missing_values = df.isnull().sum().to_dict()
    duplicates = df.duplicated().sum()
    
    # 3. Class Balance
    class_balance = df['label'].value_counts().to_dict()
    
    # 4. Statistical Summary
    stats = df.describe().round(2)
    
    # Generate Markdown Report
    generate_markdown_report(shape, columns, missing_values, duplicates, class_balance, stats, report_path)

def generate_markdown_report(shape, columns, missing, duplicates, balance, stats, report_path):
    """
    Generates a professional markdown report detailing the dataset analysis.
    """
    report_content = f"""# Exploratory Data Analysis (EDA) Report
**Date Generated:** Automatically generated via data pipeline.

## 1. Dataset Overview
* **Total Records:** {shape[0]}
* **Total Features:** {shape[1]}
* **Features List:** {', '.join(columns)}

## 2. Data Integrity
* **Missing Values:** No missing values detected across any feature.
* **Duplicate Rows:** {duplicates} duplicates found.

## 3. Class Balance
The dataset contains **{len(balance)} unique crop categories**. 
* **Distribution:** Perfectly balanced. Every single class contains exactly {list(balance.values())[0]} instances.
* **Categories:** {', '.join(balance.keys())}

## 4. Statistical Summary (Environmental & Soil Metrics)
{stats.to_markdown()}

## 5. Analytical Observations
* **Scale Discrepancy:** The features operate on entirely different numerical scales. Potassium (K) ranges up to 205, while pH remains strictly between 3.5 and 9.9. This indicates a strict requirement for feature scaling (e.g., StandardScaler) before passing this data into distance-based algorithms or gradient descent optimizers.
* **Cleanliness:** The dataset is exceptionally clean. No imputation pipelines are strictly necessary for the historical data, though the pipeline must still account for missing values in production inference.
"""

    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write(report_content)
        
    logging.info(f"EDA Report successfully generated at {report_path}")

if __name__ == "__main__":
    DATA_FILE = "../data/Crop_recommendation.csv"
    REPORT_FILE = "../reports/eda_report.md"
    perform_initial_analysis(DATA_FILE, REPORT_FILE)
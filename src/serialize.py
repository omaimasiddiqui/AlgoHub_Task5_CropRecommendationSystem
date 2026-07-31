import json
import logging
import os
import shutil
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def finalize_best_model() -> None:
    """Reads metrics, promotes the best model to production status, and cleans up."""
    logging.info("Starting Model Serialization and Cleanup Phase...")
    
    models_dir = Path("../models")
    metrics_path = models_dir / "metrics.json"
    
    if not metrics_path.exists():
        logging.error("metrics.json not found. Please run the evaluation phase first.")
        return

    # 1. Read the evaluation report
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
        
    best_model_name = metrics.get("best_model")
    
    # 2. Map the winning model to its file
    if best_model_name == "Random_Forest":
        src_file = models_dir / "rf_candidate.pkl"
    else:
        src_file = models_dir / "xgb_candidate.pkl"
        
    dest_file = models_dir / "best_model.pkl"
    
    # 3. Promote the best model
    try:
        shutil.copy(src_file, dest_file)
        logging.info(f"Successfully serialized {best_model_name.replace('_', ' ')} as best_model.pkl")
    except FileNotFoundError:
        logging.error(f"Could not find {src_file.name}. Ensure training completed successfully.")
        return
    
    # 4. Clean up temporary candidate files to reduce deployment size
    for candidate in ["rf_candidate.pkl", "xgb_candidate.pkl"]:
        cand_path = models_dir / candidate
        if cand_path.exists():
            os.remove(cand_path)
            logging.info(f"Cleaned up temporary artifact: {candidate}")
            
    logging.info("Serialization complete. The models directory is now production-ready.")

if __name__ == "__main__":
    finalize_best_model()
from fastapi import FastAPI, HTTPException
import json
import logging
from backend.schemas import CropPredictionRequest, CropPredictionResponse
from backend.predictor import CropPredictor
from backend.config import METRICS_PATH

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Crop Recommendation API",
    description="A production-ready REST API for agricultural AI recommendations.",
    version="1.0.0"
)

# Global predictor instance
predictor = None

@app.on_event("startup")
def load_model():
    """Loads the model into RAM once when the server starts."""
    global predictor
    predictor = CropPredictor()

@app.get("/", tags=["General"])
def read_root():
    """Root endpoint to verify the API is reachable."""
    return {"message": "Welcome to the Crop Recommendation API. Visit /docs for the Swagger UI."}

@app.get("/health", tags=["General"])
def health_check():
    """Checks if the API is healthy and the model is loaded."""
    return {"status": "healthy", "model_loaded": predictor is not None}

@app.post("/predict", response_model=CropPredictionResponse, tags=["Inference"])
def predict_crop(request: CropPredictionRequest):
    """Takes environmental data and returns the top recommended crops."""
    try:
        # Convert Pydantic model to dictionary and predict
        result = predictor.predict(request.model_dump())
        return result
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error during prediction.")

@app.get("/model-info", tags=["Metadata"])
def model_info():
    """Returns the algorithm currently active in production."""
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Metrics file not found.")
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)
    return {"production_model": metrics.get("best_model")}

@app.get("/metrics", tags=["Metadata"])
def get_metrics():
    """Returns the full evaluation report for the production model."""
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Metrics file not found.")
    with open(METRICS_PATH, "r") as f:
        return json.load(f)
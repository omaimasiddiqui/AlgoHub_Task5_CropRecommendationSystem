from pydantic import BaseModel, Field

class CropPredictionRequest(BaseModel):
    N: float = Field(..., ge=0, description="Nitrogen content in soil")
    P: float = Field(..., ge=0, description="Phosphorus content in soil")
    K: float = Field(..., ge=0, description="Potassium content in soil")
    temperature: float = Field(..., description="Temperature in Celsius")
    humidity: float = Field(..., ge=0, le=100, description="Relative humidity in %")
    ph: float = Field(..., ge=0, le=14, description="pH value of the soil (0-14)")
    rainfall: float = Field(..., ge=0, description="Rainfall in mm")

class AlternativeCrop(BaseModel):
    crop: str
    probability: float

class CropPredictionResponse(BaseModel):
    recommended_crop: str
    confidence: float
    alternative_crops: list[AlternativeCrop]
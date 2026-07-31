# 🌱 Crop Recommendation System

A portfolio-grade, full-stack **AgriTech** application that leverages Machine Learning to recommend the most suitable crop based on soil nutrients and environmental conditions.

Built using a **FastAPI** backend for prediction APIs and an interactive **Streamlit** frontend for a seamless user experience.

---

# 📖 Project Overview

Modern agriculture increasingly relies on precision farming to maximize productivity while minimizing resource wastage.

This project predicts the most suitable crop by analyzing:

- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature
- Humidity
- Soil pH
- Rainfall

A trained **Random Forest Classifier** processes these inputs and returns highly accurate crop recommendations through a REST API, while the Streamlit dashboard provides an intuitive and visually appealing interface.

---

# ✨ Features

- 🌱 Machine Learning-powered crop recommendation
- ⚡ FastAPI backend with RESTful API
- 🎨 Interactive Streamlit dashboard
- 📊 Plotly confidence visualizations
- 📈 Automated EDA report generation
- 🔍 Feature scaling and label encoding
- 🤖 Hyperparameter tuning and model comparison
- ✅ Automatic best-model selection based on F1-Score and Accuracy
- 📦 Modular project architecture

---

# 🛠 Technologies Used

## Machine Learning

- Python 3.12+
- Scikit-Learn
- XGBoost
- Pandas
- NumPy
- Joblib

## Backend

- FastAPI
- Uvicorn
- Pydantic

## Frontend

- Streamlit
- Plotly
- HTML/CSS

---

# 📊 Dataset Information

The model is trained on an agricultural dataset containing:

- **2,200 samples**
- **22 crop categories**
- **100 samples per crop (balanced dataset)**

### Input Features

| Feature | Description |
|----------|-------------|
| N | Nitrogen content |
| P | Phosphorus content |
| K | Potassium content |
| temperature | Temperature (°C) |
| humidity | Relative Humidity (%) |
| ph | Soil pH |
| rainfall | Rainfall (mm) |

---

# 📂 Project Structure

```text
AlgoHub_Task5_CropRecommendationSystem/
│
├── backend/
│   ├── api.py
│   ├── config.py
│   ├── predictor.py
│   └── schemas.py
│
├── data/
│   ├── Crop_recommendation.csv
│   ├── cleaned_crop_data.csv
│   └── engineered_crop_data.csv
│
├── frontend/
│   └── app.py
│
├── images/
│
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   └── metrics.json
│
├── reports/
│   └── eda_report.md
│
├── src/
│   ├── analyze_data.py
│   ├── eda_visualizations.py
│   ├── evaluate.py
│   ├── feature_engineering.py
│   ├── preprocess.py
│   ├── serialize.py
│   └── train.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 🚀 Installation

## 1. Clone the Repository

```bash
git clone https://github.com/omaimasiddiqui/AlgoHub_Task5_CropRecommendationSystem.git

cd AlgoHub_Task5_CropRecommendationSystem
```

---

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv .venv

.\.venv\Scripts\activate
```

### macOS/Linux

```bash
python3 -m venv .venv

source .venv/bin/activate
```

---

## 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

---

# 💻 Running the Application

The project consists of two independent services.

## Start the FastAPI Backend

```bash
uvicorn backend.api:app --reload --host 127.0.0.1 --port 8000
```

Backend URL

```
http://127.0.0.1:8000
```

---

## Start the Streamlit Frontend

```bash
streamlit run frontend/app.py
```

Frontend URL

```
http://localhost:8501
```

---

# 🌐 API Documentation

FastAPI automatically generates interactive API documentation.

### Swagger UI

```
http://127.0.0.1:8000/docs
```

### ReDoc

```
http://127.0.0.1:8000/redoc
```

---

# 📈 Model Performance

The training pipeline evaluates multiple machine learning algorithms and automatically selects the best-performing model.

| Metric | Value |
|---------|------:|
| Best Model | Random Forest Classifier |
| Accuracy | ~99% |
| Weighted F1-Score | ~0.99 |

Detailed evaluation metrics, classification reports, and confusion matrices are stored in:

```
models/metrics.json
```

---

# 📊 Project Workflow

```
Dataset
    │
    ▼
Preprocessing
    │
    ▼
Feature Engineering
    │
    ▼
Model Training
    │
    ▼
Model Evaluation
    │
    ▼
Model Serialization
    │
    ▼
FastAPI Backend
    │
    ▼
Streamlit Dashboard
```

---

# 🎯 Future Improvements

- Deep Learning models
- Weather API integration
- Fertilizer recommendation system
- Soil image analysis
- Cloud deployment (AWS/Azure)
- Docker support
- User authentication

---

# 👩‍💻 Author

**Omaima Siddiqui**

- GitHub: https://github.com/omaimasiddiqui
- LinkedIn: https://www.linkedin.com/in/omaima-s-7945a2293

---


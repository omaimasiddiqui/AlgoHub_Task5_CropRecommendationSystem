import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_data(filepath: str) -> pd.DataFrame:
    return pd.read_csv(filepath)

def save_plot(fig, filename: str, output_dir: str = "../images") -> None:
    """Saves a Plotly figure as an interactive HTML file."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = f"{output_dir}/{filename}.html"
    fig.write_html(out_path)
    logging.info(f"Saved visualization: {out_path}")

def generate_visualizations(df: pd.DataFrame) -> None:
    logging.info("Starting EDA Visualization generation...")

    # 1. Crop Distribution
    fig_dist = px.histogram(df, x='label', title="Crop Category Distribution", color='label')
    save_plot(fig_dist, "1_crop_distribution")

    # 2. Correlation Heatmap
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    corr_matrix = numeric_df.corr()
    fig_corr = px.imshow(corr_matrix, text_auto=".2f", aspect="auto", 
                         title="Feature Correlation Heatmap", color_continuous_scale="RdBu_r")
    save_plot(fig_corr, "2_correlation_heatmap")

    # 3. Temperature vs Crop
    fig_temp = px.box(df, x='label', y='temperature', color='label', 
                      title="Temperature Requirements by Crop")
    save_plot(fig_temp, "3_temperature_vs_crop")

    # 4. Rainfall vs Crop
    fig_rain = px.box(df, x='label', y='rainfall', color='label', 
                      title="Rainfall Requirements by Crop")
    save_plot(fig_rain, "4_rainfall_vs_crop")

    # 5. Soil Nutrient Analysis (NPK)
    fig_npk = px.scatter_3d(df, x='N', y='P', z='K', color='label', 
                            title="3D Scatter of NPK Nutrients by Crop", opacity=0.7)
    save_plot(fig_npk, "5_soil_nutrient_3d")

    # 6. Histograms (Distribution of key features)
    fig_hist = px.histogram(df, x='Moisture_Index', nbins=50, 
                            title="Distribution of Engineered Moisture Index")
    save_plot(fig_hist, "6_moisture_index_distribution")

    # 7. Quick Feature Importance (Using a baseline Random Forest)
    X = numeric_df
    y = df['label']
    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(X, y)
    
    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': rf.feature_importances_
    }).sort_values(by='Importance', ascending=True)

    fig_importance = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                            title="Baseline Feature Importance (Random Forest)", 
                            color='Importance', color_continuous_scale="Viridis")
    save_plot(fig_importance, "7_feature_importance")

    logging.info("All EDA visualizations successfully generated.")

if __name__ == "__main__":
    INPUT_FILE = "../data/engineered_crop_data.csv"
    try:
        data = load_data(INPUT_FILE)
        generate_visualizations(data)
    except Exception as e:
        logging.error(f"Visualization generation failed: {e}")
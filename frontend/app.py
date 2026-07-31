import streamlit as st
import requests
import plotly.graph_objects as go
import pandas as pd

# Application Configuration
API_URL = "http://127.0.0.1:8000/predict"

# Initialize page configuration with wide layout
st.set_page_config(
    page_title="AgriTech AI | Crop Recommender",
    layout="wide"
)

def inject_custom_css():
    """
    Injects custom CSS to override Streamlit's default styling.
    Applies the specific color palette: #e8f5e9, #a5d6a7, #66bb6a, #1b5e20
    """
    css = """
    <style>
        .block-container {
            max-width: 1100px !important;
            padding-top: 3rem;
        }

        /* Base Application Colors */
        .stApp {
            background-color: #e8f5e9;
            color: #1b5e20;
        }
        
        /* Typography Overrides */
        h1, h2, h3, h4, h5, h6, p, label, .stMarkdown {
            color: #1b5e20 !important;
        }

        /* Input Form Container Styling */
        div[data-testid="stForm"] {
            background-color: #ffffff;
            border: 1px solid #a5d6a7;
            border-radius: 12px;
            padding: 2rem 2.5rem;
            box-shadow: 0 4px 12px rgba(27, 94, 32, 0.08);
        }

        div[data-baseweb="input"] {
            background-color: #e8f5e9 !important;
            border: 1px solid #a5d6a7 !important;
            border-radius: 8px !important;
            overflow: hidden !important;
        }
        
        div[data-baseweb="input"]:focus-within {
            border-color: #66bb6a !important;
            box-shadow: 0 0 0 1px #66bb6a !important;
        }

        div[data-baseweb="base-input"],
        div[data-baseweb="base-input"] > div {
            background-color: #e8f5e9 !important;
            border: none !important;
        }

        div[data-baseweb="input"] input, 
        .stNumberInput input {
            background-color: #e8f5e9 !important;
            color: #1b5e20 !important;
            -webkit-text-fill-color: #1b5e20 !important;
            border: none !important;
            box-shadow: none !important;
        }

        .stNumberInput button,
        .stNumberInput button:hover,
        .stNumberInput button:active,
        .stNumberInput button:focus {
            background-color: #e8f5e9 !important;
            border: none !important;
            outline: none !important;
            box-shadow: none !important;
            color: #1b5e20 !important;
        }

        .stNumberInput button svg {
            fill: #1b5e20 !important;
        }
        /* ------------------------------------ */

        div[data-testid="stFormSubmitButton"] > button,
        div[data-testid="stFormSubmitButton"] > button:focus,
        div[data-testid="stFormSubmitButton"] > button:active {
            border: none !important;
            outline: none !important;
            box-shadow: none !important;
            border-color: transparent !important;
        }

        div[data-testid="stFormSubmitButton"] > button {
            position: relative;
            background-color: #1b5e20 !important;
            border-radius: 28px;
            padding: 0.75rem 2rem;
            overflow: visible;
            isolation: isolate;
            transition: transform 0.2s ease, background-color 0.2s ease;
            z-index: 1;
            margin-top: 1rem;
        }
        
        div[data-testid="stFormSubmitButton"] > button p {
            color: #ffffff !important;
            font-size: 1.15rem;
            font-weight: bold;
            margin: 0;
        }

        div[data-testid="stFormSubmitButton"] > button::before {
            content: "";
            position: absolute;
            inset: -4px;
            border-radius: 32px;
            background: linear-gradient(90deg, #a5d6a7, #66bb6a, #1b5e20, #66bb6a, #a5d6a7);
            background-size: 200% 200%;
            z-index: -1;
            filter: blur(12px);
            opacity: 0;
            transition: opacity 0.4s ease;
            animation: glowSweep 3s linear infinite;
        }

        div[data-testid="stFormSubmitButton"] > button:hover::before {
            opacity: 1;
        }

        div[data-testid="stFormSubmitButton"] > button:hover {
            transform: translateY(-2px);
            background-color: #124015 !important;
        }

        @keyframes glowSweep {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        /* ------------------------------------ */

        /* Status and Metric Box Adjustments */
        div[data-testid="metric-container"] {
            background-color: #e8f5e9;
            border: 1px solid #a5d6a7;
            border-radius: 8px;
            padding: 1rem;
            color: #1b5e20;
        }
        
        /* Custom Table Styling */
        .styled-table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
            background-color: #ffffff;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 4px rgba(27, 94, 32, 0.05);
        }
        .styled-table th, .styled-table td {
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid #a5d6a7;
        }
        .styled-table th {
            background-color: #e8f5e9;
            color: #1b5e20;
            font-weight: bold;
        }
        .styled-table td {
            color: #1b5e20;
        }
        .styled-table tr:last-of-type td {
            border-bottom: 2px solid #66bb6a;
        }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

def create_gauge_chart(confidence: float):
    """
    Creates a Plotly gauge chart for prediction confidence, 
    matching the application's green color palette.
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence * 100,
        title={'text': "Prediction Confidence (%)", 'font': {'color': '#1b5e20'}},
        gauge={
            'axis': {'range': [None, 100], 'tickcolor': '#1b5e20'},
            'bar': {'color': "#1b5e20"},
            'steps': [
                {'range': [0, 40], 'color': "#e8f5e9"},
                {'range': [40, 70], 'color': "#a5d6a7"},
                {'range': [70, 100], 'color': "#66bb6a"}
            ]
        }
    ))
    
    fig.update_layout(
        height=250, 
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        font={'color': '#1b5e20'}
    )
    
    return fig

def main():
    """
    Main execution function for the Streamlit application.
    """
    inject_custom_css()

    st.title("Crop Recommendation System")
    st.markdown("Enter the soil nutrient metrics and environmental conditions below to receive an AI-driven crop recommendation.")
    
    with st.form("prediction_form"):
        st.subheader("Environmental and Soil Inputs")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            n_val = st.number_input("Nitrogen (N)", min_value=0.0, max_value=200.0, value=90.0, step=1.0)
            temp = st.number_input("Temperature (Celsius)", min_value=-10.0, max_value=60.0, value=20.8, step=0.1)
        with col2:
            p_val = st.number_input("Phosphorus (P)", min_value=0.0, max_value=200.0, value=42.0, step=1.0)
            humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=82.0, step=0.1)
        with col3:
            k_val = st.number_input("Potassium (K)", min_value=0.0, max_value=200.0, value=43.0, step=1.0)
            ph_val = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1)
            
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=202.9, step=1.0)
        
        submit_button = st.form_submit_button(label="Analyze and Recommend Crop", use_container_width=True)

    if submit_button:
        payload = {
            "N": n_val,
            "P": p_val,
            "K": k_val,
            "temperature": temp,
            "humidity": humidity,
            "ph": ph_val,
            "rainfall": rainfall
        }
        
        with st.spinner("Analyzing agricultural data..."):
            try:
                response = requests.post(API_URL, json=payload)
                response.raise_for_status()
                data = response.json()
                
                st.markdown("---")
                st.header("Recommendation Results")
                
                res_col1, res_col2 = st.columns([1, 1])
                
                with res_col1:
                    primary_crop = data['recommended_crop'].capitalize()
                    st.success(f"Optimal Crop: {primary_crop}")
                    st.metric(label="Algorithm Confidence", value=f"{data['confidence'] * 100:.1f}%")
                    
                    st.subheader("Alternative Considerations")
                    
                    table_html = """
                    <table class="styled-table">
                        <thead>
                            <tr>
                                <th>Crop</th>
                                <th>Likelihood</th>
                            </tr>
                        </thead>
                        <tbody>
                    """
                    for alt in data['alternative_crops']:
                        crop_name = alt['crop'].capitalize()
                        probability = f"{alt['probability'] * 100:.1f}%"
                        table_html += f"<tr><td>{crop_name}</td><td>{probability}</td></tr>"
                    
                    table_html += "</tbody></table>"
                    st.markdown(table_html, unsafe_allow_html=True)
                    
                with res_col2:
                    st.plotly_chart(create_gauge_chart(data['confidence']), use_container_width=True)
                    
            except requests.exceptions.RequestException as e:
                st.error(f"Failed to connect to the prediction API. Ensure the FastAPI backend is running. Error: {e}")

if __name__ == "__main__":
    main()
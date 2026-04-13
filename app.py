import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import os

st.set_page_config(
    page_title="Student Intelligence Platform",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS matching the dark neon theme from screenshots
st.markdown("""
<style>
    /* Global Fonts */
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'JetBrains Mono', monospace;
    }
    
    /* Header styling */
    h1, h2, h3 {
        color: #E0E6ED;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }
    h1 {
        font-weight: 800;
        font-size: 2.5rem;
    }
    h1 span {
        color: #F9D423; /* Neon Yellow Highlight */
    }
    
    /* Cards */
    .metric-card {
        background-color: #1C1F26;
        border-radius: 8px;
        padding: 20px;
        margin: 10px 0px;
        border-bottom: 3px solid;
    }
    
    .metric-card.gbr { border-color: #F9D423; }
    .metric-card.rfc { border-color: #00F2FE; }
    .metric-card.cgpa { border-color: #4CD964; }
    .metric-card.r2 { border-color: #F093FB; }
    
    .metric-title {
        color: #8C92A6;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin-top: 5px;
        margin-bottom: 5px;
    }
    .metric-value.yellow { color: #F9D423; }
    .metric-value.cyan { color: #00F2FE; }
    .metric-value.green { color: #4CD964; }
    .metric-value.pink { color: #F093FB; }
    
    .metric-sub {
        font-size: 0.8rem;
        color: #5B627A;
    }
    
    /* Metric pill badges */
    .pill {
        display: inline-block;
        padding: 6px 12px;
        background-color: #1C1F26;
        border-radius: 12px;
        font-size: 0.75rem;
        margin-right: 15px;
        margin-bottom: 20px;
        color: #A0AABF;
        border: 1px solid #2D323E;
    }
    .pill.yellow span.dot { background-color: #F9D423; }
    .pill.cyan span.dot { background-color: #00F2FE; }
    .pill.green span.dot { background-color: #4CD964; }
    .pill.pink span.dot { background-color: #F093FB; }
    .pill span.dot {
        height: 8px; width: 8px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 8px;
    }
    
    hr {
        border-color: #2D323E;
    }
</style>
""", unsafe_allow_html=True)

dashboard = st.Page("pages/1_dashboard.py", title="Dashboard", icon="📊")

predict_student = st.Page("pages/2_predict.py", title="Predict Student", icon="🏠")
add_learn = st.Page("pages/3_learn.py", title="Add & Learn", icon="🤖")

performance = st.Page("pages/4_performance.py", title="Model Performance", icon="📈")

pg = st.navigation(
    {
        "Overview": [dashboard],
        "Prediction": [predict_student, add_learn],
        "Analytics": [performance]
    }
)
pg.run()
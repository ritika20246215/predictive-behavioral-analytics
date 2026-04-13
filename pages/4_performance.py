import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

st.markdown("<h2>Analytics & Insights</h2>", unsafe_allow_html=True)
st.markdown("<p style='color: #8C92A6; font-size: 0.9rem;'>Model performance visualizations and dataset features breakdown</p>", unsafe_allow_html=True)

def load_data():
    return pd.read_csv("student_data.csv")

def load_model():
    # Only load what we need safely
    try:
        return joblib.load("models/gbr_exam_model.pkl"), joblib.load("models/features_meta.pkl")
    except:
        return None, None

df = load_data()
gbr, meta = load_model()

col1, col2 = st.columns(2)

with col1:
    st.markdown("<div style='background-color: #12141A; padding: 15px; border-radius: 8px; border: 1px solid #2D323E;'>", unsafe_allow_html=True)
    st.markdown("<h3 style='font-size: 1.1rem; color: #E0E6ED;'>CGPA Progression by Profile <span class='pill green' style='float:right; margin:0; padding:2px 6px;'>TREND</span></h3>", unsafe_allow_html=True)
    st.markdown("<p style='color: #8C92A6; font-size: 0.8rem;'>semester-wise trajectories from actual data</p>", unsafe_allow_html=True)
    
    sems = ["Sem 1", "Sem 2", "Sem 3", "Sem 4", "Sem 5", "Sem 6", "Sem 7", "Sem 8"]
    
    fig_line = go.Figure()
    colors = ['#F9D423', '#00F2FE', '#4CD964', '#F093FB', '#FF4B4B', '#FF8C00']
    
    # Pick top 6 random students to construct profiles
    sample_students = df.sample(6, random_state=42)
    names = ['Student A (High Achiever)', 'Student B (Steady)', 'Student C (Late Bloomer)', 'Student D (Struggling)', 'Student E (Average)', 'Student F (Volatile)']
    
    for i, (_, row) in enumerate(sample_students.iterrows()):
        scores = [row['SGPA Sem 1'], row['SGPA Sem 2'], row['SGPA Sem 3'], row['SGPA Sem 4'],
                  row['SGPA Sem 5'], row['SGPA Sem 6'], row['SGPA Sem 7'], row['SGPA Sem 8']]
        fig_line.add_trace(go.Scatter(x=sems, y=scores, mode='lines+markers', name=names[i], line=dict(color=colors[i], width=2)))
        
    fig_line.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#8C92A6', family='JetBrains Mono', size=10),
        xaxis=dict(showgrid=True, gridcolor='#2D323E'),
        yaxis=dict(showgrid=True, gridcolor='#2D323E'),
        margin=dict(t=10, b=10, l=10, r=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_line, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    
with col2:
    st.markdown("<div style='background-color: #12141A; padding: 15px; border-radius: 8px; border: 1px solid #2D323E; height: 100%;'>", unsafe_allow_html=True)
    st.markdown("<h3 style='font-size: 1.1rem; color: #E0E6ED;'>Top Feature Importances <span class='pill pink' style='float:right; margin:0; padding:2px 6px;'>GBR</span></h3>", unsafe_allow_html=True)
    st.markdown("<p style='color: #8C92A6; font-size: 0.8rem;'>Gradient Boosting - exam score model</p>", unsafe_allow_html=True)
    
    if gbr and meta:
        # Importances
        all_features = meta['numeric_cols'] + meta['cat_cols']
        importances = gbr.feature_importances_
        df_imp = pd.DataFrame({'Feature': all_features, 'Importance': importances})
        df_imp = df_imp.sort_values(by='Importance', ascending=False).head(7)
        df_imp = df_imp.sort_values(by='Importance', ascending=True) # For Plotly barh
        
        fig_bar = px.bar(df_imp, x='Importance', y='Feature', orientation='h',
                         color='Feature', color_discrete_sequence=['#2D323E']*2 + ['#FF4B4B', '#FF8C00', '#F093FB', '#4CD964', '#00F2FE', '#F9D423'])
        fig_bar.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#8C92A6', family='JetBrains Mono'),
            showlegend=False,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False),
            margin=dict(t=10, b=10, l=10, r=10)
        )
        fig_bar.update_traces(marker_line_width=0)
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.warning("Model data missing.")
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

st.markdown("<div style='background-color: #12141A; padding: 20px; border-radius: 8px; border: 1px solid #2D323E;'>", unsafe_allow_html=True)
st.markdown("<h3 style='font-size: 1.1rem; color: #E0E6ED;'>Correlation Heatmap — Academic Factors vs Exam Score</h3>", unsafe_allow_html=True)

# Select realistic subset
cols_for_corr = ['Attendance %', 'Study Time (Hrs/Wk)', 'LMS Engagement Score', 'SGPA Sem 8', 'CGPA', 'Active Backlogs', 'Internships Completed', 'Exam Score']
corr_matrix = df[cols_for_corr].corr().round(2)

fig_heat = px.imshow(corr_matrix, text_auto=True, color_continuous_scale=['#1C1F26', '#314E36', '#4CD964'], aspect="auto")
fig_heat.update_layout(
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#8C92A6', family='JetBrains Mono'),
    margin=dict(t=10, b=10, l=10, r=10),
    coloraxis_showscale=False
)
st.plotly_chart(fig_heat, use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)

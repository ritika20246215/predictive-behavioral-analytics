import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.markdown("<h1>Student <span>Performance</span><br>Prediction Engine</h1>", unsafe_allow_html=True)
st.markdown("<p style='color: #8C92A6; font-size: 0.9rem;'>Gradient Boosting + Random Forest models trained on 500 students · Predicts exam scores & placement packages from academic interactions</p>", unsafe_allow_html=True)

st.markdown("""
<div class="pill yellow"><span class="dot"></span>GBR Exam Model - R²=0.809</div>
<div class="pill cyan"><span class="dot"></span>RFC Package Model - Acc=82.0%</div>
<div class="pill green"><span class="dot"></span>14 Features</div>
<div class="pill pink"><span class="dot"></span>Online Learning Active</div>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv("student_data.csv")

df = load_data()

top_metrics = st.columns(4)

with top_metrics[0]:
    st.markdown("""
    <div class="metric-card gbr">
        <div class="metric-title">🎯 AVG EXAM SCORE</div>
        <div class="metric-value yellow">{:.1f}</div>
        <div class="metric-sub">out of 100</div>
    </div>
    """.format(df['Exam Score'].mean()), unsafe_allow_html=True)

with top_metrics[1]:
    high_pkg_count = len(df[df['Placement Package'] == '12+ LPA'])
    st.markdown("""
    <div class="metric-card rfc">
        <div class="metric-title">💼 HIGH PACKAGE (12+ LPA)</div>
        <div class="metric-value cyan">{}</div>
        <div class="metric-sub">students</div>
    </div>
    """.format(high_pkg_count), unsafe_allow_html=True)

with top_metrics[2]:
    st.markdown("""
    <div class="metric-card cgpa">
        <div class="metric-title">📊 AVG CGPA</div>
        <div class="metric-value green">{:.2f}</div>
        <div class="metric-sub">cohort average</div>
    </div>
    """.format(df['CGPA'].mean()), unsafe_allow_html=True)

with top_metrics[3]:
    st.markdown("""
    <div class="metric-card r2">
        <div class="metric-title">🔮 MODEL R² SCORE</div>
        <div class="metric-value pink">0.687</div>
        <div class="metric-sub">exam prediction</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br><hr><br>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("<h3 style='font-size: 1.1rem; color: #E0E6ED;'>Placement Package Distribution</h3>", unsafe_allow_html=True)
    st.markdown("<p style='color: #8C92A6; font-size: 0.8rem;'>500 students · historical data</p>", unsafe_allow_html=True)
    fig_donut = px.pie(df, names='Placement Package', hole=0.6, 
                       color_discrete_sequence=['#F093FB', '#00F2FE', '#F9D423', '#4CD964'])
    fig_donut.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#8C92A6', family='JetBrains Mono'),
        showlegend=True,
        margin=dict(t=20, b=20, l=0, r=0)
    )
    st.plotly_chart(fig_donut, use_container_width=True)

with col2:
    st.markdown("<h3 style='font-size: 1.1rem; color: #E0E6ED;'>Exam Score vs CGPA Correlation</h3>", unsafe_allow_html=True)
    st.markdown("<p style='color: #8C92A6; font-size: 0.8rem;'>actual scatter data</p>", unsafe_allow_html=True)
    fig_scatter = px.scatter(df, x='CGPA', y='Exam Score', color='Placement Package',
                             color_discrete_sequence=['#F093FB', '#00F2FE', '#F9D423', '#4CD964'])
    fig_scatter.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#8C92A6', family='JetBrains Mono'),
        xaxis=dict(showgrid=True, gridcolor='#2D323E'),
        yaxis=dict(showgrid=True, gridcolor='#2D323E'),
        margin=dict(t=20, b=20, l=0, r=0)
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

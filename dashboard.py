import streamlit as st
import pandas as pd
import plotly.express as px

# Set page configuration
st.set_page_config(page_title="Taxi Tip Analysis Dashboard", layout="wide")

# --- DATA PREPARATION (Based on Notebook Results) ---
# Metrics derived from notebook cells - INCLUDING GridSearchCV results
metrics_data = {
    "Model": ["Random Forest", "XGBoost", "Tuned RF (GridSearchCV)"],
    "Accuracy": [0.7134076066077603, 0.7436690325790545, 0.7365146142849045],
    "F1 Score": [0.6920054707191383, 0.7325464864125941, 0.7225512663308105]
}
metrics_df = pd.DataFrame(metrics_data)

# Class Distribution derived from notebook cell [44]
distribution_data = {
    "label": ["0.0 (No Tip)", "1.0 (Low)", "2.0 (Medium)", "3.0 (High)", "4.0 (Very High)"],
    "count": [43100, 285945, 328631, 65212, 71966],
    "range": ["tip = 0", "0 < tip <= 3", "3 < tip <= 6", "6 < tip <= 10", "tip > 10"]
}
dist_df = pd.DataFrame(distribution_data)

# --- HEADER ---
st.title("🚖 Taxi Tip Model Performance & Visualization")
st.markdown("This dashboard presents the evaluation metrics and data distribution for the tip classification models developed in Spark.")

# --- SECTION 1: MODEL PERFORMANCE ---
st.header("📈 Model Performance Metrics")
st.markdown("Comparison of Accuracy and F1 Scores for the Random Forest, XGBoost, and GridSearchCV-tuned Random Forest classifiers.")

col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("Summary Table")
    st.table(metrics_df.style.format({"Accuracy": "{:.4f}", "F1 Score": "{:.4f}"}))

with col2:
    st.subheader("Visual Comparison")
    metrics_melted = metrics_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig_metrics = px.bar(
        metrics_melted, 
        x="Model", 
        y="Score", 
        color="Metric", 
        barmode="group",
        color_discrete_sequence=["#1f77b4", "#ff7f0e"]
    )
    st.plotly_chart(fig_metrics, use_container_width=True)

# --- SECTION 2: DATA VISUALIZATION ---
st.divider()
st.header("📊 Tip Class Distribution")
st.markdown("Frequency of tip ranges across the cleaned dataset (Total records: 797,904).")

fig_dist = px.bar(
    dist_df, 
    x="label", 
    y="count", 
    text="range", 
    color="label",
    labels={"label": "Tip Category (Bin)", "count": "Number of Records"},
    title="Distribution of Tip Amounts in Training Set"
)
st.plotly_chart(fig_dist, use_container_width=True)

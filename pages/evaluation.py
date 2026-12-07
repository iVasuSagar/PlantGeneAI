
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

# Main project directory
ROOT = Path(__file__).resolve().parents[1]

# Correct file paths
DATA_PATH = ROOT / "data" / "processed" / "plant_proteins_clean.csv"
CONFUSION_PATH = ROOT / "results" / "confusion_matrix.png"

st.set_page_config(
    page_title="PlantGeneAI | Model Evaluation",
    page_icon="📊",
    layout="wide"
)

# Header
st.title("📊 PlantGeneAI Model Evaluation")
st.caption("Performance analysis of the plant protein classification model")

st.divider()

# Overall model performance
st.subheader("Overall Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric("Cross-validation Accuracy", "98.33%")
c2.metric("Macro F1-score", "0.9764")
c3.metric("Weighted F1-score", "0.9832")

st.info(
    "Results from 5-fold stratified cross-validation "
    "on the current dataset of 180 protein sequences."
)

st.divider()

# Class-wise performance
st.subheader("Class-wise Performance")

metrics = pd.DataFrame({
    "Protein Family": ["HSP70", "NAC", "WRKY"],
    "Precision": [1.00, 0.99, 0.97],
    "Recall": [0.91, 0.99, 1.00],
    "F1-score": [0.95, 0.99, 0.99],
    "Support": [23, 85, 72]
})

st.dataframe(
    metrics,
    use_container_width=True,
    hide_index=True
)

# Performance comparison chart
chart_data = metrics.melt(
    id_vars="Protein Family",
    value_vars=["Precision", "Recall", "F1-score"],
    var_name="Metric",
    value_name="Score"
)

fig = px.bar(
    chart_data,
    x="Protein Family",
    y="Score",
    color="Metric",
    barmode="group",
    title="Performance Comparison by Protein Family",
    color_discrete_sequence=[
        "#198754",
        "#74c69d",
        "#b7e4c7"
    ]
)

fig.update_layout(
    yaxis_range=[0, 1.05],
    plot_bgcolor="white",
    paper_bgcolor="white"
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# Confusion matrix
st.subheader("Confusion Matrix")

if CONFUSION_PATH.exists():
    st.image(
        str(CONFUSION_PATH),
        caption="5-fold cross-validation confusion matrix",
        use_container_width=True
    )
else:
    st.warning(
        f"Confusion matrix not found at: {CONFUSION_PATH}"
    )

st.divider()

# Dataset distribution
st.subheader("Dataset Distribution")

if DATA_PATH.exists():

    data = pd.read_csv(DATA_PATH)

    if "source_family" in data.columns:

        distribution = (
            data["source_family"]
            .value_counts()
            .rename_axis("Protein Family")
            .reset_index(name="Number of Sequences")
        )

        fig2 = px.pie(
            distribution,
            names="Protein Family",
            values="Number of Sequences",
            hole=0.45,
            title="Protein Family Distribution",
            color_discrete_sequence=[
                "#198754",
                "#74c69d",
                "#b7e4c7"
            ]
        )

        st.plotly_chart(fig2, use_container_width=True)

        st.dataframe(
            distribution,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.error("source_family column not found in dataset.")

else:
    st.error(f"Dataset not found at: {DATA_PATH}")

st.divider()

# Footer
st.caption(
    "PlantGeneAI | Model Evaluation | Academic Research Prototype"
)

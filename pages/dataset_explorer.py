
import streamlit as st
import pandas as pd
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Dataset Explorer | PlantGeneAI",
    page_icon="🌿",
    layout="wide"
)

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "plant_proteins_clean.csv"

st.title("🌿 PlantGeneAI - Dataset Explorer")
st.write("Explore and analyze the plant protein classification dataset.")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

try:
    df = load_data()
except FileNotFoundError:
    st.error("Dataset file not found. Check the processed data folder.")
    st.stop()
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

# Calculate sequence length
df["sequence_length"] = df["sequence"].fillna("").astype(str).str.len()

# Dataset overview
st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Proteins", len(df))
col2.metric("Protein Families", df["identified_family"].nunique())
col3.metric("Average Sequence Length", f"{df['sequence_length'].mean():.0f} aa")

st.divider()

# Family distribution
st.subheader("Protein Family Distribution")

family_counts = df["identified_family"].value_counts()
st.bar_chart(family_counts)

st.divider()

# Filters
st.subheader("Search and Filter Proteins")

search = st.text_input(
    "Search by accession, protein name or organism"
)

families = ["All"] + sorted(
    df["identified_family"].dropna().astype(str).unique().tolist()
)

selected_family = st.selectbox(
    "Filter by protein family",
    families
)

filtered_df = df.copy()

if selected_family != "All":
    filtered_df = filtered_df[
        filtered_df["identified_family"].astype(str) == selected_family
    ]

if search:
    search_columns = ["accession", "protein_name", "organism"]

    mask = pd.Series(False, index=filtered_df.index)

    for column in search_columns:
        mask |= filtered_df[column].fillna("").astype(str).str.contains(
            search, case=False, regex=False
        )

    filtered_df = filtered_df[mask]

# Results
st.subheader("Protein Records")

st.write(f"Showing **{len(filtered_df)}** protein records.")

display_columns = [
    "accession",
    "protein_name",
    "organism",
    "identified_family",
    "sequence_length"
]

st.dataframe(
    filtered_df[display_columns],
    use_container_width=True,
    hide_index=True
)

# Individual protein details
st.divider()
st.subheader("View Protein Details")

if not filtered_df.empty:

    selected_accession = st.selectbox(
        "Select a protein accession",
        filtered_df["accession"].astype(str).tolist()
    )

    selected_protein = filtered_df[
        filtered_df["accession"].astype(str) == selected_accession
    ].iloc[0]

    st.write("**Protein Name:**", selected_protein["protein_name"])
    st.write("**Organism:**", selected_protein["organism"])
    st.write("**Family:**", selected_protein["identified_family"])
    st.write("**Sequence Length:**", selected_protein["sequence_length"], "amino acids")

    with st.expander("View Amino Acid Sequence"):
        st.code(str(selected_protein["sequence"]), language=None)

else:
    st.warning("No proteins match your search or filter.")

# Download filtered dataset
st.divider()
st.subheader("Export Dataset")

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download Filtered Dataset (CSV)",
    data=csv_data,
    file_name="plantgeneai_filtered_dataset.csv",
    mime="text/csv"
)

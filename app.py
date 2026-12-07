
from pathlib import Path
from collections import Counter
import io

import streamlit as st
import joblib
import pandas as pd
import plotly.express as px
from Bio import SeqIO


# --------------------------------------------------
# PROJECT PATHS AND MODEL
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "results" / "plant_gene_model.joblib"

VALID_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")

SUPPORTED_FAMILIES = ["WRKY", "NAC", "HSP70"]


st.set_page_config(
    page_title="PlantGeneAI | Protein Intelligence",
    page_icon="🌿",
    layout="wide"
)


@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


model = load_model()


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def clean_sequence(sequence):
    """Remove whitespace and convert sequence to uppercase."""
    return "".join(str(sequence).split()).upper()


def validate_sequence(sequence):
    """Check whether a sequence contains standard amino acids only."""

    if not sequence:
        return False, "Empty sequence."

    invalid = set(sequence) - VALID_AMINO_ACIDS

    if invalid:
        return False, f"Invalid amino-acid characters: {', '.join(sorted(invalid))}"

    return True, "Valid sequence."


def create_composition(sequence):
    """Generate amino-acid composition DataFrame."""

    counts = Counter(sequence)
    total = len(sequence)

    return pd.DataFrame([
        {
            "Amino Acid": amino_acid,
            "Count": count,
            "Percentage": round((count / total) * 100, 2)
        }
        for amino_acid, count in sorted(counts.items())
    ])


def create_composition_chart(composition):
    """Create amino-acid composition chart."""

    fig = px.bar(
        composition,
        x="Amino Acid",
        y="Percentage",
        color="Percentage",
        color_continuous_scale=["#b7e4c7", "#198754"],
        hover_data=["Count"],
        title="Amino Acid Distribution (%)"
    )

    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font_color="#183b2b",
        coloraxis_showscale=False,
        xaxis_title="Amino Acid",
        yaxis_title="Percentage (%)"
    )

    return fig


def parse_fasta(uploaded_file):
    """Read FASTA file and extract protein IDs and sequences."""

    file_bytes = uploaded_file.getvalue()

    if not file_bytes:
        raise ValueError("The uploaded FASTA file is empty.")

    try:
        fasta_text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("Could not read the file. Please upload a UTF-8 FASTA file.")

    if not fasta_text.strip():
        raise ValueError("The uploaded FASTA file is empty.")

    if not any(line.lstrip().startswith(">") for line in fasta_text.splitlines()):
        raise ValueError("Invalid FASTA format. Each sequence must start with a '>' header.")

    records = list(SeqIO.parse(io.StringIO(fasta_text), "fasta"))

    if not records:
        raise ValueError("No protein sequences were found in the FASTA file.")

    return records


def predict_fasta_records(records):
    """Predict all valid FASTA sequences."""

    results = []

    valid_sequences = []
    valid_indices = []

    for index, record in enumerate(records):

        protein_id = record.id
        protein_name = record.description
        sequence = clean_sequence(str(record.seq))

        is_valid, message = validate_sequence(sequence)

        if is_valid:
            valid_sequences.append(sequence)
            valid_indices.append(index)

            results.append({
                "Protein ID": protein_id,
                "Protein Description": protein_name,
                "Sequence Length": len(sequence),
                "Predicted Family": "",
                "Status": "Pending"
            })

        else:
            results.append({
                "Protein ID": protein_id,
                "Protein Description": protein_name,
                "Sequence Length": len(sequence),
                "Predicted Family": "Not predicted",
                "Status": message
            })

    # Predict valid sequences together
    if valid_sequences:

        predictions = model.predict(valid_sequences)

        for index, prediction in zip(valid_indices, predictions):
            results[index]["Predicted Family"] = prediction
            results[index]["Status"] = "Valid - Prediction generated"

    return pd.DataFrame(results)


# --------------------------------------------------
# CUSTOM THEME
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: #f7faf7;
    color: #183b2b;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}

.hero {
    background: linear-gradient(120deg, #e5f5e9, #ffffff);
    padding: 32px;
    border-radius: 18px;
    border: 1px solid #d5eadb;
    margin-bottom: 24px;
}

.hero h1 {
    color: #176b45;
    font-size: 42px;
}

.hero p {
    color: #557463;
    font-size: 17px;
}

.info-card {
    background: white;
    border: 1px solid #dcebe0;
    border-radius: 14px;
    padding: 20px;
    text-align: center;
}

.info-card h2 {
    color: #176b45;
}

.info-card p {
    color: #607568;
}

.result-card {
    background: #e5f5e9;
    border: 1px solid #b8dfc3;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
}

.result-card h1 {
    color: #176b45;
    font-size: 38px;
}

.stButton > button {
    background: #198754;
    color: white;
    border-radius: 9px;
    border: none;
    font-weight: 600;
}

.stButton > button:hover {
    background: #146c43;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🌿 PlantGeneAI")
    st.caption("Protein Intelligence Platform")

    st.divider()

    st.markdown("### Supported Families")

    st.write("🌱 WRKY")
    st.write("🍃 NAC")
    st.write("🔥 HSP70")

    st.divider()

    st.markdown("### About")

    st.write(
        "An academic machine-learning prototype "
        "for plant protein family classification."
    )

    st.caption("Version 1.2")


# --------------------------------------------------
# HEADER
# --------------------------------------------------

# Header
st.markdown(
    "<h1 style='color:#176b45; font-size:42px;'>🌿 PlantGeneAI</h1>",
    unsafe_allow_html=True
)


# --------------------------------------------------
# OVERVIEW CARDS
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h2>180</h2>
        <p>Protein Sequences</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h2>3</h2>
        <p>Protein Families</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h2>98.33%</h2>
        <p>Cross-validation Accuracy</p>
    </div>
    """, unsafe_allow_html=True)


st.divider()


# --------------------------------------------------
# RESEARCH CAUTION
# --------------------------------------------------

with st.expander("⚠️ Research Prototype Disclaimer", expanded=True):

    st.warning(
        """
        The prediction generated by PlantGeneAI is based on patterns
        learned from its current dataset, which contains WRKY, NAC
        and HSP70 protein sequences.

        Results are computational predictions and are not
        experimentally validated. Proteins belonging to other
        families may be incorrectly classified.

        Further dataset expansion, validation and model improvements
        are required. The dataset will be expanded in the near future
        to improve the model's coverage, reliability and
        classification performance.
        """
    )


# --------------------------------------------------
# CHECK MODEL
# --------------------------------------------------

if model is None:

    st.error(
        "Trained model not found. Please run "
        "python src/train_model.py first."
    )

else:

    # --------------------------------------------------
    # PREDICTION TABS
    # --------------------------------------------------

    st.header("🔬 Protein Sequence Analysis")

    single_tab, fasta_tab = st.tabs([
        "🧬 Single Sequence Prediction",
        "📁 FASTA File Upload"
    ])


    # ==================================================
    # TAB 1: SINGLE SEQUENCE PREDICTION
    # ==================================================

    with single_tab:

        st.write(
            "Paste a protein sequence to analyze its family "
            "and amino-acid composition."
        )

        sequence = st.text_area(
            "Protein Sequence",
            height=180,
            placeholder="Paste your amino-acid sequence here...",
            key="single_sequence"
        )

        if st.button(
            "🔬 Analyze Protein Sequence",
            type="primary",
            key="single_predict"
        ):

            cleaned_sequence = clean_sequence(sequence)

            is_valid, message = validate_sequence(cleaned_sequence)

            if not is_valid:

                st.error(message)

            else:

                prediction = model.predict([cleaned_sequence])[0]

                st.success("Analysis completed!")

                st.markdown(f"""
                <div class="result-card">

                    <p>Predicted Protein Family</p>

                    <h1>{prediction}</h1>

                    <p>PlantGeneAI classification result</p>

                </div>
                """, unsafe_allow_html=True)

                st.caption(
                    "This is a computational prediction, not an "
                    "experimentally confirmed protein identification."
                )

                st.write("")

                st.subheader("📊 Sequence Statistics")

                counts = Counter(cleaned_sequence)
                total = len(cleaned_sequence)

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Sequence Length", f"{total} aa")

                with col2:
                    st.metric("Unique Amino Acids", len(counts))

                with col3:
                    st.metric("Amino Acid Types", "20")

                st.subheader("Amino Acid Composition")

                composition = create_composition(cleaned_sequence)

                fig = create_composition_chart(composition)

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.subheader("Composition Details")

                st.dataframe(
                    composition,
                    use_container_width=True,
                    hide_index=True
                )


    # ==================================================
    # TAB 2: FASTA FILE UPLOAD
    # ==================================================

    with fasta_tab:

        st.write(
            "Upload a FASTA file containing one or multiple "
            "protein sequences for batch classification."
        )

        st.info(
            "Supported file formats: .fasta, .fa, .faa, .fas"
        )

        uploaded_file = st.file_uploader(
            "Choose a FASTA file",
            type=["fasta", "fa", "faa", "fas"],
            key="fasta_upload"
        )

        if uploaded_file is not None:

            st.success(f"File uploaded: {uploaded_file.name}")

            if st.button(
                "🔬 Analyze FASTA File",
                type="primary",
                key="fasta_predict"
            ):

                try:

                    records = parse_fasta(uploaded_file)

                    st.info(
                        f"Found {len(records)} protein sequence(s) "
                        "in the uploaded file."
                    )

                    results_df = predict_fasta_records(records)

                    st.session_state["fasta_results"] = results_df
                    st.session_state["fasta_filename"] = uploaded_file.name

                except ValueError as error:

                    st.error(str(error))

                except Exception as error:

                    st.error(
                        f"An unexpected error occurred: {error}"
                    )


        # Display batch results
        if "fasta_results" in st.session_state:

            results_df = st.session_state["fasta_results"]

            st.divider()

            st.subheader("📊 FASTA Prediction Results")

            total_sequences = len(results_df)

            successful = (
                results_df["Predicted Family"].isin(SUPPORTED_FAMILIES)
            ).sum()

            invalid = total_sequences - successful

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Total Sequences", total_sequences)

            with col2:
                st.metric("Predicted", int(successful))

            with col3:
                st.metric("Invalid", int(invalid))

            with col4:
                st.metric(
                    "Unique Families Predicted",
                    results_df[
                        results_df["Predicted Family"].isin(SUPPORTED_FAMILIES)
                    ]["Predicted Family"].nunique()
                )

            st.subheader("Family Distribution")

            family_counts = (
                results_df[
                    results_df["Predicted Family"].isin(SUPPORTED_FAMILIES)
                ]["Predicted Family"]
                .value_counts()
                .reindex(SUPPORTED_FAMILIES, fill_value=0)
                .reset_index()
            )

            family_counts.columns = ["Protein Family", "Count"]

            if successful > 0:

                fig = px.bar(
                    family_counts,
                    x="Protein Family",
                    y="Count",
                    color="Protein Family",
                    color_discrete_map={
                        "WRKY": "#198754",
                        "NAC": "#52b788",
                        "HSP70": "#95d5b2"
                    },
                    title="Predicted Protein Family Distribution"
                )

                fig.update_layout(
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    font_color="#183b2b",
                    showlegend=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.subheader("Complete Prediction Report")

            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

            # CSV download
            csv_data = results_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="⬇️ Download Prediction Report (CSV)",
                data=csv_data,
                file_name="PlantGeneAI_FASTA_Predictions.csv",
                mime="text/csv",
                key="download_fasta_report"
            )

            st.caption(
                "Only valid sequences receive model predictions. "
                "Invalid sequences are included in the report "
                "with their validation status."
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    "<center style='color:#718578;'>"
    "PlantGeneAI | Academic Research Prototype<br>"
    "WRKY • NAC • HSP70"
    "</center>",
    unsafe_allow_html=True
)

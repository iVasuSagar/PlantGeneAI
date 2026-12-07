
import streamlit as st
import pandas as pd
from pathlib import Path
from Bio.Align import PairwiseAligner, substitution_matrices

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Similarity Analysis | PlantGeneAI",
    page_icon="🧬",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "plant_proteins_clean.csv"

st.title("🧬 Protein Sequence Similarity Analysis")

st.write(
    "Compare plant protein sequences using pairwise alignment "
    "and the BLOSUM62 substitution matrix."
)

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


try:
    df = load_data()

except Exception as e:
    st.error(f"Could not load dataset: {e}")
    st.stop()


# --------------------------------------------------
# SEQUENCE VALIDATION
# --------------------------------------------------

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def validate_sequence(sequence):

    sequence = str(sequence).upper()
    sequence = "".join(sequence.split())

    invalid = set(sequence) - VALID_AA

    if not sequence:
        return None, "Sequence is empty."

    if invalid:
        return None, (
            f"Invalid amino acids found: "
            f"{', '.join(sorted(invalid))}"
        )

    return sequence, None


# --------------------------------------------------
# CREATE ALIGNER
# --------------------------------------------------

def create_aligner():

    aligner = PairwiseAligner()

    aligner.mode = "local"

    aligner.substitution_matrix = (
        substitution_matrices.load("BLOSUM62")
    )

    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5

    return aligner


# --------------------------------------------------
# CALCULATE ALIGNMENT METRICS
# --------------------------------------------------

def calculate_metrics(alignment, seq1, seq2):

    coordinates = alignment.coordinates

    matrix = substitution_matrices.load("BLOSUM62")

    matches = 0
    positive_scores = 0
    alignment_length = 0

    aligned_residues1 = 0
    aligned_residues2 = 0
    gap_positions = 0

    for i in range(len(coordinates[0]) - 1):

        start1 = coordinates[0][i]
        end1 = coordinates[0][i + 1]

        start2 = coordinates[1][i]
        end2 = coordinates[1][i + 1]

        length1 = abs(end1 - start1)
        length2 = abs(end2 - start2)

        # Both sequences contain aligned residues
        if length1 > 0 and length2 > 0:

            if length1 != length2:
                raise ValueError(
                    "Unexpected unequal alignment segment lengths."
                )

            for j in range(length1):

                aa1 = seq1[start1 + j]
                aa2 = seq2[start2 + j]

                if aa1 == aa2:
                    matches += 1

                if matrix[aa1, aa2] > 0:
                    positive_scores += 1

            alignment_length += length1

            aligned_residues1 += length1
            aligned_residues2 += length2

        # Gap in one sequence
        else:

            gap_length = max(length1, length2)

            alignment_length += gap_length
            gap_positions += gap_length

            aligned_residues1 += length1
            aligned_residues2 += length2

    if alignment_length == 0:
        return None

    # Identity and similarity include gap columns
    identity = (
        matches / alignment_length
    ) * 100

    similarity = (
        positive_scores / alignment_length
    ) * 100

    # Coverage relative to complete protein sequences
    coverage1 = (
        aligned_residues1 / len(seq1)
    ) * 100

    coverage2 = (
        aligned_residues2 / len(seq2)
    ) * 100

    return {
        "identity": identity,
        "similarity": similarity,
        "alignment_length": alignment_length,
        "coverage1": coverage1,
        "coverage2": coverage2,
        "gap_positions": gap_positions
    }


# --------------------------------------------------
# PROTEIN SELECTION
# --------------------------------------------------

st.divider()

st.subheader("Select Protein Sequences")

if len(df) < 2:

    st.error("At least two protein sequences are required.")
    st.stop()


protein_options = df["accession"].astype(str).tolist()

col1, col2 = st.columns(2)

with col1:

    protein1_id = st.selectbox(
        "Select First Protein",
        protein_options,
        key="protein1"
    )

with col2:

    protein2_id = st.selectbox(
        "Select Second Protein",
        protein_options,
        index=1,
        key="protein2"
    )


protein1 = df[
    df["accession"].astype(str) == protein1_id
].iloc[0]

protein2 = df[
    df["accession"].astype(str) == protein2_id
].iloc[0]


# --------------------------------------------------
# DISPLAY PROTEIN INFORMATION
# --------------------------------------------------

st.divider()

st.subheader("Selected Protein Information")

col1, col2 = st.columns(2)

with col1:

    st.markdown("### Protein 1")

    st.write("**Accession:**", protein1["accession"])
    st.write("**Name:**", protein1["protein_name"])
    st.write("**Organism:**", protein1["organism"])
    st.write("**Family:**", protein1["identified_family"])

with col2:

    st.markdown("### Protein 2")

    st.write("**Accession:**", protein2["accession"])
    st.write("**Name:**", protein2["protein_name"])
    st.write("**Organism:**", protein2["organism"])
    st.write("**Family:**", protein2["identified_family"])


# --------------------------------------------------
# RUN SEQUENCE ALIGNMENT
# --------------------------------------------------

st.divider()

if st.button(
    "🔬 Analyze Sequence Similarity",
    type="primary"
):

    if protein1_id == protein2_id:

        st.warning("Please select two different proteins.")
        st.stop()

    seq1, error1 = validate_sequence(
        protein1["sequence"]
    )

    seq2, error2 = validate_sequence(
        protein2["sequence"]
    )

    if error1 or error2:

        st.error(error1 or error2)
        st.stop()

    try:

        with st.spinner(
            "Performing protein sequence alignment..."
        ):

            aligner = create_aligner()

            alignments = aligner.align(seq1, seq2)

            if len(alignments) == 0:

                st.error("No alignment could be generated.")
                st.stop()

            best_alignment = alignments[0]

            metrics = calculate_metrics(
                best_alignment,
                seq1,
                seq2
            )

            if metrics is None:

                st.error("Unable to calculate alignment metrics.")
                st.stop()

            identity = metrics["identity"]
            similarity = metrics["similarity"]
            alignment_length = metrics["alignment_length"]

        # --------------------------------------------------
        # DISPLAY RESULTS
        # --------------------------------------------------

        st.success(
            "Sequence alignment completed successfully!"
        )

        st.subheader("Similarity Results")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Sequence Identity",
            f"{identity:.2f}%"
        )

        c2.metric(
            "Sequence Similarity",
            f"{similarity:.2f}%"
        )

        c3.metric(
            "Alignment Length",
            f"{alignment_length} aa"
        )

        c4, c5, c6 = st.columns(3)

        c4.metric(
            "Protein 1 Coverage",
            f"{metrics['coverage1']:.2f}%"
        )

        c5.metric(
            "Protein 2 Coverage",
            f"{metrics['coverage2']:.2f}%"
        )

        c6.metric(
            "Gap Positions",
            metrics["gap_positions"]
        )

        st.metric(
            "Alignment Score",
            f"{best_alignment.score:.2f}"
        )

        # --------------------------------------------------
        # EXPORT SIMILARITY REPORT
        # --------------------------------------------------

        st.divider()

        st.subheader("📥 Export Similarity Report")

        report_data = {
            "Protein 1 Accession": protein1["accession"],
            "Protein 1 Name": protein1["protein_name"],
            "Protein 1 Organism": protein1["organism"],
            "Protein 1 Family": protein1["identified_family"],

            "Protein 2 Accession": protein2["accession"],
            "Protein 2 Name": protein2["protein_name"],
            "Protein 2 Organism": protein2["organism"],
            "Protein 2 Family": protein2["identified_family"],

            "Sequence Identity (%)": identity,
            "Sequence Similarity (%)": similarity,
            "Alignment Length (aa)": alignment_length,

            "Protein 1 Coverage (%)": metrics["coverage1"],
            "Protein 2 Coverage (%)": metrics["coverage2"],

            "Gap Positions": metrics["gap_positions"],
            "Alignment Score": best_alignment.score,

            "Aligned Sequences": str(best_alignment)
        }

        report_df = pd.DataFrame([report_data])

        csv_report = report_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="📥 Download Alignment Report (CSV)",
            data=csv_report,
            file_name="PlantGeneAI_Similarity_Report.csv",
            mime="text/csv"
        )

        st.success(
            "Your similarity report is ready to download."
        )

        # --------------------------------------------------
        # EXPLANATION
        # --------------------------------------------------

        st.info(
            "Sequence identity measures exact amino-acid matches. "
            "Sequence similarity measures aligned positions with "
            "positive BLOSUM62 substitution scores. "
            "Coverage measures the proportion of each complete "
            "protein included in the alignment."
        )

        # --------------------------------------------------
        # PAIRWISE ALIGNMENT
        # --------------------------------------------------

        st.subheader("Pairwise Alignment")

        with st.expander(
            "View Aligned Protein Sequences",
            expanded=True
        ):

            st.code(
                str(best_alignment),
                language=None
            )

        # --------------------------------------------------
        # INTERPRETATION
        # --------------------------------------------------

        st.subheader("Interpretation")

        if identity >= 80:

            st.write(
                "The aligned region has high sequence identity."
            )

        elif identity >= 50:

            st.write(
                "The aligned region has moderate sequence identity."
            )

        elif identity >= 30:

            st.write(
                "The aligned region has low-to-moderate sequence identity."
            )

        else:

            st.write(
                "The aligned region has low sequence identity."
            )

        st.caption(
            "Scientific note: This analysis uses local alignment "
            "with BLOSUM62. Identity and similarity are calculated "
            "over alignment columns, including gaps. Coverage is "
            "calculated against each complete protein sequence. "
            "Sequence similarity alone does not establish "
            "functional equivalence or protein-family membership."
        )

    except Exception as e:

        st.error(
            f"An error occurred during sequence alignment: {e}"
        )

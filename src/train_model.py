
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "plant_proteins_clean.csv"
OUTPUT_DIR = ROOT / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["HSP70", "NAC", "WRKY"]


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

def load_dataset():

    print("Loading PlantGeneAI dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Run: python src/prepare_dataset.py"
        )

    data = pd.read_csv(DATA_PATH)

    required = {"sequence", "source_family"}

    if not required.issubset(data.columns):
        raise ValueError(
            f"Dataset must contain columns: {required}"
        )

    data = data.dropna(
        subset=["sequence", "source_family"]
    ).copy()

    data["sequence"] = (
        data["sequence"].astype(str).str.upper().str.strip()
    )

    data["source_family"] = (
        data["source_family"].astype(str).str.strip()
    )

    data = data[data["sequence"].str.len() > 0].copy()

    # Remove exact duplicate sequences
    data = data.drop_duplicates(subset="sequence").copy()

    unexpected = set(data["source_family"]) - set(LABELS)

    if unexpected:
        raise ValueError(f"Unexpected labels found: {unexpected}")

    counts = data["source_family"].value_counts()

    print("\nClass distribution:")
    print(counts.reindex(LABELS, fill_value=0))

    if any(counts.get(label, 0) < 5 for label in LABELS):
        raise ValueError(
            "Each class needs at least 5 sequences "
            "for 5-fold cross-validation."
        )

    return data


# --------------------------------------------------
# BUILD MODEL
# --------------------------------------------------

def build_model():

    return Pipeline([
        (
            "features",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 4),
                lowercase=False,
                sublinear_tf=True,
                min_df=1,
            ),
        ),
        (
            "classifier",
            LinearSVC(
                class_weight="balanced",
                random_state=42,
                max_iter=20000,
            ),
        ),
    ])


# --------------------------------------------------
# DECISION SCORE ANALYSIS
# --------------------------------------------------

def analyse_decision_scores(data, scores):

    # LinearSVC uses alphabetical class order:
    # HSP70, NAC, WRKY
    class_order = LABELS

    if scores.ndim != 2 or scores.shape[1] != len(class_order):
        raise ValueError(
            f"Unexpected decision score shape: {scores.shape}"
        )

    # Highest decision score is the predicted class
    top_indices = np.argmax(scores, axis=1)

    predictions = np.array(class_order)[top_indices]

    # Find the highest and second-highest scores
    sorted_scores = np.sort(scores, axis=1)

    highest_score = sorted_scores[:, -1]
    second_highest_score = sorted_scores[:, -2]

    # Difference between the two highest scores
    # This is a margin, NOT a probability.
    score_margin = highest_score - second_highest_score

    correct = predictions == data["source_family"].to_numpy()

    report = pd.DataFrame({
        "actual_family": data["source_family"].to_numpy(),
        "predicted_family": predictions,
        "correct_prediction": correct,
        "highest_decision_score": highest_score,
        "second_highest_decision_score": second_highest_score,
        "decision_score_margin": score_margin,
    })

    # Add original identifiers when available
    for column in ["accession", "protein_name", "organism"]:
        if column in data.columns:
            report.insert(
                0,
                column,
                data[column].fillna("").astype(str).to_numpy()
            )

    # Add individual class decision scores
    for index, label in enumerate(class_order):
        report[f"decision_score_{label}"] = scores[:, index]

    scores_path = OUTPUT_DIR / "oof_scores.csv"
    report.to_csv(scores_path, index=False)

    print(f"\nOut-of-fold decision scores saved: {scores_path}")

    # Compare margins for correct and incorrect predictions
    print("\n========== DECISION SCORE ANALYSIS ==========")

    for status, subset in [
        ("Correct predictions", report[report["correct_prediction"]]),
        ("Incorrect predictions", report[~report["correct_prediction"]]),
    ]:

        print(f"\n{status}: {len(subset)} sequences")

        if subset.empty:
            print("No sequences in this group.")
            continue

        print(
            subset["decision_score_margin"].describe(
                percentiles=[0.25, 0.50, 0.75]
            ).round(4)
        )

    print(
        "\nNote: Decision scores and margins are not probabilities. "
        "They do not directly tell us whether a sequence belongs "
        "to a protein family outside the three supported classes."
    )

    return predictions


# --------------------------------------------------
# MAIN TRAINING FUNCTION
# --------------------------------------------------

def main():

    data = load_dataset()

    X = data["sequence"]
    y = data["source_family"]

    print(f"\nTotal unique sequences: {len(data)}")

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    model = build_model()

    print("\nRunning 5-fold cross-validation...")
    print("Collecting out-of-fold decision scores...")

    # Every sequence receives a score from a model
    # that did not train on that sequence.
    decision_scores = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
        method="decision_function",
        n_jobs=-1,
    )

    predictions = analyse_decision_scores(
        data,
        decision_scores,
    )

    # Evaluation metrics
    accuracy = accuracy_score(y, predictions)

    macro_f1 = f1_score(
        y,
        predictions,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y,
        predictions,
        labels=LABELS,
        average="weighted",
        zero_division=0,
    )

    print("\n========== MODEL EVALUATION ==========")

    print(f"Cross-validation accuracy: {accuracy:.4f}")
    print(f"Macro F1-score:             {macro_f1:.4f}")
    print(f"Weighted F1-score:          {weighted_f1:.4f}")

    print("\nClassification report:")

    print(
        classification_report(
            y,
            predictions,
            labels=LABELS,
            zero_division=0,
        )
    )

    # Save confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        y,
        predictions,
        labels=LABELS,
        display_labels=LABELS,
        xticks_rotation=30,
        values_format="d",
    )

    plt.title("PlantGeneAI - 5-Fold Cross-Validation")
    plt.tight_layout()

    matrix_path = OUTPUT_DIR / "confusion_matrix.png"
    plt.savefig(matrix_path, dpi=150)
    plt.close()

    print(f"\nConfusion matrix saved: {matrix_path}")

    # Train final model on all available sequences
    print("\nTraining final model on all sequences...")

    final_model = build_model()
    final_model.fit(X, y)

    model_path = OUTPUT_DIR / "plant_gene_model.joblib"
    joblib.dump(final_model, model_path)

    print(f"Final model saved: {model_path}")

    print("\nPlantGeneAI model training complete!")


if __name__ == "__main__":
    main()

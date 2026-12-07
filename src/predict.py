
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "results" / "plant_gene_model.joblib"

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def main():
    if not MODEL_PATH.exists():
        print("Model not found. Run python src/train_model.py first.")
        return

    model = joblib.load(MODEL_PATH)

    print("\n=== PlantGeneAI Protein Family Predictor ===")
    print("Supported families: WRKY, NAC, HSP70")
    print("Enter a protein sequence using amino-acid letters.")
    print("Type 'exit' to quit.\n")

    while True:
        sequence = input("Enter protein sequence: ").strip().upper()

        if sequence.lower() == "exit":
            print("Goodbye!")
            break

        sequence = "".join(sequence.split())

        if not sequence:
            print("Please enter a sequence.")
            continue

        if not set(sequence).issubset(VALID_AA):
            print("Invalid sequence: use standard amino-acid letters only.")
            continue

        prediction = model.predict([sequence])[0]

        print(f"Predicted family: {prediction}\n")


if __name__ == "__main__":
    main()


from pathlib import Path
from datetime import datetime
import shutil
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OLD_DIR = RAW_DIR / "old"
OUT_DIR = ROOT / "data" / "processed"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# Use the newly reviewed HSP70 candidates.
FILES = {
    "WRKY": RAW_DIR / "WRKY.tsv",
    "NAC": RAW_DIR / "NAC.tsv",
    "HSP70": OLD_DIR / "HSP70_candidates_review.tsv",
}

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def find_column(df, candidates):
    columns = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in columns:
            return columns[candidate.lower()]

    raise ValueError(
        f"Could not find {candidates}. Available: {list(df.columns)}"
    )


def identify_family(name, annotation):
    """Identify a family only when the name or annotation supports it."""

    name = str(name).lower()
    annotation = str(annotation).lower()

    # WRKY identification
    wrky = (
        "wrky transcription factor" in name
        or "wrky dna-binding protein" in name
        or "wrky group" in annotation
    )

    # NAC identification
    nac = (
        "nac domain-containing protein" in name
        or "no apical meristem" in name
        or "nac domain-containing protein family" in annotation
        or "plant vascular related nac-domain protein family" in annotation
    )

    # Exclude HSP110/SSE, even if the protein name contains HSP70.
    is_hsp110 = (
        "hsp110" in annotation
        or "sse subfamily" in annotation
    )

    hsp70 = False

    if not is_hsp110:
        hsp70 = (
            "hsp70" in name
            or "heat shock protein 70" in name
            or "heat shock 70" in name
            or "heat shock cognate 70" in name
            or "heat shock cognate 71" in name
            or "heat shock protein 70 family" in annotation
            or "dnak subfamily" in annotation
        )

    matches = [
        family
        for family, matched in [
            ("WRKY", wrky),
            ("NAC", nac),
            ("HSP70", hsp70),
        ]
        if matched
    ]

    # Reject ambiguous or unrecognized records.
    if len(matches) == 1:
        return matches[0]

    return None


def load_file(filepath):
    if not filepath.exists():
        raise FileNotFoundError(f"Missing file: {filepath}")

    df = pd.read_csv(
        filepath,
        sep="\t",
        dtype=str,
        keep_default_na=False
    )

    df.columns = [str(c).strip() for c in df.columns]

    accession_col = find_column(df, ["Entry", "Accession"])
    name_col = find_column(df, ["Protein names", "Protein name"])
    sequence_col = find_column(df, ["Sequence", "Sequence (AA)"])

    organism_col = next(
        (c for c in df.columns if c.lower() == "organism"),
        None
    )

    families_col = next(
        (c for c in df.columns if c.lower() == "protein families"),
        None
    )

    data = pd.DataFrame({
        "accession": df[accession_col].str.strip(),
        "protein_name": df[name_col].str.strip(),
        "organism": (
            df[organism_col].str.strip()
            if organism_col else "Unknown"
        ),
        "sequence": (
            df[sequence_col].str.upper().str.strip()
        ),
        "protein_families": (
            df[families_col].str.strip()
            if families_col else ""
        ),
    })

    # Remove empty or invalid protein sequences.
    data = data[
        data["sequence"].apply(
            lambda s: bool(s) and set(s) <= VALID_AA
        )
    ].copy()

    return data


def backup_existing_outputs():
    """Back up existing processed files before replacing them."""

    output_files = [
        OUT_DIR / "plant_proteins_clean.csv",
        OUT_DIR / "plant_proteins_clean.fasta",
    ]

    existing_files = [p for p in output_files if p.exists()]

    if not existing_files:
        print("No previous processed files found. Backup not required.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = OUT_DIR / f"backup_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    for file_path in existing_files:
        shutil.copy2(
            file_path,
            backup_dir / file_path.name
        )

    print(f"Previous processed files backed up to: {backup_dir}")


def main():
    frames = []

    print("Starting PlantGeneAI dataset preparation...\n")

    for requested_family, filepath in FILES.items():

        print(f"Reading {requested_family}: {filepath.name}")

        data = load_file(filepath)

        data["source_file_family"] = requested_family

        data["identified_family"] = data.apply(
            lambda row: identify_family(
                row["protein_name"],
                row["protein_families"]
            ),
            axis=1
        )

        accepted = data[
            data["identified_family"] == requested_family
        ].copy()

        rejected = len(data) - len(accepted)

        print(
            f"{requested_family}: "
            f"{len(accepted)} accepted, "
            f"{rejected} rejected/ambiguous"
        )

        frames.append(accepted)

    if not frames or sum(len(frame) for frame in frames) == 0:
        raise ValueError("No valid protein records were accepted.")

    data = pd.concat(frames, ignore_index=True)

    # Final label comes from name/annotation validation.
    data["source_family"] = data["identified_family"]

    # Remove sequences that have conflicting family labels.
    label_counts = (
        data.groupby("sequence")["source_family"].nunique()
    )

    conflicts = label_counts[label_counts > 1].index

    print(f"\nConflicting sequence labels: {len(conflicts)}")

    data = data[
        ~data["sequence"].isin(conflicts)
    ].copy()

    # Remove exact duplicate sequences.
    before = len(data)

    data = data.drop_duplicates(
        subset="sequence"
    ).copy()

    print(
        f"Exact duplicate sequences removed: "
        f"{before - len(data)}"
    )

    # Final class counts.
    counts = (
        data["source_family"]
        .value_counts()
        .reindex(["HSP70", "NAC", "WRKY"], fill_value=0)
    )

    print("\nFinal class counts:")
    print(counts.to_string())

    print("\nClass percentages:")
    print(
        (counts / counts.sum() * 100)
        .round(1)
        .astype(str)
        .add("%")
        .to_string()
    )

    # Back up old outputs before writing new ones.
    backup_existing_outputs()

    csv_path = OUT_DIR / "plant_proteins_clean.csv"
    fasta_path = OUT_DIR / "plant_proteins_clean.fasta"

    data.to_csv(csv_path, index=False)

    with fasta_path.open("w", encoding="utf-8") as f:
        for row in data.itertuples(index=False):
            f.write(
                f">{row.accession}|{row.source_family}\n"
            )

            for i in range(0, len(row.sequence), 60):
                f.write(row.sequence[i:i + 60] + "\n")

    print(f"\nCSV saved: {csv_path}")
    print(f"FASTA saved: {fasta_path}")
    print("\nDataset preparation complete!")


if __name__ == "__main__":
    main()

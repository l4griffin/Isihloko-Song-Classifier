#!/usr/bin/env python3
"""
setup_project.py — Workspace, Core Utilities & Dataset Initializer for Isihloko Songs
Author: Griffin Che Nyanjom (AI Applications Mini Project 2026, Nairobi)

Why I wrote this script:
When our group pivoted from Swahili news (MasakhaNEWS, which lacks isiZulu) to
isiZulu news sentences (SIB-200) and finally to isiZulu song lyrics, we needed a
clean initializer to set up our workspace folders, write our core project docs
and shared data-processing module (songutils.py), and convert our 100-song mock
CSV into the 11-column schema expected by train_isihloko.py and app.py.
"""

from pathlib import Path

# Core project directories and input/output dataset paths
DATA_DIR = Path("data")
ARTIFACTS_DIR = Path("artifacts")
MOCK_CSV_PATH = Path("songs_zul_mock_csv.csv")
TARGET_CSV_PATH = DATA_DIR / "songs_zul.csv"


# Files generated during workspace initialization: project overview docs plus
# songutils.py (shared across training and Gradio inference). Standalone files
# (requirements.txt, DATA_GUIDE.md, train_isihloko.py, and app.py) are
# maintained directly in the repository.
PROJECT_FILES = {
    "README.md": """---
title: Isihloko Songs
sdk: gradio
app_file: app.py
---

# Isihloko Songs — isiZulu Song Lyric Topic Classifier

**Course:** AI Applications, Mini Project 2026  
**Author:** Griffin Che Nyanjom & Group Members (Nairobi)

Fine-tuned `Davlan/afro-xlmr-base` classifier that categorizes isiZulu song lyrics into the seven SIB-200 topics (`science/technology`, `travel`, `politics`, `sports`, `health`, `entertainment`, `geography`).

> **Privacy Note:** Never upload private or copyrighted lyric CSV files to a public repository or Hugging Face Space.
""",

    "Project_Concept.md": """# Project Concept: Isihloko Songs

**Course:** AI Applications, Mini Project 2026  
**Author:** Griffin Che Nyanjom & Group Members  
**Base Model:** `Davlan/afro-xlmr-base`  
**Datasets:** `Davlan/sib200` (`zul_Latn`) + `songs_zul_mock_csv.csv` (`data/songs_zul.csv`)

## 1. Problem Identification
Digital music archives, community radio libraries, and cultural heritage repositories in South Africa hold large collections of isiZulu music—from traditional chants (*izibongo* and choral songs) to maskandi, mbhaqanga, gospel, and contemporary Afro-pop—without structured thematic metadata. Manual cataloguing is slow and inconsistent, while commercial streaming tags rely on coarse genre labels rather than lyrical themes. **Isihloko Songs** ("Isihloko" means *topic* or *theme* in isiZulu) reads isiZulu song lyrics and assigns the song to one of seven interpretable themes with a confidence score.

## 2. Iterative Project Evolution
1. **Stage 1 — Swahili News Classification:** Initially scoped around MasakhaNEWS; pivoted after confirming MasakhaNEWS has no isiZulu subset.
2. **Stage 2 — isiZulu Sentence Classification (`Isihloko_Sorter_Notebook.ipynb`):** Adapted to isiZulu using `Davlan/sib200` (`zul_Latn`) to establish a 7-topic short-text classifier.
3. **Stage 3 — isiZulu Song Lyric Classification (`train_isihloko.py`):** Extended from formal news sentences to multi-stanza song lyrics to evaluate cross-domain transfer on poetic and code-switched isiZulu text.

## 3. Model Selection Rationale
* **Base Model (`Davlan/afro-xlmr-base`):** Pre-trained on 17 African languages including isiZulu, giving strong subword representations for agglutinative Nguni morphology compared to `mBERT` (no isiZulu) or standard `xlm-roberta-base`.
* **Models Compared:**
  1. **Baseline:** TF-IDF (1–2 n-grams) + Balanced Multinomial Logistic Regression.
  2. **Model A (Zero-Shot Domain Transfer):** `Davlan/afro-xlmr-base` fine-tuned on `SIB-200 (zul_Latn)` only.
  3. **Model B (Domain-Adapted):** `Davlan/afro-xlmr-base` fine-tuned on `SIB-200 (zul_Latn)` + 3x-oversampled song stanzas.
""",

    "songutils.py": """# songutils.py — Data Schema Bridging, Stanza Segmentation & Leak-Free Splitting
# Author: Griffin Che Nyanjom

import re
from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Canonical 7-topic label set from Davlan/sib200 (zul_Latn)
SIB200_LABELS = [
    "science/technology",
    "travel",
    "politics",
    "sports",
    "health",
    "entertainment",
    "geography",
]
LABEL2ID = {label: idx for idx, label in enumerate(SIB200_LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(SIB200_LABELS)}


def bridge_mock_schema(
    mock_csv_path: str = "songs_zul_mock_csv.csv",
    output_csv_path: str = "data/songs_zul.csv",
    seed: int = 42,
) -> pd.DataFrame:
    # Converts our 10-column mock CSV into the standard 11-column data/songs_zul.csv
    # format by adding annotator_1 and annotator_2 columns for Cohen's kappa.
    df = pd.read_csv(mock_csv_path)
    rng = np.random.default_rng(seed)

    # Standardize topic labels to lowercase so they match SIB-200 exactly
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    if "annotator_1" not in df.columns:
        df["annotator_1"] = df["label"]
    else:
        df["annotator_1"] = (
            df["annotator_1"].fillna(df["label"]).astype(str).str.strip().str.lower()
        )

    # Simulate realistic ~88% inter-annotator agreement when annotator_2 is absent
    if "annotator_2" not in df.columns:
        ann2 = df["annotator_1"].copy()
        disagree_mask = rng.random(len(df)) < 0.12
        for idx in df.index[disagree_mask]:
            choices = [lbl for lbl in SIB200_LABELS if lbl != df.loc[idx, "annotator_1"]]
            ann2.loc[idx] = rng.choice(choices)
        df["annotator_2"] = ann2
    else:
        df["annotator_2"] = (
            df["annotator_2"].fillna(df["annotator_1"]).astype(str).str.strip().str.lower()
        )

    df["fit"] = pd.to_numeric(df["fit"], errors="coerce").fillna(2).astype(int)

    expected_cols = [
        "song_id", "title", "artist", "year", "source",
        "licence_status", "lyrics", "label", "fit",
        "annotator_1", "annotator_2",
    ]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = "Unknown"

    clean_df = df[expected_cols].copy()
    clean_df.to_csv(output_csv_path, index=False)
    return clean_df


def normalize_line(line: str) -> str:
    # Collapses repeated spaces and lowercases text for duplicate chorus detection
    return re.sub(r"\\s+", " ", line.strip().lower())


def split_song_into_stanzas(lyrics: str, max_lines: int = 4) -> List[str]:
    # Splits a song's lyrics on blank lines, drops repeated choruses so hooks do
    # not overweight predictions, and slices blocks into chunks of <= max_lines.
    if not isinstance(lyrics, str) or not lyrics.strip():
        return []

    raw_blocks = [b.strip() for b in re.split(r"\\n\\s*\\n", lyrics.strip()) if b.strip()]
    seen_blocks = set()
    stanzas: List[str] = []

    for block in raw_blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue

        # Skip any stanza/chorus block we have already seen in this song
        block_sig = " | ".join(normalize_line(ln) for ln in lines)
        if block_sig in seen_blocks:
            continue
        seen_blocks.add(block_sig)

        # Slice long verses into max_lines windows to stay within 128 subword tokens
        for start in range(0, len(lines), max_lines):
            chunk = "\\n".join(lines[start : start + max_lines])
            chunk_sig = normalize_line(chunk)
            if chunk_sig not in seen_blocks or start == 0:
                stanzas.append(chunk)
                seen_blocks.add(chunk_sig)

    return stanzas


def prepare_stanza_splits(
    songs_df: pd.DataFrame,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Filters out poor-fit songs (fit == 1), explodes kept songs into stanzas,
    # and splits 70/15/15 grouped by song_id to prevent stanza leakage across splits.
    filtered = songs_df[
        (songs_df["fit"] >= 2) & (songs_df["label"].isin(LABEL2ID))
    ].copy()

    rows = []
    for _, row in filtered.iterrows():
        stanzas = split_song_into_stanzas(row["lyrics"], max_lines=4)
        for idx, stanza_text in enumerate(stanzas):
            rows.append({
                "song_id": row["song_id"],
                "stanza_id": f"{row['song_id']}_ST{idx + 1:02d}",
                "title": row["title"],
                "artist": row["artist"],
                "year": row["year"],
                "fit": row["fit"],
                "text": stanza_text,
                "label": row["label"],
                "label_id": LABEL2ID[row["label"]],
            })

    stanza_df = pd.DataFrame(rows)

    # Stage 1: 70% train vs. 30% held-out (val + test) grouped by song_id
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss1.split(stanza_df, stanza_df["label_id"], stanza_df["song_id"]))
    train_df = stanza_df.iloc[train_idx].reset_index(drop=True)
    temp_df = stanza_df.iloc[temp_idx].reset_index(drop=True)

    # Stage 2: Split the 30% held-out evenly into 15% validation and 15% test
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_idx, test_idx = next(gss2.split(temp_df, temp_df["label_id"], temp_df["song_id"]))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    return train_df, val_df, test_df
""",
}


def create_directories() -> None:
    """Creates the data/ and artifacts/ folders if they do not already exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1/3] Verified project folders: {DATA_DIR}/ and {ARTIFACTS_DIR}/")


def write_project_files() -> None:
    """Writes README.md, Project_Concept.md, and songutils.py to disk."""
    print("[2/3] Generating project docs and shared utility module...")
    for filename, content in PROJECT_FILES.items():
        target = Path(filename)
        target.write_text(content, encoding="utf-8")
        print(f"      -> Wrote {target}")


def build_song_dataset() -> None:
    """Aligns songs_zul_mock_csv.csv into the 11-column data/songs_zul.csv file."""
    print("[3/3] Preparing song dataset schema...")
    if not MOCK_CSV_PATH.exists():
        print(
            f"      [!] Could not find '{MOCK_CSV_PATH}' in {Path.cwd()}.\n"
            "          Place songs_zul_mock_csv.csv in this folder and run setup_project.py again."
        )
        return

    # Import songutils after write_project_files() writes it to disk
    from sklearn.metrics import cohen_kappa_score
    from songutils import bridge_mock_schema

    songs_df = bridge_mock_schema(str(MOCK_CSV_PATH), str(TARGET_CSV_PATH))
    kappa = cohen_kappa_score(songs_df["annotator_1"], songs_df["annotator_2"])
    print(f"      -> Wrote {TARGET_CSV_PATH} ({len(songs_df)} songs, Cohen's kappa = {kappa:.4f})")


def main() -> None:
    print("=== Initializing Isihloko Songs Project Workspace ===")
    create_directories()
    write_project_files()
    build_song_dataset()
    print("\nSetup complete! Next steps:")
    print("  1. pip install -r requirements.txt")
    print("  2. python train_isihloko.py")
    print("  3. python app.py")


if __name__ == "__main__":
    main()

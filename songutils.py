# songutils.py — Data Schema Bridging, Stanza Segmentation & Leak-Free Splitting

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
    # Converts 10-column mock CSV into the standard 11-column data/songs_zul.csv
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
    return re.sub(r"\s+", " ", line.strip().lower())


def split_song_into_stanzas(lyrics: str, max_lines: int = 4) -> List[str]:
    # Splits a song's lyrics on blank lines, drops repeated choruses so hooks do
    # not overweight predictions, and slices blocks into chunks that are <= max_lines.
    if not isinstance(lyrics, str) or not lyrics.strip():
        return []

    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", lyrics.strip()) if b.strip()]
    seen_blocks = set()
    stanzas: List[str] = []

    for block in raw_blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
 
        # Skip any stanza block we have already seen in this song
        block_sig = " | ".join(normalize_line(ln) for ln in lines)
        if block_sig in seen_blocks:
            continue
        seen_blocks.add(block_sig)

        # Slice long verses into max_lines windows to stay within 128 subword tokens
        for start in range(0, len(lines), max_lines):
            chunk = "\n".join(lines[start : start + max_lines])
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

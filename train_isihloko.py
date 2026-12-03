#!/usr/bin/env python3
"""
train_isihloko.py — Baseline & AfroXLMR Fine-Tuning Pipeline for Isihloko Songs
Author: Griffin Che Nyanjom (AI Applications Mini Project 2026, Nairobi)
"""

import json
import os
import numpy as np
import pandas as pd
import torch
from datasets import Dataset, concatenate_datasets, load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)
from songutils import ID2LABEL, LABEL2ID, SIB200_LABELS, bridge_mock_schema, prepare_stanza_splits

HAS_CUDA = torch.cuda.is_available()
MODEL_NAME = "Davlan/afro-xlmr-base"
MAX_LENGTH = 128 if HAS_CUDA else 96
BATCH_SIZE = 16
EPOCHS = 10 if HAS_CUDA else 4
LR = 2e-5
SEEDS = [42, 43, 44] if HAS_CUDA else [42]


def load_verified_sib200():
    """Loads Davlan/sib200 (zul_Latn) and dynamically verifies split/column names."""
    ds = load_dataset("Davlan/sib200", "zul_Latn")
    print("Verified SIB-200 zul_Latn splits:", {k: len(v) for k, v in ds.items()})
    sample_cols = ds["train"].column_names
    print("Verified SIB-200 columns:", sample_cols)

    text_col = (
        "text"
        if "text" in sample_cols
        else [c for c in sample_cols if c not in ("index_id", "category", "label")][0]
    )
    cat_col = "category" if "category" in sample_cols else "label"

    def map_labels(batch):
        return {
            "text": batch[text_col],
            "label_id": [LABEL2ID[c.strip().lower()] for c in batch[cat_col]],
        }

    return ds.map(map_labels, batched=True)


def aggregate_song_predictions(df: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    """Computes song-level topic probabilities by averaging stanza-level probabilities."""
    prob_cols = [f"prob_{i}" for i in range(len(SIB200_LABELS))]
    stanza_probs = pd.DataFrame(probs, columns=prob_cols)
    merged = pd.concat(
        [df[["song_id", "title", "label_id"]].reset_index(drop=True), stanza_probs],
        axis=1,
    )

    song_agg = merged.groupby(["song_id", "title", "label_id"], as_index=False)[prob_cols].mean()
    song_agg["pred_id"] = song_agg[prob_cols].values.argmax(axis=1)
    return song_agg


def run_tfidf_baseline(sib_train_df: pd.DataFrame, song_train_df: pd.DataFrame, song_test_df: pd.DataFrame) -> dict:
    """Trains a TF-IDF (1,2-gram) + balanced Logistic Regression baseline."""
    combined_train = pd.concat(
        [
            sib_train_df[["text", "label_id"]],
            song_train_df[["text", "label_id"]],
            song_train_df[["text", "label_id"]],
            song_train_df[["text", "label_id"]],
        ],
        ignore_index=True,
    )

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)
    X_train = vec.fit_transform(combined_train["text"])
    X_test = vec.transform(song_test_df["text"])

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(X_train, combined_train["label_id"])

    stanza_preds = clf.predict(X_test)
    stanza_probs = clf.predict_proba(X_test)
    song_eval = aggregate_song_predictions(song_test_df, stanza_probs)

    return {
        "stanza_acc": float(accuracy_score(song_test_df["label_id"], stanza_preds)),
        "stanza_macro_f1": float(f1_score(song_test_df["label_id"], stanza_preds, average="macro", zero_division=0)),
        "song_acc": float(accuracy_score(song_eval["label_id"], song_eval["pred_id"])),
        "song_macro_f1": float(f1_score(song_eval["label_id"], song_eval["pred_id"], average="macro", zero_division=0)),
    }


def train_and_eval_transformer(train_hf, val_hf, test_df, tokenizer, seed: int, output_dir: str):
    """Fine-tunes Davlan/afro-xlmr-base and evaluates on held-out song stanzas and songs."""
    set_seed(seed)

    def tokenize_fn(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    tok_train = train_hf.map(tokenize_fn, batched=True).rename_column("label_id", "labels")
    tok_val = val_hf.map(tokenize_fn, batched=True).rename_column("label_id", "labels")
    tok_test = (
        Dataset.from_pandas(test_df[["text", "label_id"]])
        .map(tokenize_fn, batched=True)
        .rename_column("label_id", "labels")
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(SIB200_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        }

    args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        save_total_limit=1,
        seed=seed,
        fp16=HAS_CUDA,
        dataloader_pin_memory=HAS_CUDA,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tok_train,
        eval_dataset=tok_val,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()

    pred_out = trainer.predict(tok_test)
    probs = torch.softmax(torch.tensor(pred_out.predictions), dim=-1).numpy()
    stanza_preds = probs.argmax(axis=1)
    song_eval = aggregate_song_predictions(test_df, probs)

    return trainer, {
        "stanza_acc": float(accuracy_score(test_df["label_id"], stanza_preds)),
        "stanza_macro_f1": float(f1_score(test_df["label_id"], stanza_preds, average="macro", zero_division=0)),
        "song_acc": float(accuracy_score(song_eval["label_id"], song_eval["pred_id"])),
        "song_macro_f1": float(f1_score(song_eval["label_id"], song_eval["pred_id"], average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(
            song_eval["label_id"], song_eval["pred_id"], labels=list(range(len(SIB200_LABELS)))
        ).tolist(),
        "song_eval_df": song_eval,
    }


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    os.makedirs("artifacts/best_isihloko_songs_model", exist_ok=True)

    songs_df = bridge_mock_schema("songs_zul_mock_csv.csv", "data/songs_zul.csv")
    kappa = cohen_kappa_score(songs_df["annotator_1"], songs_df["annotator_2"])
    print(f"Inter-annotator Cohen's kappa (N={len(songs_df)}): {kappa:.4f}")

    song_train_df, song_val_df, song_test_df = prepare_stanza_splits(songs_df, seed=42)
    sib_ds = load_verified_sib200()

    # Baseline: TF-IDF + Logistic Regression
    tfidf_res = run_tfidf_baseline(sib_ds["train"].to_pandas(), song_train_df, song_test_df)
    print("TF-IDF Baseline:", json.dumps(tfidf_res, indent=2))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    sib_train_hf = sib_ds["train"].select_columns(["text", "label_id"])
    sib_val_hf = sib_ds["validation"].select_columns(["text", "label_id"])

    song_train_hf = Dataset.from_pandas(song_train_df[["text", "label_id"]])
    song_val_hf = Dataset.from_pandas(song_val_df[["text", "label_id"]])

    # Model A: SIB-200 Only vs. Model B: SIB-200 + 3x Song Stanzas
    combined_train_hf = concatenate_datasets([sib_train_hf, song_train_hf, song_train_hf, song_train_hf])
    combined_val_hf = concatenate_datasets([sib_val_hf, song_val_hf])

    best_f1 = -1.0
    summary = {"cohen_kappa": float(kappa), "tfidf": tfidf_res, "model_a": [], "model_b": []}

    for seed in SEEDS:
        print(f"\n--- Training Model A (SIB-200 only) | seed={seed} ---")
        _, res_a = train_and_eval_transformer(
            sib_train_hf, sib_val_hf, song_test_df, tokenizer, seed, f"artifacts/model_a_seed_{seed}"
        )
        print(f"--- Training Model B (SIB-200 + 3x songs) | seed={seed} ---")
        trainer_b, res_b = train_and_eval_transformer(
            combined_train_hf, combined_val_hf, song_test_df, tokenizer, seed, f"artifacts/model_b_seed_{seed}"
        )
        summary["model_a"].append({k: v for k, v in res_a.items() if k != "song_eval_df"})
        summary["model_b"].append({k: v for k, v in res_b.items() if k != "song_eval_df"})

        if res_b["song_macro_f1"] > best_f1:
            best_f1 = res_b["song_macro_f1"]
            trainer_b.save_model("artifacts/best_isihloko_songs_model")
            tokenizer.save_pretrained("artifacts/best_isihloko_songs_model")
            res_b["song_eval_df"].to_csv("artifacts/song_level_test_predictions.csv", index=False)

    with open("artifacts/evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved evaluation summary to artifacts/evaluation_summary.json")

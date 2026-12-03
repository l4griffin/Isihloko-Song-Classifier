
"""
app.py — Gradio Web Demo for Isihloko Songs Classifer (isiZulu Song Lyric Topic Classification)
"""

import os
import gradio as gr
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from songutils import ID2LABEL, LABEL2ID, SIB200_LABELS, split_song_into_stanzas

MODEL_DIR = "artifacts/best_isihloko_songs_model"
FALLBACK_MODEL = "Davlan/afro-xlmr-base"
LOAD_PATH = MODEL_DIR if os.path.exists(os.path.join(MODEL_DIR, "config.json")) else FALLBACK_MODEL

tokenizer = AutoTokenizer.from_pretrained(LOAD_PATH)
model = AutoModelForSequenceClassification.from_pretrained(
    LOAD_PATH,
    num_labels=len(SIB200_LABELS),
    id2label=ID2LABEL,
    label2id=LABEL2ID,
)
model.eval()


def classify_song_lyrics(lyrics_text: str):
    """Deduplicates choruses, scores each stanza, and averages probabilities across the song."""
    stanzas = split_song_into_stanzas(lyrics_text, max_lines=4)
    if not stanzas:
        return {}, pd.DataFrame(columns=["Stanza #", "Isihloko (Topic)", "Confidence", "Excerpt"])

    inputs = tokenizer(stanzas, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).numpy()

    song_probs = probs.mean(axis=0)
    topic_scores = {SIB200_LABELS[i]: float(song_probs[i]) for i in range(len(SIB200_LABELS))}

    breakdown_rows = []
    for idx, (stanza, p_vec) in enumerate(zip(stanzas, probs), start=1):
        best_idx = int(np.argmax(p_vec))
        breakdown_rows.append({
            "Stanza #": idx,
            "Isihloko (Topic)": SIB200_LABELS[best_idx],
            "Confidence": f"{p_vec[best_idx]:.1%}",
            "Excerpt": stanza.replace("\n", " / "),
        })

    return topic_scores, pd.DataFrame(breakdown_rows)


demo = gr.Interface(
    fn=classify_song_lyrics,
    inputs=gr.Textbox(
        lines=10,
        label="Amagama Engoma (Paste isiZulu Song Lyrics)",
        placeholder="Faka amagama engoma yesiZulu lapha (sehlukanisa izitanza ngomugqa ongenalutho)...",
    ),
    outputs=[
        gr.Label(num_top_classes=3, label="Isihloko Esikhulu Sengoma (Predicted Song Topic)"),
        gr.Dataframe(label="Ukuhlaziywa Kwezitanza (Stanza-by-Stanza Breakdown)"),
    ],
    title="Isihloko Songs — isiZulu Song Lyric Topic Classifier",
    description=(
        "Classifies isiZulu song lyrics into 7 SIB-200 themes by deduplicating choruses "
        "and pooling stanza-level predictions from fine-tuned Davlan/afro-xlmr-base."
    ),
)

if __name__ == "__main__":
    demo.launch()

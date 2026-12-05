#  Isihloko Song Classifier

**Authors:** Griffin Che Nyanjom , Justin Gitari Irungu & Victoria Mutheu Mumo  
**Base Model:** [`Davlan/afro-xlmr-base`](https://huggingface.co/Davlan/afro-xlmr-base)  
**Training Corpus:** [`Davlan/sib200`](https://huggingface.co/datasets/Davlan/sib200) (`zul_Latn`) + Synthetic isiZulu Song Stanzas  

**Isihloko Song Classifier** (*Isihloko* means **topic** or **theme** in isiZulu) analyzes isiZulu song lyrics—spanning traditional chants (*izibongo* and choral music), maskandi, mbhaqanga, gospel, and contemporary Afro-pop—and classifies them into seven interpretable thematic categories:

`science/technology` · `travel` · `politics` · `sports` · `health` · `entertainment` · `geography`

---

## Local Setup & Installation

### 1. Prerequisites
* **Python 3.10+** installed locally (ensure Python is added to your system `PATH`).
* Optional: A CUDA-compatible GPU for faster transformer fine-tuning (CPU execution is supported automatically).

### 2. Clone or Extract the Repository
```bash
git clone https://github.com/l4griffin/Isihloko-Song-Classifier.git
cd Isihloko-Song-Classifier
```

### 3. Install Dependencies
You can install the required packages directly into your user Python environment (no virtual environment required) or inside a `.venv`:

```bash
# Option A: Direct user-level installation (no venv script needed)
python -m pip install --upgrade pip
python -m pip install --user -r requirements.txt

# Option B: Isolated virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

---

## Running the Project Locally

### Step 1: Initialize Workspace & Dataset
Create the `data/` and `artifacts/` directories, generate `songutils.py`, and format the 100-song dataset (`data/songs_zul.csv`):
```bash
python setup_project.py
```

### Step 2: Train & Evaluate the Models
Train the TF-IDF baseline and fine-tune `Davlan/afro-xlmr-base` (saving the best checkpoint to `artifacts/best_isihloko_songs_model/`):
```bash
python train_isihloko.py
```
*(Alternatively, open `Isihloko_Songs_Notebook_Simplified.ipynb` in Jupyter or VS Code and run all cells.)*

### Step 3: Launch the Local Web Interface
Start the local Gradio server:
```bash
python app.py
```
Once running, open your browser and navigate to **`http://127.0.0.1:7860`**.

---

## How to Use the Local App

1. **Enter isiZulu Song Lyrics:** Paste or type isiZulu song lyrics into the **Amagama Engoma** input box on the left.
2. **Separate Stanzas with Blank Lines:** Leave an empty line between verses or choruses (`\n\n`). The app automatically deduplicates repeated choruses so hooks do not bias the overall song score, and slices verses into $\le 4$-line windows.
3. **Submit & View Predictions:**
   * **Top-3 Song Topics (`Isihloko Esikhulu Sengoma`):** Displays the highest-probability themes pooled across all unique stanzas in the song.
   * **Stanza-by-Stanza Breakdown (`Ukuhlaziywa Kwezitanza`):** Shows each unique stanza's predicted topic, confidence percentage, and lyric excerpt.

### Quick Test Example
Try pasting these lines into the local web interface to test stanza pooling:
```text
Isitimela sishiya isiteshi ekuseni
Siqhamuka eGoli siya eThekwini
Abagibeli bahlabela ingoma yendlela

Izintaba zoKhahlamba zisibuka kude
Umoya wasolwandle usihlangabeza
```

---

## Repository Structure

```text
Isihloko-Song-Classifier/
├── app.py                                      # Local Gradio web interface (http://127.0.0.1:7860)
├── setup_project.py                            # Workspace, songutils.py, and CSV schema initializer
├── songutils.py                                # Chorus deduplication, stanza chunking & grouped splitting
├── train_isihloko.py                           # TF-IDF baseline & AfroXLMR fine-tuning pipeline
├── Isihloko_Songs_Notebook_Simplified.ipynb    # Interactive step-by-step Jupyter walkthrough
├── requirements.txt                            # Python dependencies
├── DATA_GUIDE.md                               # Dataset schema and preprocessing documentation
├── songs_zul_mock_csv.csv                      # Source 100-song synthetic isiZulu dataset
├── data/                                       # Generated processed dataset (data/songs_zul.csv)
└── artifacts/                                  # Saved model weights, metrics JSON & test predictions
```

> **Data & Privacy Note:** Keep any private or copyrighted lyric CSV files strictly in your local `data/` directory and excluded from version control (`.gitignore`).
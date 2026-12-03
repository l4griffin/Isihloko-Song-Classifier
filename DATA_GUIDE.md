# Dataset & Data Preparation Guide (`DATA_GUIDE.md`)

## 1. Data Sources & Licensing
* **Data A — `Davlan/sib200` (`zul_Latn`):** CC BY-SA 4.0 isiZulu news sentences across 7 topics (`train`: 701, `validation`: 99, `test`: 204).
* **Data B — `songs_zul_mock_csv.csv` -> `data/songs_zul.csv`:** 100 synthetic isiZulu songs (`S001`–`S100`) with invented titles, fictional artists, and synthetic `.example` archive citations so the pipeline runs without copyright risk.

## 2. Schema of `data/songs_zul.csv` (11 Columns)
| Column | Meaning |
| :--- | :--- |
| `song_id` | Unique identifier (`S001`–`S100`) |
| `title`, `artist`, `year` | Song metadata |
| `source` | Archive or collection reference |
| `licence_status` | Licensing category (`public domain`, `permission granted`, `own work`, `research use only`) |
| `lyrics` | Full song lyrics, one line per row, blank line between stanzas |
| `label` | Canonical SIB-200 topic (`science/technology`, `travel`, `politics`, `sports`, `health`, `entertainment`, `geography`) |
| `fit` | Thematic fit rating: `3` = clear fit, `2` = partial fit, `1` = poor fit (excluded from splits) |
| `annotator_1`, `annotator_2` | Independent annotator labels used to compute pre-adjudication Cohen's kappa |

## 3. Preprocessing & Split Rules (`songutils.py`)
1. **Schema Alignment (`bridge_mock_schema`):** Normalizes labels to lowercase and populates `annotator_1` and `annotator_2`.
2. **Fit Filtering (`fit >= 2`):** Drops songs rated `fit == 1` (`S010`, `S022`), keeping `98` songs.
3. **Chorus Deduplication & Stanza Chunking (`split_song_into_stanzas`):** Strips duplicate blocks/choruses and slices verses into at most `4` lines (`max_lines=4`) so each stanza fits within the `128`-token window (`104` unique stanzas).
4. **Grouped Split (`prepare_stanza_splits`):** Splits `70%` train / `15%` validation / `15%` test grouped strictly by `song_id` via `GroupShuffleSplit` so stanzas from the same song never leak across partitions.

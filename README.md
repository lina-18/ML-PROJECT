# Predicting wine critic scores before review

Master's ML group project — a leakage-aware model that estimates a wine's WineEnthusiast score (80–100) from information available **before** the review (origin, grape variety, winery, vintage, price), for wine buyers.

## Data and licence
- Source: Kaggle [`zynicide/wine-reviews`](https://www.kaggle.com/datasets/zynicide/wine-reviews), file `winemag-data-130k-v2.csv` only (129,971 rows × 14 columns), scraped from WineEnthusiast in June 2017 by Zack Thoutt.
- Licence: **CC BY-NC-SA 4.0** — non-commercial academic use, credit to the author. The data is **not** included in this repository.

Download (requires a Kaggle token in `~/.kaggle/kaggle.json`, never in the repo):
```bash
kaggle datasets download -d zynicide/wine-reviews -p data/raw --unzip
```
Only `data/raw/winemag-data-130k-v2.csv` is used.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## How to run
```bash
python run_all.py               # executes notebooks/01…07 in order
```
Notebook 01 creates the frozen grouped split `data/processed/train.parquet` / `test.parquet`. The test set is used only once, in Milestone 7.

## Structure
- `src/` — reusable code (`config.py`: seed and paths; `data.py`: loading, cleaning, split)
- `notebooks/` — one notebook per milestone
- `results/figures`, `results/tables` — outputs used in the report
- `docs/` — milestone logs, AI usage log, references, math section

# Pokémon TCG Card Valuation — Research Code Repository

**Dissertation:** Valuation of Collectible Cards Based on Intrinsic and Extrinsic Characteristics  
**Author:** Sanjay Maduri | Student ID: 250278613  
**Module:** AM41PR Research Project — MSc Data Science, Aston University (2025)

---

## Overview

This repository contains all Python code used in the MSc dissertation investigating the
determinants of Pokémon Trading Card Game (TCG) card market values. The analysis covers
40,483 card entries across 181 expansion sets, applying machine learning models (Random Forest,
Gradient Boosting) alongside statistical hypothesis tests to identify which intrinsic and
extrinsic card characteristics drive price formation.

---

## Repository Structure

```
pokemon-tcg-valuation/
│
├── data/
│   └── Pokemon_pricing_data.xlsx     ← Raw dataset (see Data section below)
│
├── src/
│   ├── preprocessing_utils.py        ← Shared preprocessing helper (imported by all scripts)
│   ├── 01_preprocessing.py           ← Data loading, type conversion, feature engineering
│   ├── 02_eda.py                     ← Exploratory data analysis & figures
│   ├── 03_statistical_tests.py       ← Hypothesis tests (Mann-Whitney U, Spearman, Kruskal-Wallis)
│   ├── 04_modelling.py               ← Model training & evaluation (all 4 models)
│   └── 05_feature_importance.py      ← Random Forest feature importance analysis & plot
│
├── figures/                          ← Auto-generated output figures (created on first run)
│
├── requirements.txt                  ← Python dependencies
└── README.md                         ← This file
```

---

## Data

The raw dataset (`Pokemon_pricing_data.xlsx`) is available via Google Drive (link in
dissertation Appendix A). Download it and place it in the `data/` directory before
running any scripts.

**Dataset summary:**
- 40,483 card entries
- 181 official expansion sets (Base Set 1998 → Scarlet & Violet 2024)
- 404 unique illustrators
- 17 columns including: Collection, Set_Name, Card_Number, Card_Name, Rarity,
  Card_Type, Pokemon_Type, HP, Illustrator, Value (£)

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/sanjay-maduri-250278613/pokemon-tcg-valuation.git
cd pokemon-tcg-valuation

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Reproducing Results

Run the scripts in order from the repository root:

```bash
# Step 1 — Preprocess data and save processed CSV
python src/01_preprocessing.py

# Step 2 — Exploratory data analysis (generates figures/)
python src/02_eda.py

# Step 3 — Statistical hypothesis tests
python src/03_statistical_tests.py

# Step 4 — Train and evaluate all models (reproduces Table 5.4 in dissertation)
python src/04_modelling.py

# Step 5 — Feature importance analysis (reproduces Table 5.5 & Figure 4)
python src/05_feature_importance.py
```

### Key Results (reproduced by Step 4)

| Model              | RMSE   | MAE    | R²     |
|--------------------|--------|--------|--------|
| Linear Regression  | 1.0737 | 0.7522 | 0.1148 |
| Ridge Regression   | 1.0737 | 0.7522 | 0.1148 |
| Gradient Boosting  | 0.6696 | 0.4116 | 0.6557 |
| **Random Forest**  | **0.5997** | **0.3388** | **0.7239** |

All metrics are on the log1p(Value) scale. Random seed = 42 throughout.

---

## Notes

- All models use `random_state=42` for full reproducibility.
- The train/test split is 80/20 (held-out test set: 8,097 samples).
- Log-transformation `log1p(Value)` is applied to the target variable to handle
  the extreme right-skew of the raw price distribution (skewness = 47.2).
- HP missing values (19.8% of entries) are imputed with 0 for non-Pokémon cards.

---

## Citation

If referencing this work:

> Maduri, S. (2025). *Valuation of Collectible Cards Based on Intrinsic and Extrinsic
> Characteristics*. MSc Dissertation, Aston University, Birmingham.

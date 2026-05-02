"""
04_modelling.py
---------------
Train and evaluate four regression models for Pokemon TCG card price prediction:
  1. Linear Regression (OLS baseline)
  2. Ridge Regression  (L2-regularised baseline)
  3. Random Forest     (best performer)
  4. Gradient Boosting

All models are trained on log1p(Value) to handle the right-skewed price
distribution. Evaluation metrics (RMSE, MAE, R²) are reported on the
held-out test set (20% of data, random_state=42).

Author : Sanjay Maduri (250278613)
Module : AM41PR Research Project — MSc Data Science, Aston University
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
import os, sys

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
from preprocessing_utils import preprocess   # noqa: E402

# ── Feature set ───────────────────────────────────────────────────────────────
FEATURES = [
    'Rarity_enc',           # Intrinsic: rarity tier
    'Card_Type_enc',        # Intrinsic: evolutionary stage
    'Pokemon_Type_enc',     # Intrinsic: elemental type
    'Collection_enc',       # Extrinsic: edition / print variant
    'HP_filled',            # Intrinsic: hit points (imputed)
    'Card_Position_Ratio',  # Intrinsic: ordinal position / set size
    'Is_1st_Edition',       # Extrinsic: First Edition binary flag
    'Is_Reverse_Holo',      # Extrinsic: Reverse Holo binary flag
    'Is_Charizard',         # Intrinsic: Charizard brand premium flag
    'Total_Cards_filled',   # Extrinsic: set size (print run proxy)
]
TARGET = 'log_value'


# ── Helpers ───────────────────────────────────────────────────────────────────
def evaluate(name: str, y_true, y_pred) -> dict:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    err_factor = np.exp(rmse)
    print(f"{name:<30}  RMSE={rmse:.4f}  MAE={mae:.4f}  "
          f"R²={r2:.4f}  (×{err_factor:.2f} price factor)")
    return {'model': name, 'RMSE': rmse, 'MAE': mae, 'R2': r2,
            'err_factor': err_factor}


def print_section(title: str) -> None:
    print(f"\n{'─'*60}\n  {title}\n{'─'*60}")


# ── Model definitions ─────────────────────────────────────────────────────────
def get_models() -> dict:
    return {
        'Linear Regression': LinearRegression(),
        'Ridge Regression (λ=1.0)': Ridge(alpha=1.0),
        'Random Forest': RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            random_state=42,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        ),
    }


# ── Main pipeline ─────────────────────────────────────────────────────────────
def run_modelling(df: pd.DataFrame) -> pd.DataFrame:

    X = df[FEATURES].fillna(0)
    y = df[TARGET]

    # Train / test split (80/20, stratify not needed for regression)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    print_section("Dataset Split")
    print(f"Training set : {len(X_train):,} samples")
    print(f"Test set     : {len(X_test):,} samples")
    print(f"Features     : {len(FEATURES)}")
    print(f"Target       : {TARGET}  (log1p transformed)")

    models  = get_models()
    results = []

    # ── Train and evaluate each model ──────────────────────────────────────
    print_section("Model Evaluation — Test Set")
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results.append(evaluate(name, y_test, y_pred))

    # ── 5-fold cross-validation on full dataset (Random Forest only) ───────
    print_section("5-Fold Cross-Validation — Random Forest")
    rf = models['Random Forest']
    cv_scores = cross_val_score(rf, X, y, cv=5, scoring='r2', n_jobs=-1)
    print(f"CV R² scores : {cv_scores.round(4)}")
    print(f"Mean CV R²   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    results_df = pd.DataFrame(results)
    return results_df, models['Random Forest']


if __name__ == '__main__':
    df = preprocess()
    results_df, best_model = run_modelling(df)
    print("\n=== Summary Table ===")
    print(results_df.to_string(index=False))

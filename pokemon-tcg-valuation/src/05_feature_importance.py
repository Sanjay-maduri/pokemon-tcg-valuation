"""
05_feature_importance.py
------------------------
Random Forest feature importance analysis and visualisation.
Produces:
  - Ranked importance table (mean decrease in Gini impurity)
  - Horizontal bar chart saved to /figures/

Author : Sanjay Maduri (250278613)
Module : AM41PR Research Project — MSc Data Science, Aston University
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import os, sys

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing_utils import preprocess   # noqa: E402

FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

FEATURES = [
    'Rarity_enc', 'Card_Type_enc', 'Pokemon_Type_enc', 'Collection_enc',
    'HP_filled', 'Card_Position_Ratio', 'Is_1st_Edition',
    'Is_Reverse_Holo', 'Is_Charizard', 'Total_Cards_filled',
]

# Human-readable labels for the plot
LABELS = {
    'Card_Position_Ratio': 'Card Position Ratio',
    'Total_Cards_filled':  'Total Cards in Set',
    'Collection_enc':      'Collection / Edition',
    'Rarity_enc':          'Rarity Tier',
    'HP_filled':           'HP (imputed)',
    'Pokemon_Type_enc':    'Pokémon Type',
    'Card_Type_enc':       'Card Type',
    'Is_1st_Edition':      '1st Edition Flag',
    'Is_Charizard':        'Charizard Flag',
    'Is_Reverse_Holo':     'Reverse Holo Flag',
}

# Colour by characteristic class
CLASS_COLOUR = {
    'Card_Position_Ratio': '#1B3A5C',   # intrinsic
    'Total_Cards_filled':  '#2C5F8A',   # extrinsic
    'Collection_enc':      '#2C5F8A',   # extrinsic
    'Rarity_enc':          '#1B3A5C',   # intrinsic
    'HP_filled':           '#1B3A5C',   # intrinsic
    'Pokemon_Type_enc':    '#1B3A5C',   # intrinsic
    'Card_Type_enc':       '#1B3A5C',   # intrinsic
    'Is_1st_Edition':      '#2C5F8A',   # extrinsic
    'Is_Charizard':        '#1B3A5C',   # intrinsic
    'Is_Reverse_Holo':     '#2C5F8A',   # extrinsic
}


def compute_importance(df: pd.DataFrame) -> pd.DataFrame:
    """Train RF and return sorted feature importance DataFrame."""
    X = df[FEATURES].fillna(0)
    y = df['log_value']

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2,
                                               random_state=42)
    rf = RandomForestRegressor(n_estimators=100, max_depth=15,
                                random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    imp = pd.DataFrame({
        'feature':    FEATURES,
        'importance': rf.feature_importances_,
    }).sort_values('importance', ascending=False).reset_index(drop=True)

    imp['label'] = imp['feature'].map(LABELS)
    imp['colour'] = imp['feature'].map(CLASS_COLOUR)
    imp['class'] = imp['feature'].map(
        lambda f: 'Extrinsic' if CLASS_COLOUR[f] == '#2C5F8A' else 'Intrinsic'
    )
    return imp


def plot_importance(imp: pd.DataFrame) -> None:
    """Save horizontal bar chart of feature importances."""
    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.barh(
        imp['label'][::-1],
        imp['importance'][::-1],
        color=imp['colour'][::-1].tolist(),
        edgecolor='white', linewidth=0.5
    )

    # Annotate bars with importance value
    for bar, val in zip(bars, imp['importance'][::-1]):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', ha='left', fontsize=8.5)

    # Legend
    intrinsic_patch = mpatches.Patch(color='#1B3A5C', label='Intrinsic')
    extrinsic_patch = mpatches.Patch(color='#2C5F8A', label='Extrinsic')
    ax.legend(handles=[intrinsic_patch, extrinsic_patch],
              loc='lower right', fontsize=9)

    ax.set_xlabel('Mean Decrease in Gini Impurity', fontsize=10)
    ax.set_title('Random Forest Feature Importances\n'
                 '(Pokémon TCG Card Valuation Model)',
                 fontsize=11, fontweight='bold')
    ax.set_xlim(0, imp['importance'].max() + 0.06)
    plt.tight_layout()

    path = os.path.join(FIGURES_DIR, 'fig4_feature_importance.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


if __name__ == '__main__':
    df = preprocess()
    imp = compute_importance(df)

    print("\n=== Feature Importance (Random Forest — Gini Impurity) ===")
    print(imp[['label', 'importance', 'class']].to_string(index=False))

    # Cumulative importance of top-4 features
    top4_cum = imp['importance'].head(4).sum()
    print(f"\nTop-4 cumulative importance: {top4_cum:.4f} "
          f"({top4_cum*100:.1f}% of total)")

    plot_importance(imp)
    print("\nFeature importance analysis complete.")

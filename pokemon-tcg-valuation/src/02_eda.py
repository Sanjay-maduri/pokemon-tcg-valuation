"""
02_eda.py
---------
Exploratory data analysis: descriptive statistics, rarity analysis,
collection edition premium analysis, and illustrator analysis.

Author : Sanjay Maduri (250278613)
Module : AM41PR Research Project — MSc Data Science, Aston University
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing_utils import preprocess   # noqa: E402  (shared helper)

FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)


# ── 1. Descriptive statistics ─────────────────────────────────────────────────
def descriptive_stats(df: pd.DataFrame) -> None:
    print("\n=== Descriptive Statistics: Value (£) ===")
    stats = df['Value'].describe(percentiles=[0.25, 0.5, 0.75])
    stats['skewness'] = df['Value'].skew()
    stats['n_above_100']  = (df['Value'] > 100).sum()
    stats['n_above_1000'] = (df['Value'] > 1000).sum()
    print(stats.to_string())

    # Distribution plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(df['Value'].clip(upper=200), bins=80,
                 color='#2C5F8A', edgecolor='white', linewidth=0.3)
    axes[0].set_title('Raw Value Distribution (clipped at £200)',
                      fontsize=11, fontweight='bold')
    axes[0].set_xlabel('Market Value (£)')
    axes[0].set_ylabel('Count')
    axes[0].xaxis.set_major_formatter(mtick.StrMethodFormatter('£{x:,.0f}'))

    axes[1].hist(df['log_value'], bins=60,
                 color='#1B3A5C', edgecolor='white', linewidth=0.3)
    axes[1].set_title('Log-Transformed Value Distribution',
                      fontsize=11, fontweight='bold')
    axes[1].set_xlabel('ln(Value + 1)')
    axes[1].set_ylabel('Count')

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'fig1_value_distribution.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


# ── 2. Rarity analysis ────────────────────────────────────────────────────────
def rarity_analysis(df: pd.DataFrame) -> None:
    print("\n=== Rarity Analysis ===")
    rarity_stats = (
        df.groupby('Rarity')['Value']
          .agg(['mean', 'median', 'count'])
          .sort_values('mean', ascending=False)
    )
    print(rarity_stats.head(20).to_string())

    # Spearman correlation: rarity rank vs log-median value
    from scipy.stats import spearmanr
    top_rarities = rarity_stats[rarity_stats['count'] >= 20].copy()
    top_rarities['rank'] = range(len(top_rarities))
    top_rarities['log_median'] = np.log1p(top_rarities['median'])
    rho, p = spearmanr(top_rarities['rank'], top_rarities['log_median'])
    print(f"\nSpearman rho (rarity rank vs log-median): {rho:.4f}, p={p:.4e}")

    # Bar chart: median value by top-15 rarities
    top15 = rarity_stats.head(15)
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(top15.index[::-1], top15['median'][::-1],
                   color='#2C5F8A', edgecolor='white')
    ax.set_xlabel('Median Market Value (£)')
    ax.set_title('Median Card Value by Rarity Tier (Top 15)',
                 fontsize=11, fontweight='bold')
    ax.xaxis.set_major_formatter(mtick.StrMethodFormatter('£{x:,.0f}'))
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'fig2_rarity_median_value.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


# ── 3. Collection edition premium ─────────────────────────────────────────────
def edition_analysis(df: pd.DataFrame) -> None:
    print("\n=== Collection Edition Analysis ===")
    coll_stats = (
        df.groupby('Collection')['Value']
          .agg(['mean', 'median', 'count'])
          .sort_values('median', ascending=False)
    )
    print(coll_stats.head(20).to_string())

    # Focused comparison: 1st Ed vs Unlimited vs Reverse Holo
    focus = ['1st Edition', 'Unlimited', 'Reverse Holo', 'Shadowless']
    focus_df = df[df['Collection'].isin(focus)]

    fig, ax = plt.subplots(figsize=(9, 5))
    colours = {'1st Edition': '#1B3A5C', 'Unlimited': '#2C5F8A',
                'Reverse Holo': '#3A7ABD', 'Shadowless': '#7BADD6'}
    for coll in focus:
        subset = focus_df[focus_df['Collection'] == coll]['log_value']
        ax.hist(subset, bins=40, alpha=0.65,
                label=f"{coll} (n={len(subset):,})",
                color=colours.get(coll, 'grey'), edgecolor='white',
                linewidth=0.2)
    ax.set_xlabel('ln(Value + 1)')
    ax.set_ylabel('Count')
    ax.set_title('Log-Value Distribution by Collection Edition',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'fig3_edition_distribution.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


# ── 4. Illustrator analysis ───────────────────────────────────────────────────
def illustrator_analysis(df: pd.DataFrame) -> None:
    print("\n=== Illustrator Analysis (min 10 cards) ===")
    illus = (
        df.groupby('Illustrator')['Value']
          .agg(['mean', 'median', 'count'])
          .query('count >= 10')
          .sort_values('mean', ascending=False)
    )
    print(illus.head(15).to_string())


# ── 5. Top-valued cards ───────────────────────────────────────────────────────
def top_cards(df: pd.DataFrame, n: int = 20) -> None:
    print(f"\n=== Top {n} Highest-Valued Cards ===")
    cols = ['Card_Name', 'Set_Name', 'Collection', 'Rarity', 'Value']
    print(df.nlargest(n, 'Value')[cols].to_string(index=False))


# ── 6. Set-level analysis ─────────────────────────────────────────────────────
def set_analysis(df: pd.DataFrame) -> None:
    print("\n=== Top Sets by Mean Card Value ===")
    set_stats = (
        df.groupby('Set_Name')
          .agg(mean_value=('Value', 'mean'),
               n_cards=('Card_ID', 'count'))
          .sort_values('mean_value', ascending=False)
    )
    print(set_stats.head(15).to_string())


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    from preprocessing_utils import preprocess   # noqa
    df = preprocess()

    descriptive_stats(df)
    rarity_analysis(df)
    edition_analysis(df)
    illustrator_analysis(df)
    top_cards(df)
    set_analysis(df)
    print("\nEDA complete. Figures saved to /figures/")

"""
03_statistical_tests.py
-----------------------
Formal hypothesis testing:
  - Mann-Whitney U test: First Edition vs Unlimited price premium
  - Spearman rank correlation: rarity tier vs log-median value
  - Kruskal-Wallis test: price differences across card type categories
  - Charizard premium significance test

Author : Sanjay Maduri (250278613)
Module : AM41PR Research Project — MSc Data Science, Aston University
"""

import pandas as pd
import numpy as np
from scipy import stats
import os, sys

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing_utils import preprocess   # noqa: E402


def sep(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


# ── Test 1: First Edition vs Unlimited (Mann-Whitney U) ───────────────────────
def test_first_edition_premium(df: pd.DataFrame) -> None:
    sep("TEST 1: First Edition vs Unlimited — Mann-Whitney U")

    ed1      = df[df['Collection'] == '1st Edition']['Value'].dropna()
    unlimited = df[df['Collection'] == 'Unlimited']['Value'].dropna()

    U, p = stats.mannwhitneyu(ed1, unlimited, alternative='greater')

    print(f"1st Edition  — n={len(ed1):,}, "
          f"median=£{ed1.median():.2f}, mean=£{ed1.mean():.2f}")
    print(f"Unlimited    — n={len(unlimited):,}, "
          f"median=£{unlimited.median():.2f}, mean=£{unlimited.mean():.2f}")
    print(f"\nMann-Whitney U = {U:,.1f}")
    print(f"p-value        = {p:.3e}")
    print(f"Median premium = {ed1.median() / unlimited.median():.1f}x")

    if p < 0.001:
        print("→ SIGNIFICANT at α=0.001: First Edition premium confirmed.")
    else:
        print("→ Not significant at α=0.001.")


# ── Test 2: Rarity vs log-median value (Spearman correlation) ─────────────────
def test_rarity_correlation(df: pd.DataFrame) -> None:
    sep("TEST 2: Rarity Rank vs Log-Median Value — Spearman ρ")

    rarity_stats = (
        df.groupby('Rarity')['Value']
          .agg(['median', 'count'])
          .query('count >= 20')
          .copy()
    )
    rarity_stats['rank']       = range(len(rarity_stats))
    rarity_stats['log_median'] = np.log1p(rarity_stats['median'])

    rho, p = stats.spearmanr(rarity_stats['rank'],
                              rarity_stats['log_median'])

    print(f"Rarity tiers with ≥20 cards: {len(rarity_stats)}")
    print(f"Spearman ρ = {rho:.4f}")
    print(f"p-value    = {p:.4e}")
    if abs(rho) > 0.5 and p < 0.05:
        print("→ Strong, statistically significant monotonic relationship.")


# ── Test 3: Card type price differences (Kruskal-Wallis) ─────────────────────
def test_card_type_differences(df: pd.DataFrame) -> None:
    sep("TEST 3: Card Type Price Differences — Kruskal-Wallis")

    # Only include card types with at least 30 entries
    valid_types = (df.groupby('Card_Type')['Value']
                     .count()
                     .loc[lambda s: s >= 30]
                     .index.tolist())

    groups = [df[df['Card_Type'] == ct]['log_value'].dropna().values
              for ct in valid_types]

    H, p = stats.kruskal(*groups)

    print(f"Card types included: {len(valid_types)}")
    print(f"Kruskal-Wallis H = {H:.2f}")
    print(f"p-value          = {p:.4e}")
    if p < 0.001:
        print("→ SIGNIFICANT at α=0.001: Card type categories differ in value.")

    # Summary per card type
    ct_summary = (
        df[df['Card_Type'].isin(valid_types)]
          .groupby('Card_Type')['Value']
          .agg(['mean', 'median', 'count'])
          .sort_values('mean', ascending=False)
    )
    print("\nMean / median value by card type (top 12):")
    print(ct_summary.head(12).to_string())


# ── Test 4: Charizard premium (Mann-Whitney U) ────────────────────────────────
def test_charizard_premium(df: pd.DataFrame) -> None:
    sep("TEST 4: Charizard Premium — Mann-Whitney U")

    charz   = df[df['Card_Name'].str.contains('Charizard', na=False)]['Value']
    no_charz = df[~df['Card_Name'].str.contains('Charizard', na=False)]['Value']

    U, p = stats.mannwhitneyu(charz, no_charz, alternative='greater')

    print(f"Charizard cards  — n={len(charz):,}, "
          f"median=£{charz.median():.2f}, mean=£{charz.mean():.2f}")
    print(f"All other cards  — n={len(no_charz):,}, "
          f"median=£{no_charz.median():.2f}, mean=£{no_charz.mean():.2f}")
    print(f"\nMann-Whitney U = {U:,.1f}")
    print(f"p-value        = {p:.3e}")
    print(f"Mean premium   = {charz.mean() / no_charz.mean():.1f}x")


# ── Test 5: HP correlation with Value ─────────────────────────────────────────
def test_hp_correlation(df: pd.DataFrame) -> None:
    sep("TEST 5: HP vs Value — Pearson and Spearman Correlation")

    subset = df[['HP', 'Value']].dropna()
    pearson_r, pearson_p   = stats.pearsonr(subset['HP'], subset['Value'])
    spearman_r, spearman_p = stats.spearmanr(subset['HP'], subset['Value'])

    print(f"Subset size (non-null HP): {len(subset):,}")
    print(f"Pearson  r = {pearson_r:.4f},  p = {pearson_p:.4e}")
    print(f"Spearman ρ = {spearman_r:.4f},  p = {spearman_p:.4e}")
    if abs(pearson_r) < 0.1:
        print("→ Very weak linear relationship between HP and Value.")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    df = preprocess()
    test_first_edition_premium(df)
    test_rarity_correlation(df)
    test_card_type_differences(df)
    test_charizard_premium(df)
    test_hp_correlation(df)
    print("\nAll statistical tests complete.")

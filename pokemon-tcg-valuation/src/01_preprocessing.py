"""
01_preprocessing.py
-------------------
Data loading, column assignment, type conversion, and feature engineering
for the Pokemon TCG card valuation project.

Author : Sanjay Maduri (250278613)
Module : AM41PR Research Project — MSc Data Science, Aston University
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data',
                         'Pokemon_pricing_data.xlsx')
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), '..', 'data',
                           'processed_data.csv')


def load_raw(path: str) -> pd.DataFrame:
    """Load the raw Excel file and fix the header row."""
    df = pd.read_excel(path, sheet_name='Card List', header=0)

    # First data row contains actual column names
    df.columns = [
        'Collection', 'Set_Name', 'Card_Number', 'Slash', 'Total_Cards',
        'Card_Name', 'Rarity', 'Card_Type', 'Pokemon_Type', 'HP',
        'Illustrator', 'Owned', 'Value', 'Default_Order',
        'Code_Dup_All', 'Code_Dup_Owned', 'Card_ID'
    ]
    df = df.iloc[1:].reset_index(drop=True)
    return df


def convert_types(df: pd.DataFrame) -> pd.DataFrame:
    """Cast numeric columns to float/int."""
    df['Value']       = pd.to_numeric(df['Value'],       errors='coerce')
    df['HP']          = pd.to_numeric(df['HP'],          errors='coerce')
    df['Card_Number'] = pd.to_numeric(df['Card_Number'], errors='coerce')
    df['Total_Cards'] = pd.to_numeric(df['Total_Cards'], errors='coerce')
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create all derived features used in modelling."""

    # --- Binary extrinsic flags ---
    df['Is_1st_Edition']  = (df['Collection'] == '1st Edition').astype(int)
    df['Is_Reverse_Holo'] = (df['Collection'] == 'Reverse Holo').astype(int)

    # --- Binary intrinsic flags ---
    df['Is_Charizard'] = df['Card_Name'].str.contains(
        'Charizard', na=False).astype(int)

    # --- HP imputation (median fill; 0 for non-Pokemon cards) ---
    pokemon_mask = df['HP'].notna()
    median_hp = df.loc[pokemon_mask, 'HP'].median()
    df['HP_filled'] = df['HP'].fillna(0)
    # For cards that are Pokemon type but missing HP, use median
    df.loc[pokemon_mask & df['HP'].isna(), 'HP_filled'] = median_hp

    # --- Set size imputation ---
    df['Total_Cards_filled'] = df['Total_Cards'].fillna(
        df['Total_Cards'].median())

    # --- Card position ratio (scarcity signal) ---
    df['Card_Position_Ratio'] = (
        df['Card_Number'].fillna(0) /
        (df['Total_Cards_filled'] + 1)
    )

    # --- Label encoding for categorical features ---
    le = LabelEncoder()
    for col in ['Rarity', 'Card_Type', 'Pokemon_Type', 'Collection']:
        df[col + '_enc'] = le.fit_transform(df[col].astype(str))

    # --- Log-transformed target ---
    df['log_value'] = np.log1p(df['Value'])

    return df


def preprocess(path: str = DATA_PATH) -> pd.DataFrame:
    """Full preprocessing pipeline. Returns processed DataFrame."""
    df = load_raw(path)
    df = convert_types(df)
    df = engineer_features(df)
    print(f"Loaded {len(df):,} card entries | "
          f"{df['Set_Name'].nunique()} sets | "
          f"{df['Illustrator'].nunique()} illustrators")
    print(f"Value range: £{df['Value'].min():.2f} – £{df['Value'].max():.2f}")
    print(f"Missing HP: {df['HP'].isna().sum():,} "
          f"({df['HP'].isna().mean()*100:.1f}%)")
    return df


if __name__ == '__main__':
    df = preprocess()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Processed data saved to {OUTPUT_PATH}")

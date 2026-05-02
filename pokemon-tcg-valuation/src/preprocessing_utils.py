"""
preprocessing_utils.py
----------------------
Shared preprocessing helper imported by all analysis scripts (02–05).
Wraps the full pipeline from 01_preprocessing.py into a single
importable `preprocess()` function.

Author : Sanjay Maduri (250278613)
Module : AM41PR Research Project — MSc Data Science, Aston University
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os

# Default path assumes the script is run from the repo root or /src/
_DEFAULT_DATA = os.path.join(
    os.path.dirname(__file__), '..', 'data', 'Pokemon_pricing_data.xlsx'
)


def preprocess(path: str = _DEFAULT_DATA) -> pd.DataFrame:
    """
    Load the raw Pokemon pricing Excel file and return a fully processed
    DataFrame ready for EDA and modelling.

    Parameters
    ----------
    path : str
        Path to the Excel file (default: ../data/Pokemon_pricing_data.xlsx)

    Returns
    -------
    pd.DataFrame
        Processed DataFrame with all engineered features and log_value target.
    """
    # ── Load ──────────────────────────────────────────────────────────────────
    df = pd.read_excel(path, sheet_name='Card List', header=0)
    df.columns = [
        'Collection', 'Set_Name', 'Card_Number', 'Slash', 'Total_Cards',
        'Card_Name', 'Rarity', 'Card_Type', 'Pokemon_Type', 'HP',
        'Illustrator', 'Owned', 'Value', 'Default_Order',
        'Code_Dup_All', 'Code_Dup_Owned', 'Card_ID'
    ]
    df = df.iloc[1:].reset_index(drop=True)

    # ── Type conversion ───────────────────────────────────────────────────────
    df['Value']       = pd.to_numeric(df['Value'],       errors='coerce')
    df['HP']          = pd.to_numeric(df['HP'],          errors='coerce')
    df['Card_Number'] = pd.to_numeric(df['Card_Number'], errors='coerce')
    df['Total_Cards'] = pd.to_numeric(df['Total_Cards'], errors='coerce')

    # ── Feature engineering ───────────────────────────────────────────────────
    df['Is_1st_Edition']  = (df['Collection'] == '1st Edition').astype(int)
    df['Is_Reverse_Holo'] = (df['Collection'] == 'Reverse Holo').astype(int)
    df['Is_Charizard']    = df['Card_Name'].str.contains(
                                'Charizard', na=False).astype(int)

    df['HP_filled']          = df['HP'].fillna(0)
    df['Total_Cards_filled'] = df['Total_Cards'].fillna(
                                   df['Total_Cards'].median())
    df['Card_Position_Ratio'] = (
        df['Card_Number'].fillna(0) / (df['Total_Cards_filled'] + 1)
    )

    le = LabelEncoder()
    for col in ['Rarity', 'Card_Type', 'Pokemon_Type', 'Collection']:
        df[col + '_enc'] = le.fit_transform(df[col].astype(str))

    df['log_value'] = np.log1p(df['Value'])

    return df

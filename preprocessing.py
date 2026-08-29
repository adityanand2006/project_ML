"""
preprocessing.py
----------------
Handles all data-cleaning and feature-engineering steps before training.

Steps
-----
1. Load the CSV dataset
2. Inspect and report missing values
3. Encode the categorical 'language' column with one-hot encoding
4. Scale numerical features with StandardScaler
5. Split into train / test sets
6. Save the fitted scaler for reuse in the Streamlit app
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ──────────────────────────────────────────────
# Public constants (used by other modules)
# ──────────────────────────────────────────────
DATA_PATH    = "data/software_effort.csv"
SCALER_PATH  = "models/scaler.pkl"
COLUMNS_PATH = "models/feature_columns.pkl"   # order of columns after encoding

NUMERICAL_FEATURES    = ["loc", "complexity", "experience", "team_size", "tools"]
CATEGORICAL_FEATURES  = ["language"]
TARGET                = "effort_hours"


# ──────────────────────────────────────────────
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load CSV and do a basic sanity check."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Run  python data/generate_dataset.py  first."
        )
    df = pd.read_csv(path)
    print(f"[✓] Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


# ──────────────────────────────────────────────
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Step 1 – Missing value handling.
    • Numeric columns  → fill with column median (robust to outliers)
    • Categorical cols → fill with mode (most frequent value)
    """
    missing = df.isnull().sum()
    if missing.any():
        print("\n[!] Missing values detected:")
        print(missing[missing > 0])
    else:
        print("[✓] No missing values found.")

    for col in NUMERICAL_FEATURES + [TARGET]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    return df


# ──────────────────────────────────────────────
def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Step 2 – One-hot encode the 'language' column.
    drop_first=True removes one dummy to avoid multicollinearity.
    """
    df = pd.get_dummies(df, columns=CATEGORICAL_FEATURES, drop_first=True)
    print(f"[✓] After encoding: {df.shape[1]} columns")
    return df


# ──────────────────────────────────────────────
def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    save_scaler: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Step 3 – StandardScaler: zero mean, unit variance.

    IMPORTANT: fit only on training data to prevent data leakage,
    then transform both train and test sets.
    """
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
    )
    print("[✓] Features scaled with StandardScaler.")

    if save_scaler:
        os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
        with open(SCALER_PATH, "wb") as f:
            pickle.dump(scaler, f)
        print(f"[✓] Scaler saved → {SCALER_PATH}")

    return X_train_scaled, X_test_scaled, scaler


# ──────────────────────────────────────────────
def preprocess(
    path: str = DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Full preprocessing pipeline.

    Returns
    -------
    X_train, X_test, y_train, y_test, feature_names
    """
    # 1. Load
    df = load_data(path)

    # 2. Handle missing values
    df = handle_missing_values(df)

    # 3. Separate target
    y = df[TARGET]
    X = df.drop(columns=[TARGET])

    # 4. Encode categorical features
    X = encode_categoricals(X)

    # 5. Save feature column order (needed for consistent prediction later)
    os.makedirs("models", exist_ok=True)
    with open(COLUMNS_PATH, "wb") as f:
        pickle.dump(list(X.columns), f)
    print(f"[✓] Feature column order saved → {COLUMNS_PATH}")

    # 6. Train / test split (stratified by complexity bins for balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"[✓] Split: {len(X_train)} train, {len(X_test)} test samples")

    # 7. Scale features
    X_train_s, X_test_s, _ = scale_features(X_train, X_test)

    feature_names = list(X_train_s.columns)
    return X_train_s, X_test_s, y_train, y_test, feature_names


# ──────────────────────────────────────────────
if __name__ == "__main__":
    X_train, X_test, y_train, y_test, features = preprocess()
    print("\nFeature columns:", features)
    print("X_train shape:", X_train.shape)
    print("y_train sample:\n", y_train.head())

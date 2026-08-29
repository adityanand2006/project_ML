"""
prediction.py
-------------
Loads the saved best model and scaler, then makes predictions
on new user-supplied inputs.

This module is imported by the Streamlit app (app.py) and can also
be run standalone from the terminal for quick testing.
"""

import os
import pickle

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────
# Paths (must match training.py)
# ──────────────────────────────────────────────
BEST_MODEL_PATH = "models/best_model.pkl"
SCALER_PATH     = "models/scaler.pkl"
COLUMNS_PATH    = "models/feature_columns.pkl"

# All unique language categories used during training
# Must match the categories in generate_dataset.py
LANGUAGES = ["Python", "Java", "C++", "JavaScript"]


# ──────────────────────────────────────────────
def load_artifacts() -> tuple:
    """
    Load the trained model, fitted scaler, and column order.
    Raises a clear error if training hasn't been run yet.
    """
    for path in (BEST_MODEL_PATH, SCALER_PATH, COLUMNS_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing artifact: '{path}'. "
                "Run  python training.py  first to train the models."
            )

    with open(BEST_MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    with open(COLUMNS_PATH, "rb") as f:
        feature_columns = pickle.load(f)

    return model, scaler, feature_columns


# ──────────────────────────────────────────────
def build_input_row(
    loc: int,
    complexity: int,
    experience: int,
    team_size: int,
    language: str,
    tools: int,
    feature_columns: list,
) -> pd.DataFrame:
    """
    Convert raw user inputs into a DataFrame row that matches
    the exact column structure the model was trained on.

    Parameters
    ----------
    loc         : Lines of Code (integer)
    complexity  : 1 = Low, 2 = Medium, 3 = High
    experience  : Team experience in years
    team_size   : Number of developers
    language    : One of Python / Java / C++ / JavaScript
    tools       : Tooling quality (1–5)
    feature_columns : Ordered list of columns from training

    Returns
    -------
    DataFrame with one row ready to be scaled and predicted.
    """
    # Start with a zero-filled row matching training columns
    row = pd.DataFrame([np.zeros(len(feature_columns))], columns=feature_columns)

    # Fill numerical columns
    row["loc"]        = loc
    row["complexity"] = complexity
    row["experience"] = experience
    row["team_size"]  = team_size
    row["tools"]      = tools

    # One-hot encode language (drop_first=True was used → 'C++' is the reference)
    # Columns are named  language_Java, language_JavaScript, language_Python
    lang_col = f"language_{language}"
    if lang_col in feature_columns:
        row[lang_col] = 1  # set the matching dummy column to 1

    return row


# ──────────────────────────────────────────────
def predict_effort(
    loc: int,
    complexity: int,
    experience: int,
    team_size: int  = 3,
    language: str   = "Python",
    tools: int      = 3,
) -> dict:
    """
    End-to-end prediction pipeline.

    Returns a dict with:
      effort_hours : predicted effort
      effort_days  : effort converted to 8-hour working days
      cost_usd     : rough cost estimate at $50/hour (typical offshore rate)
    """
    # Load saved artifacts
    model, scaler, feature_columns = load_artifacts()

    # Build the input row
    input_df = build_input_row(
        loc, complexity, experience, team_size, language, tools, feature_columns
    )

    # Scale with the SAME scaler used during training
    # Keep as DataFrame so sklearn doesn't warn about feature names
    input_scaled = pd.DataFrame(
        scaler.transform(input_df), columns=input_df.columns
    )

    # Predict
    effort_hours = float(model.predict(input_scaled)[0])
    effort_hours = max(effort_hours, 1.0)   # never predict 0 or negative

    effort_days = effort_hours / 8
    cost_usd    = effort_hours * 50         # $50/hr assumed rate

    return {
        "effort_hours": round(effort_hours, 1),
        "effort_days":  round(effort_days,  1),
        "cost_usd":     round(cost_usd,     2),
    }


# ──────────────────────────────────────────────
# Quick CLI test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 45)
    print("  Software Effort Estimator – Quick Test")
    print("=" * 45)

    test_cases = [
        dict(loc=500,   complexity=1, experience=5,  team_size=2,  language="Python",     tools=4),
        dict(loc=5000,  complexity=2, experience=3,  team_size=5,  language="Java",       tools=3),
        dict(loc=20000, complexity=3, experience=10, team_size=10, language="C++",        tools=2),
        dict(loc=1000,  complexity=1, experience=8,  team_size=3,  language="JavaScript", tools=5),
    ]

    for i, tc in enumerate(test_cases, 1):
        result = predict_effort(**tc)
        print(f"\n  Test {i}: LOC={tc['loc']:,}  Complexity={tc['complexity']}"
              f"  Exp={tc['experience']}yr  Lang={tc['language']}")
        print(f"    → Effort : {result['effort_hours']} hours  "
              f"({result['effort_days']} days)")
        print(f"    → Cost   : ${result['cost_usd']:,.2f}")

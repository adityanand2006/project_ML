"""
generate_dataset.py
-------------------
Generates a synthetic-but-realistic software effort dataset inspired by
the NASA COCOMO / Desharnais public datasets.  Using a synthetic version
keeps the project self-contained and avoids download issues, while still
reflecting the statistical patterns found in real datasets.
"""

import numpy as np
import pandas as pd
import os

# Reproducible results
np.random.seed(42)

N = 500  # number of project samples


def generate_dataset(save_path: str = "data/software_effort.csv") -> pd.DataFrame:
    """
    Generate a synthetic software-effort dataset and save it as CSV.

    Features
    --------
    loc         : Lines of Code (100 – 50 000)
    complexity  : Cyclomatic complexity level (1=Low, 2=Medium, 3=High)
    experience  : Team experience in years (1 – 20)
    team_size   : Number of developers (1 – 15)
    language    : Programming language (Python, Java, C++, JavaScript)
    tools       : Tooling quality score (1 – 5)

    Target
    ------
    effort_hours: Actual development effort in person-hours
    """

    # --- Raw feature generation ---
    loc         = np.random.randint(100, 50_000, N)
    complexity  = np.random.choice([1, 2, 3], N, p=[0.35, 0.45, 0.20])
    experience  = np.random.randint(1, 21, N)
    team_size   = np.random.randint(1, 16, N)
    language    = np.random.choice(["Python", "Java", "C++", "JavaScript"], N)
    tools       = np.random.randint(1, 6, N)

    # --- Effort formula (COCOMO-inspired, with noise) ---
    # Base effort grows with LOC, amplified by complexity, reduced by experience & tools
    complexity_factor = {1: 0.8, 2: 1.0, 3: 1.4}
    c_factor = np.array([complexity_factor[c] for c in complexity])

    effort = (
        2.5
        * (loc / 1000) ** 1.05       # COCOMO-like power law
        * c_factor                    # complexity penalty
        * (team_size ** 0.5)          # more people → more coordination
        / (experience ** 0.25)        # experience reduces effort
        / (tools ** 0.15)             # better tools reduce effort
    )

    # Add realistic noise (±20%)
    noise = np.random.normal(1.0, 0.2, N)
    effort_hours = np.maximum(effort * noise * 10, 5).round(1)  # at least 5 hours

    df = pd.DataFrame({
        "loc":          loc,
        "complexity":   complexity,
        "experience":   experience,
        "team_size":    team_size,
        "language":     language,
        "tools":        tools,
        "effort_hours": effort_hours,
    })

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"[✓] Dataset saved → {save_path}  ({N} rows)")
    return df


if __name__ == "__main__":
    df = generate_dataset()
    print(df.head())
    print("\nDataset statistics:")
    print(df.describe())

"""
training.py
-----------
Trains three regression models and compares their performance.

Models
------
1. Linear Regression   – simple baseline
2. Decision Tree       – captures non-linear relationships
3. Random Forest       – ensemble, generally best performer

Evaluation metrics
------------------
MAE  : Mean Absolute Error  – average |actual − predicted| in hours
RMSE : Root Mean Squared Error – penalises large errors more heavily
R²   : Coefficient of determination – how much variance is explained
"""

import os
import pickle
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless backend – no display required
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.linear_model    import LinearRegression
from sklearn.tree            import DecisionTreeRegressor
from sklearn.ensemble        import RandomForestRegressor
from sklearn.metrics         import mean_absolute_error, mean_squared_error, r2_score

from preprocessing import preprocess

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
MODEL_DIR = "models"
PLOT_DIR  = "plots"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def rmse(y_true, y_pred) -> float:
    return np.sqrt(mean_squared_error(y_true, y_pred))


def evaluate(name: str, model, X_test, y_test) -> dict:
    """Run predictions and compute evaluation metrics."""
    y_pred = model.predict(X_test)
    mae_val  = mean_absolute_error(y_test, y_pred)
    rmse_val = rmse(y_test, y_pred)
    r2_val   = r2_score(y_test, y_pred)

    print(f"\n  ┌─ {name}")
    print(f"  │  MAE  : {mae_val:.2f} hours")
    print(f"  │  RMSE : {rmse_val:.2f} hours")
    print(f"  └─ R²   : {r2_val:.4f}")

    return {
        "name":    name,
        "model":   model,
        "y_pred":  y_pred,
        "mae":     mae_val,
        "rmse":    rmse_val,
        "r2":      r2_val,
    }


# ──────────────────────────────────────────────
# Plotting helpers
# ──────────────────────────────────────────────
def plot_actual_vs_predicted(results: list, y_test):
    """Scatter plot: Actual vs Predicted for each model."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Actual vs Predicted Effort (hours)", fontsize=15, fontweight="bold")

    colors = ["#4C72B0", "#DD8452", "#55A868"]
    for ax, res, color in zip(axes, results, colors):
        ax.scatter(y_test, res["y_pred"], alpha=0.5, color=color, edgecolors="white", s=30)
        # Perfect prediction line
        mn = min(y_test.min(), res["y_pred"].min())
        mx = max(y_test.max(), res["y_pred"].max())
        ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.5, label="Perfect fit")
        ax.set_title(res["name"], fontsize=12, fontweight="bold")
        ax.set_xlabel("Actual Effort (hours)")
        ax.set_ylabel("Predicted Effort (hours)")
        ax.legend(fontsize=9)
        ax.text(
            0.05, 0.92,
            f"MAE={res['mae']:.1f}  R²={res['r2']:.3f}",
            transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
        )

    plt.tight_layout()
    path = f"{PLOT_DIR}/actual_vs_predicted.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[✓] Plot saved → {path}")


def plot_feature_importance(results: list, feature_names: list):
    """Horizontal bar chart of feature importances (tree-based models only)."""
    tree_results = [r for r in results if hasattr(r["model"], "feature_importances_")]
    if not tree_results:
        return

    fig, axes = plt.subplots(1, len(tree_results), figsize=(14, 5))
    if len(tree_results) == 1:
        axes = [axes]

    fig.suptitle("Feature Importance", fontsize=15, fontweight="bold")
    colors = ["#DD8452", "#55A868"]

    for ax, res, color in zip(axes, tree_results, colors):
        importances = res["model"].feature_importances_
        indices     = np.argsort(importances)
        ax.barh(
            [feature_names[i] for i in indices],
            importances[indices],
            color=color, edgecolor="white",
        )
        ax.set_title(res["name"], fontsize=12, fontweight="bold")
        ax.set_xlabel("Importance Score")

    plt.tight_layout()
    path = f"{PLOT_DIR}/feature_importance.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Plot saved → {path}")


def plot_metrics_comparison(results: list):
    """Bar chart comparing MAE and RMSE across models."""
    names = [r["name"] for r in results]
    maes  = [r["mae"]  for r in results]
    rmses = [r["rmse"] for r in results]
    r2s   = [r["r2"]   for r in results]

    x = np.arange(len(names))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Model Comparison", fontsize=15, fontweight="bold")

    # MAE & RMSE
    ax1.bar(x - width/2, maes,  width, label="MAE",  color="#4C72B0", alpha=0.85)
    ax1.bar(x + width/2, rmses, width, label="RMSE", color="#C44E52", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=10)
    ax1.set_ylabel("Error (hours)")
    ax1.set_title("MAE vs RMSE (lower is better)")
    ax1.legend()
    for i, (m, r) in enumerate(zip(maes, rmses)):
        ax1.text(i - width/2, m + 0.5, f"{m:.1f}", ha="center", fontsize=8)
        ax1.text(i + width/2, r + 0.5, f"{r:.1f}", ha="center", fontsize=8)

    # R²
    ax2.bar(x, r2s, width * 2, color="#55A868", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=10)
    ax2.set_ylabel("R² Score")
    ax2.set_title("R² Score (higher is better)")
    ax2.set_ylim(0, 1)
    for i, r in enumerate(r2s):
        ax2.text(i, r + 0.01, f"{r:.3f}", ha="center", fontsize=9)

    plt.tight_layout()
    path = f"{PLOT_DIR}/metrics_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Plot saved → {path}")


# ──────────────────────────────────────────────
# Main training pipeline
# ──────────────────────────────────────────────
def train_and_evaluate():
    print("=" * 55)
    print("  Software Effort Estimation – Model Training")
    print("=" * 55)

    # ── 1. Preprocess ──
    X_train, X_test, y_train, y_test, feature_names = preprocess()

    # ── 2. Define models ──
    models = [
        (
            "Linear Regression",
            LinearRegression(),
        ),
        (
            "Decision Tree",
            DecisionTreeRegressor(max_depth=8, random_state=42),
        ),
        (
            "Random Forest",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]

    # ── 3. Train + Evaluate ──
    print("\n[Training & Evaluating Models…]")
    results = []
    for name, model in models:
        t0 = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - t0
        print(f"  → {name} trained in {elapsed:.2f}s")
        res = evaluate(name, model, X_test, y_test)
        results.append(res)

    # ── 4. Save best model (lowest RMSE) ──
    best = min(results, key=lambda r: r["rmse"])
    print(f"\n[✓] Best model: {best['name']}  (RMSE = {best['rmse']:.2f})")

    for res in results:
        safe_name = res["name"].lower().replace(" ", "_")
        path = f"{MODEL_DIR}/{safe_name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(res["model"], f)
        print(f"[✓] Model saved → {path}")

    # Mark the best model for the app to load
    with open(f"{MODEL_DIR}/best_model.pkl", "wb") as f:
        pickle.dump(best["model"], f)
    print(f"[✓] Best model saved → {MODEL_DIR}/best_model.pkl")

    # ── 5. Plots ──
    print("\n[Generating plots…]")
    plot_actual_vs_predicted(results, y_test.values)
    plot_feature_importance(results, feature_names)
    plot_metrics_comparison(results)

    # ── 6. Summary table ──
    summary = pd.DataFrame(
        [{"Model": r["name"], "MAE": round(r["mae"], 2),
          "RMSE": round(r["rmse"], 2), "R²": round(r["r2"], 4)}
         for r in results]
    )
    print("\n" + "=" * 55)
    print("  Final Comparison Table")
    print("=" * 55)
    print(summary.to_string(index=False))
    summary.to_csv(f"{PLOT_DIR}/metrics_summary.csv", index=False)

    return results, feature_names


if __name__ == "__main__":
    train_and_evaluate()

"""
run_all.py
----------
One-shot script that runs the complete pipeline end-to-end:
  1. Generate synthetic dataset
  2. Preprocess data
  3. Train models and generate plots
  4. Run a quick prediction test

After this completes successfully, launch the app with:
    streamlit run app.py
"""

import sys

print("\n" + "=" * 60)
print("  SOFTWARE COST & EFFORT ESTIMATION — Full Pipeline")
print("=" * 60)

# ── Step 1: Generate dataset ──────────────────────────────────
print("\n[STEP 1] Generating dataset…")
try:
    from data.generate_dataset import generate_dataset
    generate_dataset()
except Exception as e:
    print(f"ERROR in dataset generation: {e}")
    sys.exit(1)

# ── Step 2 + 3: Train models ──────────────────────────────────
print("\n[STEP 2 & 3] Preprocessing + Training…")
try:
    from training import train_and_evaluate
    results, feature_names = train_and_evaluate()
except Exception as e:
    print(f"ERROR during training: {e}")
    sys.exit(1)

# ── Step 4: Quick prediction test ─────────────────────────────
print("\n[STEP 4] Running prediction test…")
try:
    from prediction import predict_effort
    sample = predict_effort(
        loc=8000, complexity=2, experience=6,
        team_size=4, language="Python", tools=4,
    )
    print("\n  Sample prediction:")
    print(f"    LOC=8,000 | Complexity=Medium | Experience=6yr | Team=4 | Python | Tools=4")
    print(f"    → Effort : {sample['effort_hours']} hours  ({sample['effort_days']} days)")
    print(f"    → Cost   : ${sample['cost_usd']:,.2f}")
except Exception as e:
    print(f"ERROR during prediction: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("  ✅  Pipeline complete!")
print("  Launch the app:  streamlit run app.py")
print("=" * 60 + "\n")

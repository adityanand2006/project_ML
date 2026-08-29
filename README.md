# 💻 Automated Software Cost & Effort Estimation using Machine Learning

A clean, beginner-friendly academic ML project that predicts the development
effort (in person-hours) and cost for a software project given key project
parameters — using three regression models and a Streamlit web UI.

---

## 📁 Project Structure

```
software_effort_estimator/
│
├── data/
│   ├── generate_dataset.py     # Generates the synthetic dataset (CSV)
│   └── software_effort.csv     # Generated automatically on first run
│
├── models/                     # Saved after training
│   ├── linear_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── feature_columns.pkl
│
├── plots/                      # Generated automatically during training
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   ├── metrics_comparison.png
│   └── metrics_summary.csv
│
├── preprocessing.py    # Data loading, cleaning, encoding, scaling
├── training.py         # Model training, evaluation, plots
├── prediction.py       # Inference on new inputs
├── app.py              # Streamlit web application
├── run_all.py          # One-shot pipeline runner
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline (dataset → training → test prediction)

```bash
python run_all.py
```

This will:
- Generate `data/software_effort.csv`  (500 rows)
- Train Linear Regression, Decision Tree, Random Forest
- Save models to `models/`
- Save plots to `plots/`
- Print a sample prediction

### 3. Launch the Streamlit app

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

### 4. (Optional) Run individual modules

```bash
# Generate dataset only
python data/generate_dataset.py

# Train only (requires dataset)
python training.py

# Test predictions from terminal
python prediction.py
```

---

## 🔢 Input Features

| Feature       | Type       | Description                              | Range          |
|---------------|------------|------------------------------------------|----------------|
| LOC           | Integer    | Lines of Code                            | 100 – 50,000   |
| Complexity    | Ordinal    | 1=Low, 2=Medium, 3=High                  | 1 / 2 / 3      |
| Experience    | Integer    | Team average experience in years         | 1 – 20         |
| Team Size     | Integer    | Number of developers                     | 1 – 15         |
| Language      | Categorical| Primary programming language             | 4 options      |
| Tools         | Integer    | Tooling quality score                    | 1 – 5          |

**Target:** `effort_hours` (person-hours of development effort)

---

## 📊 Sample Results

### Model Comparison

| Model             |  MAE (hrs) | RMSE (hrs) |   R²   |
|-------------------|-----------|-----------|--------|
| Linear Regression |   339     |   493     | 0.739  |
| Decision Tree     |   251     |   441     | 0.791  |
| **Random Forest** | **181**   | **294**   | **0.907** |

Random Forest wins — it captures the non-linear relationships in the data best.

### Sample Prediction (from `prediction.py`)

| Input | Value |
|-------|-------|
| LOC | 8,000 |
| Complexity | Medium (2) |
| Experience | 6 years |
| Team Size | 4 developers |
| Language | Python |
| Tools | 4/5 |

**Output:**
```
→ Effort : 265 person-hours  (33 working days)
→ Cost   : $13,254  (at $50/hr)
```

---

## 🧠 Models & Metrics Explained

### Models
- **Linear Regression** — assumes a straight-line relationship between inputs
  and effort. Simple but may underfit non-linear patterns.
- **Decision Tree** — learns if-else rules from data. Captures non-linearity
  but can overfit without depth constraints.
- **Random Forest** — an ensemble of 200 decision trees. Averages their
  predictions, reducing variance and overfitting. Best performer.

### Metrics
- **MAE (Mean Absolute Error)** — average of |actual − predicted|.
  Intuitive: "on average, we're off by X hours."
- **RMSE (Root Mean Squared Error)** — like MAE but penalises large errors
  more heavily. Good for catching big mispredictions.
- **R² (R-squared)** — fraction of effort variance explained by the model.
  1.0 = perfect; 0.0 = no better than predicting the mean.

---

## ⚠️ Limitations & Notes

- The dataset is **synthetic** but follows COCOMO-inspired statistical patterns.
  For production use, replace with real project data (NASA, Desharnais, etc.).
- Effort estimates are inherently uncertain — treat outputs as **ranges**, not
  exact values. Add a 20–30 % buffer for unknowns.
- Hourly rate is configurable in the Streamlit sidebar.

---

## 🛠 Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Language |
| pandas / numpy | Data manipulation |
| scikit-learn | ML models, preprocessing |
| matplotlib | Plotting |
| Streamlit | Web UI |

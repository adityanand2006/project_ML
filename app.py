"""
app.py
------
Streamlit web application for Software Cost & Effort Estimation.

Run with:
    streamlit run app.py

Features
--------
• Sidebar sliders / selects for project inputs
• Displays predicted effort (hours & days) and estimated cost
• Shows training plots (actual vs predicted, feature importance)
• Displays model comparison metrics
"""

import os
import pickle

import pandas as pd
import streamlit as st

from prediction import predict_effort, LANGUAGES

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Software Effort Estimator",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS – clean, professional look
# ──────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1117; color: #e0e0e0; }

    /* Card-style metric boxes */
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252840);
        border: 1px solid #3a3f5c;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        margin: 6px 0;
    }
    .metric-label { font-size: 0.85rem; color: #8892b0; letter-spacing: 0.08em; text-transform: uppercase; }
    .metric-value { font-size: 2.2rem; font-weight: 700; color: #64ffda; margin: 4px 0; }
    .metric-sub   { font-size: 0.8rem; color: #8892b0; }

    /* Section headers */
    .section-header {
        border-left: 4px solid #64ffda;
        padding-left: 12px;
        margin: 20px 0 10px 0;
        font-size: 1.1rem;
        font-weight: 600;
        color: #ccd6f6;
    }

    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #161b27; }

    /* Predict button */
    div.stButton > button {
        background: linear-gradient(135deg, #64ffda, #0078d7);
        color: #0f1117;
        font-weight: 700;
        font-size: 1rem;
        border: none;
        border-radius: 8px;
        padding: 12px 32px;
        width: 100%;
        cursor: pointer;
        transition: opacity 0.2s;
    }
    div.stButton > button:hover { opacity: 0.88; }

    /* Info box */
    .info-box {
        background: #1a1f2e;
        border: 1px solid #2d3250;
        border-radius: 8px;
        padding: 14px 18px;
        font-size: 0.88rem;
        color: #a8b2d8;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────
st.markdown("## 💻 Software Cost & Effort Estimator")
st.markdown(
    "<p style='color:#8892b0;margin-top:-10px;'>ML-powered estimates for your software projects</p>",
    unsafe_allow_html=True,
)
st.divider()


# ──────────────────────────────────────────────
# Check whether models are trained
# ──────────────────────────────────────────────
models_ready = all(
    os.path.exists(p)
    for p in ("models/best_model.pkl", "models/scaler.pkl", "models/feature_columns.pkl")
)

if not models_ready:
    st.warning(
        "⚠️  Models not found. Please run the training pipeline first:\n\n"
        "```bash\npython data/generate_dataset.py\npython training.py\n```"
    )
    st.stop()


# ──────────────────────────────────────────────
# Sidebar – inputs
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛠 Project Parameters")
    st.caption("Adjust sliders to match your project")

    loc = st.slider(
        "Lines of Code (LOC)",
        min_value=100, max_value=50_000, value=5_000, step=100,
        help="Total estimated lines of source code",
    )

    complexity = st.select_slider(
        "Project Complexity",
        options=[1, 2, 3],
        value=2,
        format_func=lambda x: {1: "🟢 Low", 2: "🟡 Medium", 3: "🔴 High"}[x],
    )

    experience = st.slider(
        "Team Experience (years)",
        min_value=1, max_value=20, value=5,
        help="Average years of relevant experience",
    )

    team_size = st.slider(
        "Team Size (developers)",
        min_value=1, max_value=15, value=3,
    )

    language = st.selectbox(
        "Primary Language",
        options=LANGUAGES,
        index=0,
    )

    tools = st.slider(
        "Tooling Quality (1–5)",
        min_value=1, max_value=5, value=3,
        help="1 = basic tools, 5 = best-in-class IDEs, CI/CD, testing",
    )

    hourly_rate = st.number_input(
        "Hourly Rate (USD)",
        min_value=10, max_value=500, value=50, step=5,
        help="Developer hourly cost for cost estimation",
    )

    st.divider()
    predict_btn = st.button("⚡ Estimate Effort & Cost", use_container_width=True)


# ──────────────────────────────────────────────
# Main panel
# ──────────────────────────────────────────────
col_left, col_right = st.columns([3, 2], gap="large")

with col_left:
    # ── Results ──
    if predict_btn or True:   # show default on load too
        result = predict_effort(
            loc=loc,
            complexity=complexity,
            experience=experience,
            team_size=team_size,
            language=language,
            tools=tools,
        )

        effort_hours = result["effort_hours"]
        effort_days  = result["effort_days"]
        cost_usd     = effort_hours * hourly_rate

        st.markdown('<div class="section-header">📊 Prediction Results</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Effort</div>
                <div class="metric-value">{effort_hours:,.0f}</div>
                <div class="metric-sub">person-hours</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Duration</div>
                <div class="metric-value">{effort_days:,.1f}</div>
                <div class="metric-sub">working days (8hr)</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Est. Cost</div>
                <div class="metric-value">${cost_usd:,.0f}</div>
                <div class="metric-sub">at ${hourly_rate}/hr</div>
            </div>""", unsafe_allow_html=True)

        # ── Input summary ──
        st.markdown('<div class="section-header">📋 Input Summary</div>', unsafe_allow_html=True)
        summary_df = pd.DataFrame({
            "Parameter": ["LOC", "Complexity", "Experience", "Team Size", "Language", "Tools"],
            "Value": [
                f"{loc:,}",
                {1:"Low", 2:"Medium", 3:"High"}[complexity],
                f"{experience} years",
                f"{team_size} devs",
                language,
                f"{tools}/5",
            ],
        })
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        # ── Interpretation ──
        st.markdown('<div class="section-header">💡 Interpretation</div>', unsafe_allow_html=True)
        complexity_label = {1:"low", 2:"medium", 3:"high"}[complexity]
        weeks = effort_days / 5
        st.markdown(f"""
        <div class="info-box">
        Based on a project with <b>{loc:,} LOC</b>, <b>{complexity_label} complexity</b>,
        a team of <b>{team_size} developer(s)</b> with <b>{experience} years</b> of experience,
        the model estimates approximately <b>{effort_hours:,.0f} person-hours</b>
        ({weeks:.1f} person-weeks) of development effort.<br><br>
        At an hourly rate of <b>${hourly_rate}/hr</b>, the total estimated project cost is
        <b>${cost_usd:,.0f}</b>. This is a <em>machine-learning–based estimate</em>;
        add 20–30 % buffer for unknowns and scope creep.
        </div>
        """, unsafe_allow_html=True)

with col_right:
    # ── Plots ──
    st.markdown('<div class="section-header">📈 Model Visualisations</div>', unsafe_allow_html=True)

    plot_tabs = st.tabs(["Actual vs Predicted", "Feature Importance", "Model Comparison"])

    with plot_tabs[0]:
        if os.path.exists("plots/actual_vs_predicted.png"):
            st.image("plots/actual_vs_predicted.png", use_container_width=True)
        else:
            st.info("Run training.py to generate plots.")

    with plot_tabs[1]:
        if os.path.exists("plots/feature_importance.png"):
            st.image("plots/feature_importance.png", use_container_width=True)
        else:
            st.info("Run training.py to generate plots.")

    with plot_tabs[2]:
        if os.path.exists("plots/metrics_comparison.png"):
            st.image("plots/metrics_comparison.png", use_container_width=True)
        else:
            st.info("Run training.py to generate plots.")

    # ── Metrics table ──
    if os.path.exists("plots/metrics_summary.csv"):
        st.markdown('<div class="section-header">🏆 Model Metrics</div>', unsafe_allow_html=True)
        metrics_df = pd.read_csv("plots/metrics_summary.csv")
        st.dataframe(
            metrics_df.style.highlight_min(subset=["MAE","RMSE"], color="#1b3a2b")
                            .highlight_max(subset=["R²"],         color="#1b3a2b"),
            use_container_width=True,
            hide_index=True,
        )


# ──────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────
st.divider()
st.markdown(
    "<p style='text-align:center;color:#3a3f5c;font-size:0.8rem;'>"
    "Software Cost & Effort Estimator — Academic ML Project | "
    "Built with scikit-learn & Streamlit"
    "</p>",
    unsafe_allow_html=True,
)

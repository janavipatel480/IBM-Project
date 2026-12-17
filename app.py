"""Streamlit Dashboard for the Student Performance Prediction System."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from train_model import train_and_select_model
from utils.preprocessing import (
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    METRICS_PATH,
    MODEL_PATH,
    categorize_performance,
    clamp_score,
    get_category_style,
    load_and_clean_dataset,
)
from utils.recommendations import generate_improvement_suggestions
from utils.visualizations import (
    plot_category_breakdown,
    plot_correlation_heatmap,
    plot_feature_vs_score,
    plot_model_comparison,
    plot_participation_boxplot,
    plot_score_distribution,
)

st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.hero-box {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0369a1 100%);
    color: #ffffff;
    padding: 1.75rem 2rem;
    border-radius: 14px;
    margin-bottom: 1.25rem;
}
.hero-box h1 {
    margin: 0 0 0.4rem 0;
    font-size: 1.95rem;
    color: #ffffff;
}
.hero-box p {
    margin: 0;
    color: #e2e8f0;
    font-size: 1.02rem;
}
.info-card {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    height: 100%;
}
.score-card {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 14px;
    padding: 1.35rem 1.5rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
}
.category-pill {
    display: inline-block;
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.95rem;
    margin-top: 0.35rem;
}
.tip-card {
    border-left: 5px solid #2563eb;
    background: #f8fafc;
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.65rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data
def cached_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and cache the cleaned dataset and cleaning report."""
    return load_and_clean_dataset()


@st.cache_resource
def cached_model(model_mtime: float) -> Any:
    """Load the saved Joblib ML pipeline; key by mtime so retrains reload cleanly."""
    _ = model_mtime
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict[str, Any] | None:
    """Read saved test evaluation metrics JSON if present."""
    if not METRICS_PATH.exists():
        return None
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_artifacts_ready() -> tuple[Any, dict[str, Any]]:
    """Ensure the trained model and metrics exist, offering one-click training if missing."""
    if MODEL_PATH.exists() and METRICS_PATH.exists():
        model = cached_model(MODEL_PATH.stat().st_mtime)
        metrics = load_metrics()
        if metrics is not None:
            return model, metrics

    st.warning("Trained model artifacts were not found in `models/`. Train the models to continue.")
    if st.button("Train Models Now", type="primary"):
        with st.spinner("Cleaning data, training Linear Regression & Random Forest, and evaluating..."):
            metrics = train_and_select_model()
        cached_model.clear()
        st.success(f"Training complete! Selected model: {metrics['selected_model']}")
        st.rerun()
    st.stop()


def render_home_page(df: pd.DataFrame, cleaning_report: dict[str, Any], metrics: dict[str, Any]) -> None:
    """Render project introduction, methodology, and dataset transparency details."""
    st.markdown(
        """
        <div class="hero-box">
            <h1>🎓 Student Performance Prediction System</h1>
            <p>End-to-end Machine Learning web application that predicts final exam scores from academic & lifestyle habits and provides actionable improvement advice.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dataset_name = Path(cleaning_report["dataset_path"]).name
    st.info(
        f"**Dataset Transparency Notice:** This system is currently trained on **`{dataset_name}`** "
        f"({cleaning_report['cleaned_rows']} sample student records; observed final exam scores range from "
        f"**{metrics['dataset_summary']['target_min']:.1f}** to **{metrics['dataset_summary']['target_max']:.1f}**). "
        "It is treated strictly as a sample dataset rather than real-world institutional records."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset Records", f"{cleaning_report['cleaned_rows']}")
    col2.metric("Input Features", f"{len(FEATURE_COLUMNS)}")
    col3.metric("Selected Model", metrics["selected_model"].replace(" Regressor", ""))
    best_r2 = metrics["models"][metrics["selected_model"]]["R2"]
    col4.metric("Test R² Score", f"{best_r2:.4f}")

    st.subheader("How the System Works")
    step_cols = st.columns(4)
    steps = [
        ("1. Data Cleaning", "Validates schema, removes duplicate records, handles missing values via median imputation, and enforces valid domain bounds."),
        ("2. Leakage Prevention", "Excludes `student_id` (identifier) and `performance_category` (derived from the target score) before train/test splitting."),
        ("3. Model Comparison", "Trains Linear Regression and Random Forest Regressor on an 80/20 split and selects the best model using MAE, MSE, RMSE, and R²."),
        ("4. Live Prediction & Tips", "Predicts a student's score out of 100, maps it to a performance tier, and generates personalized study/lifestyle advice."),
    ]
    for col, (title, desc) in zip(step_cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="info-card">
                    <h4 style="margin-top:0;">{title}</h4>
                    <p style="margin-bottom:0; color:#334155; font-size:0.93rem;">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("Feature & Leakage Policy")
    left, right = st.columns(2)
    with left:
        st.markdown("**Included Predictor Features (7)**")
        feature_rows = [
            {
                "Feature": FEATURE_LABELS[col],
                "Observed Min": round(float(df[col].min()), 2),
                "Observed Max": round(float(df[col].max()), 2),
                "Mean": round(float(df[col].mean()), 2),
            }
            for col in FEATURE_COLUMNS
        ]
        st.dataframe(pd.DataFrame(feature_rows), width="stretch", hide_index=True)

    with right:
        st.markdown("**Excluded Columns & Score Categories**")
        st.markdown(
            """
            - **`student_id`**: Unique student identifier; carries no generalizable predictive signal.
            - **`performance_category`**: Derived directly from `final_exam_score`; including it would cause target/data leakage.

            **Performance Category Scale (0–100):**
            - **Excellent:** `80.0 – 100.0`
            - **Good:** `60.0 – 79.9`
            - **Average:** `40.0 – 59.9` *(matches dataset cutoff at 40.0)*
            - **Needs Improvement:** `< 40.0`
            """
        )


def render_prediction_page(model: Any, df: pd.DataFrame, metrics: dict[str, Any]) -> None:
    """Render the student input form, score prediction, category, and improvement tips."""
    st.title("🎯 Predict Final Exam Score")
    st.write(
        "Enter a student's academic and lifestyle metrics below, then click "
        "**Predict Final Exam Score** to estimate their final score and generate tailored suggestions."
    )

    with st.form("student_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            study_hours = st.number_input(
                "Study Hours per Day",
                min_value=0.0,
                max_value=14.0,
                value=3.5,
                step=0.1,
                help="Average focused study hours per day.",
            )
            attendance = st.slider(
                "Attendance Percentage (%)",
                min_value=0,
                max_value=100,
                value=85,
                step=1,
            )
            sleep_hours = st.number_input(
                "Sleep Hours per Day",
                min_value=3.0,
                max_value=12.0,
                value=7.0,
                step=0.1,
            )

        with c2:
            prev_marks = st.number_input(
                "Previous Exam Marks (%)",
                min_value=0.0,
                max_value=100.0,
                value=70.0,
                step=0.5,
            )
            assignments = st.slider(
                "Assignment Completion (%)",
                min_value=0,
                max_value=100,
                value=80,
                step=1,
            )

        with c3:
            participation = st.select_slider(
                "Class Participation Level (1 = Low, 5 = High)",
                options=[1, 2, 3, 4, 5],
                value=3,
            )
            extracurricular = st.number_input(
                "Extracurricular Hours per Week",
                min_value=0.0,
                max_value=30.0,
                value=3.0,
                step=0.5,
            )

        submitted = st.form_submit_button("Predict Final Exam Score", type="primary", width="stretch")

    if submitted:
        student_input = {
            "study_hours_per_day": float(study_hours),
            "attendance_percentage": float(attendance),
            "previous_exam_marks": float(prev_marks),
            "assignment_completion_percentage": float(assignments),
            "sleep_hours_per_day": float(sleep_hours),
            "class_participation_level": int(participation),
            "extracurricular_hours_per_week": float(extracurricular),
        }
        input_df = pd.DataFrame([student_input])[FEATURE_COLUMNS]
        raw_prediction = float(model.predict(input_df)[0])
        predicted_score = clamp_score(raw_prediction)
        category = categorize_performance(predicted_score)
        style = get_category_style(category)

        st.divider()
        res_col1, res_col2 = st.columns([1.15, 1.85])

        with res_col1:
            st.markdown(
                f"""
                <div class="score-card">
                    <div style="font-size:0.9rem; color:#475569; font-weight:600;">PREDICTED FINAL EXAM SCORE</div>
                    <div style="font-size:2.7rem; font-weight:800; color:#0f172a; line-height:1.15; margin:0.25rem 0;">
                        {predicted_score:.1f} <span style="font-size:1.25rem; color:#64748b;">/ 100</span>
                    </div>
                    <span class="category-pill" style="color:{style['color']}; background:{style['bg']}; border:1px solid {style['border']};">
                        {category}
                    </span>
                    <p style="margin-top:0.75rem; margin-bottom:0; color:#334155; font-size:0.93rem;">
                        {style['summary']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(int(round(predicted_score)))
            st.caption(f"Predicted using **{metrics['selected_model']}**.")

            obs_max = float(df["final_exam_score"].max())
            if predicted_score > obs_max or study_hours > float(df["study_hours_per_day"].max()):
                st.caption(
                    f"Note: Inputs extend beyond the sample dataset's observed ceiling (max score in CSV: {obs_max:.1f})."
                )

        with res_col2:
            st.subheader("Personalized Suggestions to Improve Performance")
            suggestions = generate_improvement_suggestions(student_input, predicted_score)
            priority_colors = {
                "High": "#dc2626",
                "Medium": "#d97706",
                "Low": "#16a34a",
            }
            for item in suggestions:
                border_color = priority_colors.get(item["priority"], "#2563eb")
                st.markdown(
                    f"""
                    <div class="tip-card" style="border-left-color:{border_color};">
                        <div style="font-weight:700; color:#0f172a;">
                            [{item['priority']} Priority] {item['area']}
                            <span style="font-weight:500; color:#475569;">({item['current_value']})</span>
                        </div>
                        <div style="color:#334155; font-size:0.94rem; margin-top:0.2rem;">
                            {item['advice']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_dataset_page(df: pd.DataFrame, cleaning_report: dict[str, Any]) -> None:
    """Render dataset summary, cleaning metrics, and Matplotlib/Seaborn charts."""
    st.title("📊 Dataset Overview & Visual Analytics")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Clean Records", f"{cleaning_report['cleaned_rows']}")
    k2.metric("Duplicates Removed", f"{cleaning_report['exact_duplicates_removed'] + cleaning_report['id_duplicates_removed']}")
    k3.metric("Mean Final Score", f"{df['final_exam_score'].mean():.2f}")
    k4.metric("Score Range", f"{df['final_exam_score'].min():.1f} – {df['final_exam_score'].max():.1f}")

    tab_charts, tab_data = st.tabs(["Performance Charts", "Dataset Preview & Statistics"])

    with tab_charts:
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            fig = plot_score_distribution(df)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        with r1c2:
            fig = plot_category_breakdown(df)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            selected_feature = st.selectbox(
                "Explore Feature Relationship with Final Exam Score",
                options=[col for col in FEATURE_COLUMNS if col != "class_participation_level"],
                format_func=lambda col: FEATURE_LABELS[col],
            )
            fig = plot_feature_vs_score(df, selected_feature)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        with r2c2:
            st.write("")
            st.write("")
            fig = plot_participation_boxplot(df)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        st.subheader("Correlation Heatmap")
        fig = plot_correlation_heatmap(df)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with tab_data:
        st.subheader("Sample Records (First 25 Rows)")
        st.dataframe(df.head(25), width="stretch")

        st.subheader("Descriptive Statistics")
        st.dataframe(df[[*FEATURE_COLUMNS, "final_exam_score"]].describe().T.round(2), width="stretch")


def render_model_comparison_page(metrics: dict[str, Any]) -> None:
    """Render real test-set comparison metrics, charts, and feature importance."""
    st.title("⚖️ Machine Learning Model Comparison")

    selected = metrics["selected_model"]
    summary = metrics["dataset_summary"]
    st.success(
        f"**Selected Best Model:** {selected}  |  "
        f"**Criterion:** {metrics['selection_criterion']}  |  "
        f"**Test Split:** {summary['test_rows']} rows ({int(summary['test_size'] * 100)}% held-out test set)"
    )

    rows = []
    for name, m in metrics["models"].items():
        rows.append(
            {
                "Model": name,
                "MAE": m["MAE"],
                "MSE": m["MSE"],
                "RMSE": m["RMSE"],
                "R² Score": m["R2"],
                "Status": "Selected ✅" if name == selected else "Evaluated",
            }
        )
    comparison_df = pd.DataFrame(rows)
    st.subheader("Held-Out Test Set Metrics")
    st.dataframe(comparison_df, width="stretch", hide_index=True)

    st.subheader("Visual Metric Comparison")
    fig = plot_model_comparison(metrics["models"])
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.subheader("Feature Influence (Normalized Importance / Coefficient Magnitude)")
    imp_cols = st.columns(len(metrics["models"]))
    for col, (model_name, model_data) in zip(imp_cols, metrics["models"].items()):
        with col:
            st.markdown(f"**{model_name}**")
            imp_dict = model_data.get("feature_importance", {})
            imp_df = pd.DataFrame(
                [
                    {
                        "Feature": FEATURE_LABELS.get(feat, feat),
                        "Relative Share (%)": round(weight * 100, 1),
                    }
                    for feat, weight in imp_dict.items()
                ]
            )
            st.dataframe(imp_df, width="stretch", hide_index=True)

    with st.expander("Training Configuration & Leakage Safeguards"):
        st.json(
            {
                "features_used": metrics["features_used"],
                "excluded_leakage_columns": metrics["excluded_leakage_columns"],
                "train_rows": summary["train_rows"],
                "test_rows": summary["test_rows"],
                "random_state": summary["random_state"],
                "trained_at_utc": metrics["trained_at_utc"],
            }
        )


def main() -> None:
    """Main Streamlit application entry point."""
    try:
        df, cleaning_report = cached_dataset()
    except Exception as exc:
        st.error(f"Failed to load dataset: {exc}")
        st.stop()

    model, metrics = ensure_artifacts_ready()

    with st.sidebar:
        st.markdown("## 🎓 Navigation")
        page = st.radio(
            "Select Section",
            [
                "🏠 Home & Overview",
                "🎯 Predict Final Score",
                "📊 Dataset & Visuals",
                "⚖️ Model Comparison",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("**Project Details**")
        st.caption(f"Dataset: `{Path(cleaning_report['dataset_path']).name}`")
        st.caption(f"Rows: `{cleaning_report['cleaned_rows']}`")
        st.caption(f"Active Model: `{metrics['selected_model']}`")
        st.caption("Leakage Guard: `student_id` & `performance_category` excluded")

    if page == "🏠 Home & Overview":
        render_home_page(df, cleaning_report, metrics)
    elif page == "🎯 Predict Final Score":
        render_prediction_page(model, df, metrics)
    elif page == "📊 Dataset & Visuals":
        render_dataset_page(df, cleaning_report)
    elif page == "⚖️ Model Comparison":
        render_model_comparison_page(metrics)


if __name__ == "__main__":
    main()

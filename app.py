from __future__ import annotations

import math
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from fpdf import FPDF
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from student_performance_analyzer import download_dataset, ensure_output_dirs, generate_insights, load_and_prepare


st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="🎓",
    layout="wide",
)


@st.cache_data
def load_default_data() -> pd.DataFrame:
    base_dir = Path(__file__).resolve().parent
    data_dir, _ = ensure_output_dirs(base_dir)
    dataset_path = download_dataset(data_dir)
    return load_and_prepare(dataset_path)


def normalize_student_df(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized.columns = [c.strip().lower().replace(" ", "_") for c in normalized.columns]

    required = {"math_score", "reading_score", "writing_score"}
    if not required.issubset(set(normalized.columns)):
        raise ValueError("CSV must include columns: math score, reading score, writing score.")

    normalized["average_score"] = normalized[["math_score", "reading_score", "writing_score"]].mean(axis=1)
    if "pass_fail" not in normalized.columns:
        normalized["pass_fail"] = (normalized["average_score"] >= 40).astype(int)
    return normalized


def make_pdf(df: pd.DataFrame, insights_text: list[str]) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Student Performance Insights Report", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Filtered student records: {len(df)}", ln=True)
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Key Metrics", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Average Score: {df['average_score'].mean():.2f}", ln=True)
    pdf.cell(0, 8, f"Top Quartile Cutoff: {df['average_score'].quantile(0.75):.2f}", ln=True)
    pdf.cell(0, 8, f"Reading-Writing Correlation: {df['reading_score'].corr(df['writing_score']):.2f}", ln=True)
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Insights", ln=True)
    pdf.set_font("Helvetica", "", 11)
    for point in insights_text:
        pdf.multi_cell(0, 7, f"- {point}")

    output = BytesIO()
    output.write(pdf.output(dest="S").encode("latin-1"))
    return output.getvalue()


def make_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def cohens_d(group_a: pd.Series, group_b: pd.Series) -> float:
    n1, n2 = len(group_a), len(group_b)
    if n1 < 2 or n2 < 2:
        return 0.0

    var1 = group_a.var(ddof=1)
    var2 = group_b.var(ddof=1)
    pooled_var = (((n1 - 1) * var1) + ((n2 - 1) * var2)) / (n1 + n2 - 2)
    if pooled_var <= 0:
        return 0.0
    return (group_a.mean() - group_b.mean()) / math.sqrt(pooled_var)


def effect_size_label(value: float) -> str:
    abs_value = abs(value)
    if abs_value < 0.2:
        return "negligible"
    if abs_value < 0.5:
        return "small"
    if abs_value < 0.8:
        return "medium"
    return "large"


def build_auto_insights(filtered: pd.DataFrame) -> list[str]:
    insights: list[str] = []

    if "test_preparation_course" in filtered.columns:
        prep_means = filtered.groupby("test_preparation_course")["average_score"].mean()
        if len(prep_means) >= 2 and "completed" in prep_means.index:
            non_completed_mean = prep_means.drop(index="completed", errors="ignore").mean()
            delta = prep_means["completed"] - non_completed_mean
            direction = "higher" if delta >= 0 else "lower"
            insights.append(
                f"Students completing test preparation scored {direction} by {abs(delta):.2f} average points."
            )

    if "gender" in filtered.columns:
        female = filtered[filtered["gender"].str.lower() == "female"]
        male = filtered[filtered["gender"].str.lower() == "male"]
        if not female.empty and not male.empty:
            rw_female = female[["reading_score", "writing_score"]].mean().mean()
            rw_male = male[["reading_score", "writing_score"]].mean().mean()
            gap = rw_female - rw_male
            direction = "better" if gap >= 0 else "lower"
            insights.append(
                f"Female students performed {direction} in reading/writing by {abs(gap):.2f} points."
            )

    if "attendance" in filtered.columns:
        attendance_corr = filtered["attendance"].corr(filtered["average_score"])
        insights.append(
            f"Attendance has correlation {attendance_corr:.2f} with average score, indicating attendance impact."
        )
    elif "test_preparation_course" in filtered.columns:
        # Proxy signal when attendance isn't present in the source dataset.
        prep_means = filtered.groupby("test_preparation_course")["average_score"].mean()
        if len(prep_means) >= 2 and "completed" in prep_means.index:
            proxy_delta = prep_means["completed"] - prep_means.drop(index="completed", errors="ignore").mean()
            insights.append(
                f"Engagement proxy: students completing preparation score {abs(proxy_delta):.2f} points "
                "higher, suggesting attendance/engagement positively impacts outcomes."
            )

    return insights


def train_models(df: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    feature_candidates = ["gender", "race/ethnicity", "parental_level_of_education", "lunch", "test_preparation_course"]
    feature_columns = [c for c in feature_candidates if c in df.columns]
    if not feature_columns:
        raise ValueError("Not enough categorical columns to train prediction models.")

    X = df[feature_columns]
    num_features: list[str] = []
    cat_features = feature_columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_features),
            ("cat", Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_features),
        ],
        remainder="drop",
    )

    # Score prediction (regression)
    y_reg = df["average_score"]
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    reg_model = Pipeline(steps=[("prep", preprocessor), ("model", LinearRegression())])
    reg_model.fit(X_train_reg, y_train_reg)
    y_pred_reg = reg_model.predict(X_test_reg)
    reg_metrics = {
        "r2": r2_score(y_test_reg, y_pred_reg),
        "mae": mean_absolute_error(y_test_reg, y_pred_reg),
    }

    # Pass/fail prediction (classification)
    y_cls = df["pass_fail"]
    X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
        X, y_cls, test_size=0.2, random_state=42, stratify=y_cls
    )
    cls_model = Pipeline(steps=[("prep", preprocessor), ("model", RandomForestClassifier(n_estimators=200, random_state=42))])
    cls_model.fit(X_train_cls, y_train_cls)
    y_pred_cls = cls_model.predict(X_test_cls)
    cls_metrics = {"accuracy": accuracy_score(y_test_cls, y_pred_cls)}
    return reg_metrics, cls_metrics


def main() -> None:
    st.markdown(
        """
        <style>
            [data-testid="stSidebar"] {min-width: 270px; max-width: 270px;}
            .block-container {padding-top: 1.1rem; padding-bottom: 1rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🎓 Student Performance Analyzer Dashboard")
    st.caption("Interactive analysis with filters, visual trends, and downloadable insights.")

    uploaded = st.file_uploader("Upload your student performance CSV", type=["csv"])
    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
    else:
        raw_df = load_default_data()

    try:
        df = normalize_student_df(raw_df)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load dataset: {exc}")
        return

    st.sidebar.header("Filters")
    genders = st.sidebar.multiselect("Gender", sorted(df["gender"].dropna().unique()), default=sorted(df["gender"].dropna().unique()))
    prep_status = st.sidebar.multiselect("Test Preparation", sorted(df["test_preparation_course"].dropna().unique()), default=sorted(df["test_preparation_course"].dropna().unique()))
    lunch_types = st.sidebar.multiselect("Lunch Type", sorted(df["lunch"].dropna().unique()), default=sorted(df["lunch"].dropna().unique()))
    min_avg, max_avg = st.sidebar.slider(
        "Average Score Range",
        min_value=0.0,
        max_value=100.0,
        value=(0.0, 100.0),
        step=1.0,
    )

    filtered = df[
        (df["gender"].isin(genders))
        & (df["test_preparation_course"].isin(prep_status))
        & (df["lunch"].isin(lunch_types))
        & (df["average_score"] >= min_avg)
        & (df["average_score"] <= max_avg)
    ].copy()

    if filtered.empty:
        st.warning("No students match the selected filters. Please broaden your filters.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", f"{len(filtered)}")
    c2.metric("Avg Score", f"{filtered['average_score'].mean():.2f}")
    c3.metric("Top Quartile Cutoff", f"{filtered['average_score'].quantile(0.75):.2f}")
    c4.metric("Reading-Writing Corr", f"{filtered['reading_score'].corr(filtered['writing_score']):.2f}")

    tab_dashboard, tab_comparison, tab_insights, tab_predictions = st.tabs(
        ["Dashboard", "Comparison", "Insights", "Predictions"]
    )

    with tab_dashboard:
        st.markdown("### Visual Analytics")
        left, right = st.columns(2)

        fig_dist = px.histogram(filtered, x="average_score", nbins=24, title="Average Score Distribution", color_discrete_sequence=["#2563eb"])
        fig_dist.update_layout(bargap=0.05, height=360)
        left.plotly_chart(fig_dist, use_container_width=True)

        prep_avg = (
            filtered.groupby("test_preparation_course")[["math_score", "reading_score", "writing_score"]]
            .mean()
            .reset_index()
            .melt(id_vars="test_preparation_course", var_name="subject", value_name="score")
        )
        fig_prep = px.bar(prep_avg, x="subject", y="score", color="test_preparation_course", barmode="group", title="Subject Scores by Test Preparation")
        fig_prep.update_layout(height=360)
        right.plotly_chart(fig_prep, use_container_width=True)

        row2_left, row2_right = st.columns(2)
        fig_scatter = px.scatter(
            filtered,
            x="reading_score",
            y="writing_score",
            color="test_preparation_course",
            symbol="gender",
            title="Reading vs Writing",
            hover_data=["math_score", "average_score", "lunch"],
        )
        fig_scatter.update_layout(height=360)
        row2_left.plotly_chart(fig_scatter, use_container_width=True)

        fig_box = px.box(
            filtered,
            x="gender",
            y="average_score",
            color="gender",
            title="Box Plot: Average Score by Gender",
        )
        fig_box.update_layout(height=360)
        row2_right.plotly_chart(fig_box, use_container_width=True)

        row3_left, row3_right = st.columns(2)
        corr = filtered[["math_score", "reading_score", "writing_score", "average_score"]].corr()
        fig_heat = px.imshow(corr, text_auto=".2f", title="Correlation Heatmap", color_continuous_scale="Blues")
        fig_heat.update_layout(height=360)
        row3_left.plotly_chart(fig_heat, use_container_width=True)

        fig_matrix = px.scatter_matrix(
            filtered,
            dimensions=["math_score", "reading_score", "writing_score", "average_score"],
            color="test_preparation_course",
            title="Pairplot-style Scatter Matrix",
        )
        fig_matrix.update_layout(height=360)
        row3_right.plotly_chart(fig_matrix, use_container_width=True)

    with tab_comparison:
        st.markdown("### Comparison Mode")
        comparison_dimension = st.selectbox(
            "Compare by",
            options=["gender", "test_preparation_course", "lunch", "race/ethnicity"],
            index=0,
        )
        group_options = sorted(filtered[comparison_dimension].dropna().unique().tolist())

        if len(group_options) >= 2:
            comp_col1, comp_col2 = st.columns(2)
            group_a = comp_col1.selectbox("Group A", options=group_options, index=0)
            default_b_index = 1 if len(group_options) > 1 else 0
            group_b = comp_col2.selectbox("Group B", options=group_options, index=default_b_index)

            if group_a == group_b:
                st.info("Select two different groups to compare.")
            else:
                data_a = filtered[filtered[comparison_dimension] == group_a]
                data_b = filtered[filtered[comparison_dimension] == group_b]

                avg_a = data_a["average_score"].mean()
                avg_b = data_b["average_score"].mean()
                gap = avg_a - avg_b
                effect_size = cohens_d(data_a["average_score"], data_b["average_score"])

                k1, k2, k3, k4 = st.columns(4)
                k1.metric(f"{group_a} Students", f"{len(data_a)}")
                k2.metric(f"{group_b} Students", f"{len(data_b)}")
                k3.metric("Average Score Gap (A - B)", f"{gap:.2f}")
                k4.metric("Effect Size (Cohen's d)", f"{effect_size:.2f}")

                compare_subject = pd.DataFrame(
                    {
                        "subject": ["math_score", "reading_score", "writing_score"],
                        group_a: [
                            data_a["math_score"].mean(),
                            data_a["reading_score"].mean(),
                            data_a["writing_score"].mean(),
                        ],
                        group_b: [
                            data_b["math_score"].mean(),
                            data_b["reading_score"].mean(),
                            data_b["writing_score"].mean(),
                        ],
                    }
                ).melt(id_vars="subject", var_name="group", value_name="score")

                fig_compare = px.bar(
                    compare_subject,
                    x="subject",
                    y="score",
                    color="group",
                    barmode="group",
                    title=f"Subject-wise Comparison: {group_a} vs {group_b}",
                )
                fig_compare.update_layout(height=420)
                st.plotly_chart(fig_compare, use_container_width=True)

                st.markdown("### Key Findings Auto-Writeup")
                direction = "higher" if gap > 0 else "lower"
                gap_abs = abs(gap)
                top_subject_row = (
                    compare_subject.pivot(index="subject", columns="group", values="score")
                    .assign(diff=lambda t: t[group_a] - t[group_b])
                    .reset_index()
                )
                top_subject_row["abs_diff"] = top_subject_row["diff"].abs()
                strongest = top_subject_row.sort_values("abs_diff", ascending=False).iloc[0]
                strongest_subject = strongest["subject"].replace("_score", "").title()
                strongest_gap = strongest["diff"]
                stronger_group = group_a if strongest_gap > 0 else group_b
                effect_label = effect_size_label(effect_size)

                st.markdown(
                    f"- **Overall:** `{group_a}` performs {direction} than `{group_b}` by **{gap_abs:.2f}** average points."
                )
                st.markdown(
                    f"- **Effect magnitude:** Cohen's d is **{effect_size:.2f}**, indicating a **{effect_label}** practical difference."
                )
                st.markdown(
                    f"- **Strongest subject gap:** **{strongest_subject}** shows the largest separation, where `{stronger_group}` leads by **{abs(strongest_gap):.2f}** points."
                )
                st.markdown(
                    "- **Action hint:** Focus intervention on the widest-gap subject and monitor whether the gap narrows after targeted support."
                )
        else:
            st.info("Not enough categories available in current filtered data to compare groups.")

    with tab_insights:
        st.markdown("### Smart Insights")
        auto_insights = build_auto_insights(filtered)
        for item in auto_insights:
            st.markdown(f"- {item}")

        base_insights = generate_insights(filtered)
        insight_strings = [f"{ins.title}: {ins.detail}" for ins in base_insights]
        for item in insight_strings:
            st.markdown(f"- {item}")

        st.markdown("### Export")
        pdf_bytes = make_pdf(filtered, auto_insights + insight_strings)
        st.download_button(
            label="Download Insights PDF",
            data=pdf_bytes,
            file_name="student_performance_insights.pdf",
            mime="application/pdf",
        )
        st.download_button(
            label="Download Filtered Data CSV",
            data=make_csv_bytes(filtered),
            file_name="filtered_student_performance.csv",
            mime="text/csv",
        )
        st.dataframe(filtered, use_container_width=True, height=330)

    with tab_predictions:
        st.markdown("### ML Predictions")
        st.caption("Includes pass/fail prediction and average score prediction.")
        try:
            reg_metrics, cls_metrics = train_models(filtered)
            m1, m2, m3 = st.columns(3)
            m1.metric("Linear Regression R²", f"{reg_metrics['r2']:.3f}")
            m2.metric("Regression MAE", f"{reg_metrics['mae']:.2f}")
            m3.metric("Random Forest Accuracy", f"{cls_metrics['accuracy']:.3f}")
            st.success("Models trained successfully on the currently filtered dataset.")
        except Exception as exc:  # noqa: BLE001
            st.warning(
                f"Could not train models on current filtered data: {exc}. "
                "Try broader filters or upload a richer dataset."
            )

    st.markdown("---")
    st.caption("Built with Python, Pandas, Plotly, Scikit-learn, and Streamlit.")


if __name__ == "__main__":
    main()

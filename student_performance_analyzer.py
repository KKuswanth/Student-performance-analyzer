from __future__ import annotations

import io
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns


DATASET_CANDIDATE_URLS = [
    "https://raw.githubusercontent.com/rashida048/Datasets/master/StudentsPerformance.csv",
    "https://raw.githubusercontent.com/YBI-Foundation/Dataset/main/Students%20Performance.csv",
]


@dataclass
class Insight:
    title: str
    detail: str


def ensure_output_dirs(base_dir: Path) -> tuple[Path, Path]:
    data_dir = base_dir / "data"
    output_dir = base_dir / "output"
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, output_dir


def download_dataset(data_dir: Path) -> Path:
    dataset_path = data_dir / "students_performance.csv"
    expected_cols = {"math score", "reading score", "writing score"}

    if dataset_path.exists():
        try:
            existing_df = pd.read_csv(dataset_path)
            if expected_cols.issubset(set(existing_df.columns)):
                return dataset_path
            print("Existing dataset is not valid for performance analysis. Re-downloading...")
        except Exception:  # noqa: BLE001
            print("Existing dataset is unreadable. Re-downloading...")

    for url in DATASET_CANDIDATE_URLS:
        try:
            response = requests.get(url, timeout=20)
            response.raise_for_status()
            candidate_df = pd.read_csv(io.StringIO(response.text))
            if not expected_cols.issubset(set(candidate_df.columns)):
                raise ValueError("CSV does not match expected student performance schema.")
            dataset_path.write_text(response.text, encoding="utf-8")
            print(f"Dataset downloaded from: {url}")
            return dataset_path
        except Exception as exc:  # noqa: BLE001
            print(f"Skipping URL due to error: {url} ({exc})")
            continue

    raise RuntimeError("Unable to download a valid student performance dataset from known URLs.")


def load_and_prepare(dataset_path: Path) -> pd.DataFrame:
    df = pd.read_csv(dataset_path)

    expected_cols = {"math score", "reading score", "writing score"}
    if not expected_cols.issubset(set(df.columns)):
        raise ValueError(
            "Dataset format mismatch. Expected columns: math score, reading score, writing score."
        )

    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df["average_score"] = df[["math_score", "reading_score", "writing_score"]].mean(axis=1)
    return df


def create_visualizations(df: pd.DataFrame, output_dir: Path) -> List[Path]:
    sns.set_theme(style="whitegrid", context="talk")
    chart_paths: List[Path] = []

    # 1) Distribution of average scores
    plt.figure(figsize=(11, 6))
    sns.histplot(df["average_score"], bins=20, kde=True, color="#2563eb")
    plt.title("Distribution of Student Average Scores")
    plt.xlabel("Average Score")
    plt.ylabel("Number of Students")
    p1 = output_dir / "avg_score_distribution.png"
    plt.tight_layout()
    plt.savefig(p1, dpi=150)
    plt.close()
    chart_paths.append(p1)

    # 2) Subject comparison by test preparation course
    plt.figure(figsize=(11, 6))
    prep_avg = (
        df.groupby("test_preparation_course")[["math_score", "reading_score", "writing_score"]]
        .mean()
        .reset_index()
        .melt(id_vars="test_preparation_course", var_name="subject", value_name="score")
    )
    sns.barplot(data=prep_avg, x="subject", y="score", hue="test_preparation_course", palette="viridis")
    plt.title("Average Subject Scores by Test Preparation Course")
    plt.xlabel("Subject")
    plt.ylabel("Average Score")
    plt.legend(title="Test Preparation")
    p2 = output_dir / "subject_scores_by_prep.png"
    plt.tight_layout()
    plt.savefig(p2, dpi=150)
    plt.close()
    chart_paths.append(p2)

    # 3) Scatter plot of reading vs writing
    plt.figure(figsize=(11, 6))
    sns.scatterplot(
        data=df,
        x="reading_score",
        y="writing_score",
        hue="test_preparation_course",
        style="gender",
        alpha=0.75,
        palette="Set2",
    )
    plt.title("Reading vs Writing Scores")
    plt.xlabel("Reading Score")
    plt.ylabel("Writing Score")
    p3 = output_dir / "reading_vs_writing.png"
    plt.tight_layout()
    plt.savefig(p3, dpi=150)
    plt.close()
    chart_paths.append(p3)

    # 4) Correlation heatmap
    plt.figure(figsize=(8, 6))
    corr = df[["math_score", "reading_score", "writing_score", "average_score"]].corr()
    sns.heatmap(corr, annot=True, cmap="Blues", fmt=".2f")
    plt.title("Score Correlation Heatmap")
    p4 = output_dir / "score_correlation_heatmap.png"
    plt.tight_layout()
    plt.savefig(p4, dpi=150)
    plt.close()
    chart_paths.append(p4)

    return chart_paths


def generate_insights(df: pd.DataFrame) -> List[Insight]:
    overall_avg = df["average_score"].mean()
    top_quartile_cutoff = df["average_score"].quantile(0.75)
    prep_delta = (
        df.groupby("test_preparation_course")["average_score"].mean().sort_values(ascending=False)
    )
    correlation_rw = df["reading_score"].corr(df["writing_score"])
    gender_gap = (
        df.groupby("gender")["average_score"].mean().sort_values(ascending=False)
    )

    insights = [
        Insight(
            "Overall Performance",
            f"The average student score across math, reading, and writing is {overall_avg:.2f}.",
        ),
        Insight(
            "High Achiever Threshold",
            f"Students in the top quartile score at least {top_quartile_cutoff:.1f} on average.",
        ),
        Insight(
            "Impact of Test Preparation",
            f"Test preparation shows a score lift of {prep_delta.iloc[0] - prep_delta.iloc[-1]:.2f} "
            f"points on average between best and worst performing groups.",
        ),
        Insight(
            "Reading-Writing Relationship",
            f"Reading and writing scores are strongly correlated (r = {correlation_rw:.2f}), "
            "suggesting shared literacy skills.",
        ),
        Insight(
            "Group Difference Snapshot",
            f"The current dataset shows an average score gap of "
            f"{gender_gap.iloc[0] - gender_gap.iloc[-1]:.2f} points between gender groups.",
        ),
    ]
    return insights


def write_html_report(
    insights: List[Insight], chart_paths: List[Path], output_dir: Path, total_students: int
) -> Path:
    report_path = output_dir / "student_performance_report.html"
    chart_cards = "\n".join(
        f"""
        <div class="card chart-card">
            <h3>{path.stem.replace('_', ' ').title()}</h3>
            <img src="{path.name}" alt="{path.stem}">
        </div>
        """
        for path in chart_paths
    )
    insight_items = "\n".join(
        f"<li><strong>{ins.title}:</strong> {ins.detail}</li>" for ins in insights
    )

    html = f"""
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8"/>
      <meta name="viewport" content="width=device-width, initial-scale=1"/>
      <title>Student Performance Analyzer Report</title>
      <style>
        body {{
          margin: 0;
          font-family: Arial, Helvetica, sans-serif;
          background: linear-gradient(120deg, #f5f7ff, #eef8ff);
          color: #1f2937;
        }}
        .container {{
          max-width: 1200px;
          margin: 0 auto;
          padding: 24px;
        }}
        .hero {{
          background: #111827;
          color: #f9fafb;
          border-radius: 16px;
          padding: 24px;
          box-shadow: 0 10px 25px rgba(0, 0, 0, 0.15);
        }}
        .hero h1 {{
          margin: 0 0 10px 0;
          font-size: 32px;
        }}
        .hero p {{
          margin: 0;
          opacity: 0.9;
        }}
        .grid {{
          display: grid;
          gap: 18px;
          grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
          margin-top: 24px;
        }}
        .card {{
          background: #ffffff;
          border-radius: 14px;
          padding: 18px;
          box-shadow: 0 8px 20px rgba(0, 0, 0, 0.08);
        }}
        .card h2, .card h3 {{
          margin-top: 0;
        }}
        .chart-card img {{
          width: 100%;
          border-radius: 8px;
          border: 1px solid #e5e7eb;
        }}
        ul {{
          padding-left: 18px;
          margin-bottom: 0;
        }}
        li {{
          margin-bottom: 10px;
          line-height: 1.45;
        }}
      </style>
    </head>
    <body>
      <div class="container">
        <section class="hero">
          <h1>Student Performance Data Analyzer</h1>
          <p>Automated analysis report for <strong>{total_students}</strong> students with visual trends and actionable insights.</p>
        </section>

        <section class="grid">
          <div class="card">
            <h2>Key Insights</h2>
            <ul>
              {insight_items}
            </ul>
          </div>
          {chart_cards}
        </section>
      </div>
    </body>
    </html>
    """

    report_path.write_text(textwrap.dedent(html), encoding="utf-8")
    return report_path


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_dir, output_dir = ensure_output_dirs(base_dir)
    dataset_path = download_dataset(data_dir)
    df = load_and_prepare(dataset_path)
    chart_paths = create_visualizations(df, output_dir)
    insights = generate_insights(df)
    report_path = write_html_report(insights, chart_paths, output_dir, total_students=len(df))

    print("\nAnalysis complete.")
    print(f"Dataset: {dataset_path}")
    print(f"Charts: {output_dir}")
    print(f"HTML report: {report_path}")


if __name__ == "__main__":
    main()

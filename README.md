# Student Performance Data Analyzer

This project automatically downloads a student performance CSV dataset, creates visualizations, and generates an attractive HTML report with key insights.

## Features

- Auto-downloads dataset (CSV) into `data/`
- Cleans and enriches data with `average_score`
- Creates multiple charts in `output/`
- Produces a styled HTML report in `output/student_performance_report.html`
- Includes an interactive Streamlit dashboard with filters and PDF export

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python student_performance_analyzer.py
```

## Interactive Dashboard

```bash
streamlit run app.py
```

Dashboard features:
- Sidebar filters (gender, test preparation, lunch type, average score range)
- Interactive charts with hover and zoom
- Dynamic insights based on selected filters
- Download button for PDF insights report
- CSV upload for reusable analysis on new data
- ML prediction tab (Linear Regression + Random Forest)
- Professional tab navigation (Dashboard, Comparison, Insights, Predictions)
- Download filtered data as CSV

## Outputs

- `data/students_performance.csv`
- `output/avg_score_distribution.png`
- `output/subject_scores_by_prep.png`
- `output/reading_vs_writing.png`
- `output/score_correlation_heatmap.png`
- `output/student_performance_report.html`

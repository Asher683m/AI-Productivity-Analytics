# AI-Productivity-Analytics
### Business Analytics Portfolio Project

---

## About This Project

I'm a Business Management student building towards a career in Business Analytics. This project was built independently to demonstrate end-to-end analytical skills — from raw data through to insight communication — using a real, publicly available dataset published in January 2026. The fun fact is that this was made 90%by AI and 10% by me, with a matter of prompts and identifying issuses and letting AI do the work!

The goal was to answer a question that's highly relevant to modern organisations: **what actually drives employee productivity, and what's silently destroying it?**

---

## What I Built

| Deliverable | Description |
|---|---|
| `eda_productivity.py` | Python script for data cleaning, feature engineering, and exploratory analysis — generates 8 static charts |
| `dashboard9.py` | Interactive Plotly Dash dashboard with 8 live charts and 3 interconnected filters |
| `AI_Productivity_Report_v2.docx` | Professional written report covering methodology and key findings |

---

## Dataset

**AI Workplace Productivity Dataset** — Kaggle, January 2026  
4,500 employee records · 6 job roles · 15 variables  
Covers: productivity scores, burnout risk, AI tool usage, meeting hours, focus time, deadline pressure, work-life balance, and more.

> Selected for its recency — one of the most up-to-date publicly available workplace analytics datasets at the time of analysis.

---

## Key Findings

- 🔥 **73.4% of employees** are at High burnout risk — a systemic organisational crisis, not an isolated issue
- 📅 **Meeting hours** is the strongest *negative* driver of productivity (r = −0.45) — more meetings, less output
- 🤖 **AI tool adoption** is the strongest *positive* driver (r = +0.53) — high adopters measurably outperform peers
- 📉 **Managers are the lowest-performing role** (avg score 51.3) despite carrying the highest meeting load (14.9 hrs/week)
- ⚠️ **High deadline pressure** pushes average burnout to 9.97/10 — nearly double the Low pressure group (6.27)

---

## Dashboard Features

- 8 interactive charts: productivity by role, burnout donut, burnout stacked bar, AI scatter, career growth curve, lollipop role comparison, deadline pressure bar, meeting overload scatter
- 3 live filters: Job Role · Experience Range · Burnout Level — every chart updates simultaneously
- Auto Insights panel that rewrites itself based on the active filters
- Apple-style light theme built with SF Pro / Helvetica Neue font stack

**To run locally:**
```bash
pip install dash plotly pandas statsmodels
python dashboard.py
```
Then open `http://127.0.0.1:8050` in your browser.

---

## Tools & Skills Used

`Python` · `Pandas` · `Plotly Dash` · `Matplotlib` · `Seaborn` · `Statsmodels`  
`Exploratory Data Analysis` · `Pearson Correlation` · `Data Cleaning` · `Feature Engineering`  
`Dashboard Design` · `Business Insight Communication` · `HR Analytics`

---

## Files in This Repo

```
├── dashboard.py                    # Interactive Plotly Dash dashboard
├── eda_productivity.py             # EDA and cleaning script
├── ai_productivity_cleaned.csv     # Cleaned dataset
├── AI_Productivity_Report_v2.docx  # Written report
├── plot_01_univariate.png          # Univariate distributions
├── plot_02_productivity_by_role.png
├── plot_03_burnout_by_role.png
├── plot_04_ai_usage_vs_productivity.png
├── plot_05_pressure_vs_burnout.png
├── plot_06_focus_vs_errors.png
├── plot_07_correlation_heatmap.png
├── plot_08_burnout_vs_productivity_box.png
└── README.md
```

---

*Built as part of a self-directed Business Analytics portfolio. Dataset sourced from Kaggle (January 2026).*

# =============================================================================
# AI Workplace Productivity — Exploratory Data Analysis & Cleaning
# Author: [Your Name] | Business Analytics Portfolio Project
# Dataset: AI Workplace Productivity Dataset (Kaggle, 2026)
# =============================================================================

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Style ─────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.dpi": 150,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

ACCENT   = "#4F81C7"
WARN     = "#E05C5C"
OK       = "#5CB85C"
PALETTE  = [ACCENT, "#E8A838", WARN, "#9B59B6", OK, "#1ABC9C"]

# =============================================================================
# 1. LOAD & MERGE
# =============================================================================
print("=" * 60)
print("STEP 1 — Loading & Merging Data")
print("=" * 60)

features = pd.read_csv("ai_productivity_features.csv")
targets  = pd.read_csv("ai_productivity_targets.csv")
df       = features.merge(targets, on="Employee_ID")

print(f"  Features shape : {features.shape}")
print(f"  Targets shape  : {targets.shape}")
print(f"  Merged shape   : {df.shape}")

# =============================================================================
# 2. DATA QUALITY CHECK
# =============================================================================
print("\n" + "=" * 60)
print("STEP 2 — Data Quality Check")
print("=" * 60)

print(f"\n  Duplicate rows : {df.duplicated().sum()}")
print(f"  Missing values :\n{df.isnull().sum()}")
print(f"\n  Data types :\n{df.dtypes}")
print(f"\n  Numeric summary :\n{df.describe().round(2).T}")

# =============================================================================
# 3. CLEANING
# =============================================================================
print("\n" + "=" * 60)
print("STEP 3 — Cleaning")
print("=" * 60)

# Drop ID column — not needed for analysis
df.drop(columns=["Employee_ID"], inplace=True)

# Standardise categorical casing
df["job_role"]              = df["job_role"].str.strip().str.title()
df["deadline_pressure_level"] = df["deadline_pressure_level"].str.strip().str.title()
df["burnout_risk_level"]    = df["burnout_risk_level"].str.strip().str.title()

# Ordered categories for proper chart sorting
df["deadline_pressure_level"] = pd.Categorical(
    df["deadline_pressure_level"], categories=["Low", "Medium", "High"], ordered=True
)
df["burnout_risk_level"] = pd.Categorical(
    df["burnout_risk_level"], categories=["Low", "Medium", "High"], ordered=True
)

# Derived column: productivity tier
def productivity_tier(score):
    if score >= 75:
        return "High"
    elif score >= 50:
        return "Medium"
    else:
        return "Low"

df["productivity_tier"] = df["productivity_score"].apply(productivity_tier)
df["productivity_tier"] = pd.Categorical(
    df["productivity_tier"], categories=["Low", "Medium", "High"], ordered=True
)

print(f"  Cleaned shape  : {df.shape}")
print(f"  Columns        : {df.columns.tolist()}")
print(f"\n  Job roles      : {df['job_role'].value_counts().to_dict()}")
print(f"  Burnout levels : {df['burnout_risk_level'].value_counts().to_dict()}")
print(f"  Prod. tiers    : {df['productivity_tier'].value_counts().to_dict()}")

# Save cleaned file
df.to_csv("ai_productivity_cleaned.csv", index=False)
print("\n  ✓ Cleaned dataset saved → ai_productivity_cleaned.csv")

# =============================================================================
# 4. UNIVARIATE ANALYSIS
# =============================================================================
print("\n" + "=" * 60)
print("STEP 4 — Univariate Analysis")
print("=" * 60)

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Univariate Analysis — Key Numeric Variables", fontsize=15, fontweight="bold", y=1.01)

num_cols = [
    ("productivity_score",          "Productivity Score",         ACCENT),
    ("burnout_risk_score",          "Burnout Risk Score",         WARN),
    ("ai_tool_usage_hours_per_week","AI Tool Usage (hrs/wk)",     "#9B59B6"),
    ("focus_hours_per_day",         "Focus Hours per Day",        OK),
    ("meeting_hours_per_week",      "Meeting Hours per Week",     "#E8A838"),
    ("manual_work_hours_per_week",  "Manual Work Hours per Week", "#1ABC9C"),
]

for ax, (col, label, color) in zip(axes.flat, num_cols):
    ax.hist(df[col], bins=30, color=color, edgecolor="white", alpha=0.85)
    ax.axvline(df[col].mean(), color="black", linestyle="--", linewidth=1.2, label=f"Mean: {df[col].mean():.1f}")
    ax.set_title(label)
    ax.set_xlabel(label)
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("plot_01_univariate.png", bbox_inches="tight")
plt.close()
print("  ✓ Saved → plot_01_univariate.png")

# =============================================================================
# 5. PRODUCTIVITY BY JOB ROLE
# =============================================================================
print("\n" + "=" * 60)
print("STEP 5 — Productivity by Job Role")
print("=" * 60)

role_prod = df.groupby("job_role")["productivity_score"].mean().sort_values()
print(role_prod.round(2))

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(role_prod.index, role_prod.values, color=PALETTE[:len(role_prod)], edgecolor="white")
ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=10, fontweight="bold")
ax.axvline(df["productivity_score"].mean(), color="black", linestyle="--", linewidth=1.2, label=f"Overall avg: {df['productivity_score'].mean():.1f}")
ax.set_xlabel("Average Productivity Score")
ax.set_title("Average Productivity Score by Job Role")
ax.legend()
ax.set_xlim(0, 90)
plt.tight_layout()
plt.savefig("plot_02_productivity_by_role.png", bbox_inches="tight")
plt.close()
print("  ✓ Saved → plot_02_productivity_by_role.png")

# =============================================================================
# 6. BURNOUT RISK BY JOB ROLE
# =============================================================================
print("\n" + "=" * 60)
print("STEP 6 — Burnout Risk by Job Role")
print("=" * 60)

role_burnout = df.groupby("job_role")["burnout_risk_score"].mean().sort_values(ascending=False)
print(role_burnout.round(2))

fig, ax = plt.subplots(figsize=(10, 5))
colors_burnout = [WARN if v > role_burnout.mean() else ACCENT for v in role_burnout.values]
bars = ax.bar(role_burnout.index, role_burnout.values, color=colors_burnout, edgecolor="white")
ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=10, fontweight="bold")
ax.axhline(role_burnout.mean(), color="black", linestyle="--", linewidth=1.2, label=f"Overall avg: {role_burnout.mean():.2f}")
ax.set_ylabel("Average Burnout Risk Score")
ax.set_title("Average Burnout Risk Score by Job Role\n(Red = above average)")
ax.legend()
plt.tight_layout()
plt.savefig("plot_03_burnout_by_role.png", bbox_inches="tight")
plt.close()
print("  ✓ Saved → plot_03_burnout_by_role.png")

# =============================================================================
# 7. AI TOOL USAGE vs PRODUCTIVITY
# =============================================================================
print("\n" + "=" * 60)
print("STEP 7 — AI Tool Usage vs Productivity")
print("=" * 60)

corr_ai = df["ai_tool_usage_hours_per_week"].corr(df["productivity_score"])
print(f"  Correlation (AI usage vs productivity): {corr_ai:.3f}")

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(
    df["ai_tool_usage_hours_per_week"], df["productivity_score"],
    alpha=0.25, color=ACCENT, edgecolors="none", s=18
)
m, b = pd.np.polyfit(df["ai_tool_usage_hours_per_week"], df["productivity_score"], 1) \
    if hasattr(pd, "np") else \
    __import__("numpy").polyfit(df["ai_tool_usage_hours_per_week"], df["productivity_score"], 1)
import numpy as np
x_line = np.linspace(df["ai_tool_usage_hours_per_week"].min(), df["ai_tool_usage_hours_per_week"].max(), 200)
ax.plot(x_line, m * x_line + b, color=WARN, linewidth=2, label=f"Trend (r = {corr_ai:.2f})")
ax.set_xlabel("AI Tool Usage (hours/week)")
ax.set_ylabel("Productivity Score")
ax.set_title("AI Tool Usage vs Productivity Score")
ax.legend()
plt.tight_layout()
plt.savefig("plot_04_ai_usage_vs_productivity.png", bbox_inches="tight")
plt.close()
print("  ✓ Saved → plot_04_ai_usage_vs_productivity.png")

# =============================================================================
# 8. DEADLINE PRESSURE vs BURNOUT
# =============================================================================
print("\n" + "=" * 60)
print("STEP 8 — Deadline Pressure vs Burnout")
print("=" * 60)

pressure_burnout = df.groupby("deadline_pressure_level", observed=True)["burnout_risk_score"].mean()
print(pressure_burnout.round(2))

fig, ax = plt.subplots(figsize=(7, 5))
colors_p = [OK, "#E8A838", WARN]
bars = ax.bar(pressure_burnout.index.astype(str), pressure_burnout.values, color=colors_p, edgecolor="white", width=0.5)
ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=11, fontweight="bold")
ax.set_ylabel("Average Burnout Risk Score")
ax.set_title("Deadline Pressure Level vs Burnout Risk Score")
plt.tight_layout()
plt.savefig("plot_05_pressure_vs_burnout.png", bbox_inches="tight")
plt.close()
print("  ✓ Saved → plot_05_pressure_vs_burnout.png")

# =============================================================================
# 9. FOCUS HOURS vs ERROR RATE
# =============================================================================
print("\n" + "=" * 60)
print("STEP 9 — Focus Hours vs Error Rate")
print("=" * 60)

corr_focus = df["focus_hours_per_day"].corr(df["error_rate_percent"])
print(f"  Correlation (focus hours vs error rate): {corr_focus:.3f}")

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(df["focus_hours_per_day"], df["error_rate_percent"],
           alpha=0.25, color="#9B59B6", edgecolors="none", s=18)
m2, b2 = np.polyfit(df["focus_hours_per_day"], df["error_rate_percent"], 1)
x2 = np.linspace(df["focus_hours_per_day"].min(), df["focus_hours_per_day"].max(), 200)
ax.plot(x2, m2 * x2 + b2, color=WARN, linewidth=2, label=f"Trend (r = {corr_focus:.2f})")
ax.set_xlabel("Focus Hours per Day")
ax.set_ylabel("Error Rate (%)")
ax.set_title("Focus Hours vs Error Rate\n(More focus = fewer errors?)")
ax.legend()
plt.tight_layout()
plt.savefig("plot_06_focus_vs_errors.png", bbox_inches="tight")
plt.close()
print("  ✓ Saved → plot_06_focus_vs_errors.png")

# =============================================================================
# 10. CORRELATION HEATMAP
# =============================================================================
print("\n" + "=" * 60)
print("STEP 10 — Correlation Heatmap")
print("=" * 60)

corr_matrix = df.select_dtypes(include="number").corr().round(2)
print(corr_matrix["productivity_score"].sort_values(ascending=False))

fig, ax = plt.subplots(figsize=(13, 10))
mask = __import__("numpy").triu(__import__("numpy").ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix, mask=mask, annot=True, fmt=".2f",
    cmap="coolwarm", center=0, linewidths=0.5,
    ax=ax, annot_kws={"size": 8}
)
ax.set_title("Correlation Heatmap — All Numeric Variables", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("plot_07_correlation_heatmap.png", bbox_inches="tight")
plt.close()
print("  ✓ Saved → plot_07_correlation_heatmap.png")

# =============================================================================
# 11. BURNOUT RISK LEVEL vs PRODUCTIVITY (Boxplot)
# =============================================================================
print("\n" + "=" * 60)
print("STEP 11 — Burnout Level vs Productivity (Boxplot)")
print("=" * 60)

burnout_prod = df.groupby("burnout_risk_level", observed=True)["productivity_score"].mean()
print(burnout_prod.round(2))

fig, ax = plt.subplots(figsize=(8, 6))
palette_box = {"Low": OK, "Medium": "#E8A838", "High": WARN}
sns.boxplot(
    data=df, x="burnout_risk_level", y="productivity_score",
    order=["Low", "Medium", "High"], palette=palette_box, ax=ax
)
ax.set_xlabel("Burnout Risk Level")
ax.set_ylabel("Productivity Score")
ax.set_title("Productivity Score Distribution by Burnout Risk Level")
plt.tight_layout()
plt.savefig("plot_08_burnout_vs_productivity_box.png", bbox_inches="tight")
plt.close()
print("  ✓ Saved → plot_08_burnout_vs_productivity_box.png")

# =============================================================================
# 12. KEY FINDINGS SUMMARY
# =============================================================================
print("\n" + "=" * 60)
print("STEP 12 — Key Findings Summary")
print("=" * 60)

findings = {
    "Total employees analysed"         : len(df),
    "Average productivity score"       : f"{df['productivity_score'].mean():.1f} / 100",
    "High burnout risk employees"      : f"{(df['burnout_risk_level']=='High').sum()} ({(df['burnout_risk_level']=='High').mean()*100:.1f}%)",
    "Lowest productivity role"         : role_prod.idxmin() + f" ({role_prod.min():.1f})",
    "Highest productivity role"        : role_prod.idxmax() + f" ({role_prod.max():.1f})",
    "AI usage vs productivity (r)"     : f"{df['ai_tool_usage_hours_per_week'].corr(df['productivity_score']):.3f}",
    "Focus hours vs error rate (r)"    : f"{df['focus_hours_per_day'].corr(df['error_rate_percent']):.3f}",
    "Meeting hours vs productivity (r)": f"{df['meeting_hours_per_week'].corr(df['productivity_score']):.3f}",
    "High pressure avg burnout score"  : f"{df[df['deadline_pressure_level']=='High']['burnout_risk_score'].mean():.2f}",
    "Low pressure avg burnout score"   : f"{df[df['deadline_pressure_level']=='Low']['burnout_risk_score'].mean():.2f}",
}

print()
for k, v in findings.items():
    print(f"  {k:<42} : {v}")

print("\n" + "=" * 60)
print("EDA COMPLETE — 8 plots + 1 cleaned CSV generated.")
print("=" * 60)

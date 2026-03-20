import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency
# Manual proportions Z-test (no extra dependency needed)
def proportions_ztest(count, nobs, value=0.5):
    p_hat = count / nobs
    se    = np.sqrt(value * (1 - value) / nobs)
    z     = (p_hat - value) / se
    pval  = 2 * (1 - stats.norm.cdf(abs(z)))
    return z, pval
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 0. STYLE SETUP
# ─────────────────────────────────────────────
sns.set_style("whitegrid")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

PALETTE = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]

# ─────────────────────────────────────────────
# 1. GENERATE SAMPLE DATA
# ─────────────────────────────────────────────
np.random.seed(42)
n = 300

satisfaction_levels = ["Very Satisfied", "Satisfied", "Neutral",
                       "Dissatisfied", "Very Dissatisfied"]
gender_groups       = ["Male", "Female", "Non-binary"]
age_groups          = ["18-25", "26-35", "36-45", "46-60", "60+"]
departments         = ["Sales", "Support", "Engineering", "HR", "Marketing"]

df = pd.DataFrame({
    "Satisfaction": np.random.choice(
        satisfaction_levels,
        size=n,
        p=[0.30, 0.35, 0.20, 0.10, 0.05]
    ),
    "Gender":      np.random.choice(gender_groups, size=n, p=[0.48, 0.46, 0.06]),
    "AgeGroup":    np.random.choice(age_groups, size=n),
    "Department":  np.random.choice(departments, size=n),
    "ServiceScore": np.random.normal(loc=7.2, scale=1.8, size=n).round(1),   # numeric
    "WaitTime_min": np.random.exponential(scale=8, size=n).round(1),          # numeric
})

# Inject a few missing values & messy strings to show cleaning
df.loc[np.random.choice(df.index, 10), "Satisfaction"] = np.nan
df.loc[np.random.choice(df.index, 5),  "Gender"]       = "  female "

# ─────────────────────────────────────────────
# 2. DATA CLEANING
# ─────────────────────────────────────────────
print("=" * 55)
print("  TASK 3 — ADVANCED SURVEY STATISTICAL ANALYSIS")
print("=" * 55)

print(f"\n[Before Cleaning] Shape: {df.shape}")
print(f"Missing values:\n{df.isnull().sum()}")

df.dropna(inplace=True)
df["Satisfaction"] = df["Satisfaction"].str.strip().str.title()
df["Gender"]       = df["Gender"].str.strip().str.title()

print(f"\n[After Cleaning]  Shape: {df.shape}")

# ─────────────────────────────────────────────
# 3. DESCRIPTIVE STATISTICS
# ─────────────────────────────────────────────
print("\n── Descriptive Statistics (Numeric) ──")
print(df[["ServiceScore", "WaitTime_min"]].describe().round(2))

counts      = df["Satisfaction"].value_counts()
percentages = df["Satisfaction"].value_counts(normalize=True).mul(100).round(2)

result = pd.DataFrame({"Count": counts, "Percentage (%)": percentages})
print("\n── Satisfaction Distribution ──")
print(result)

# ─────────────────────────────────────────────
# 4. CROSS-TAB ANALYSIS
# ─────────────────────────────────────────────
print("\n── Cross-Tab: Gender × Satisfaction (%) ──")
crosstab_pct = pd.crosstab(
    df["Gender"], df["Satisfaction"], normalize="index"
).mul(100).round(1)
print(crosstab_pct)

# ─────────────────────────────────────────────
# 5. CHI-SQUARE TEST
# ─────────────────────────────────────────────
table = pd.crosstab(df["Gender"], df["Satisfaction"])
chi2, p, dof, expected = chi2_contingency(table)

print("\n── Chi-Square Test: Gender vs Satisfaction ──")
print(f"  Chi² = {chi2:.4f}  |  p-value = {p:.4f}  |  df = {dof}")
if p < 0.05:
    print("  ✅ Significant relationship (p < 0.05)")
else:
    print("  ❌ No significant relationship (p ≥ 0.05)")

# ─────────────────────────────────────────────
# 6. EFFECT SIZE — CRAMÉR'S V
# ─────────────────────────────────────────────
def cramers_v(confusion_matrix):
    chi2_val = chi2_contingency(confusion_matrix)[0]
    n_total  = confusion_matrix.values.sum()
    return np.sqrt(chi2_val / (n_total * (min(confusion_matrix.shape) - 1)))

v = cramers_v(table)
print(f"\n── Cramér's V (Effect Size) ──")
print(f"  V = {v:.4f}  →  ", end="")
if   v < 0.1:  print("Negligible effect")
elif v < 0.3:  print("Small effect")
elif v < 0.5:  print("Medium effect")
else:          print("Large effect")

# ─────────────────────────────────────────────
# 7. CONFIDENCE INTERVAL FOR SATISFACTION RATE
# ─────────────────────────────────────────────
satisfied = df[df["Satisfaction"].isin(["Satisfied", "Very Satisfied"])]
p_hat = len(satisfied) / len(df)
n_obs = len(df)
z     = stats.norm.ppf(0.975)          # 95% CI
margin = z * np.sqrt((p_hat * (1 - p_hat)) / n_obs)

print("\n── 95% Confidence Interval for Satisfaction Rate ──")
print(f"  Observed rate : {p_hat*100:.2f}%")
print(f"  Lower bound   : {(p_hat - margin)*100:.2f}%")
print(f"  Upper bound   : {(p_hat + margin)*100:.2f}%")

# ─────────────────────────────────────────────
# 8. HYPOTHESIS TEST — Z-TEST FOR PROPORTION
# ─────────────────────────────────────────────
# H0: satisfaction rate = 50%   H1: ≠ 50%
count_sat = len(satisfied)
stat_z, pval_z = proportions_ztest(count_sat, n_obs, value=0.5)

print("\n── Hypothesis Test (Z-Test) ──")
print("  H₀: Satisfaction rate = 50%")
print("  H₁: Satisfaction rate ≠ 50%")
print(f"  Z-stat  = {stat_z:.4f}")
print(f"  p-value = {pval_z:.4f}")
if pval_z < 0.05:
    print("  ✅ Reject H₀ — rate is significantly different from 50%")
else:
    print("  ❌ Fail to reject H₀")

# ─────────────────────────────────────────────
# 9. OUTLIER DETECTION (IQR)
# ─────────────────────────────────────────────
for col in ["ServiceScore", "WaitTime_min"]:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR    = Q3 - Q1
    out    = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]
    print(f"\n── Outliers in '{col}': {len(out)} found ──")

# ─────────────────────────────────────────────
# 10. CORRELATION ANALYSIS
# ─────────────────────────────────────────────
corr = df[["ServiceScore", "WaitTime_min"]].corr()
print("\n── Correlation Matrix ──")
print(corr.round(3))

# ─────────────────────────────────────────────
# 11. AUTOMATED STATISTICAL REPORT
# ─────────────────────────────────────────────
most_common  = counts.idxmax()
positive_pct = percentages[["Very Satisfied", "Satisfied"]].sum()

print("\n" + "=" * 55)
print("         AUTOMATED STATISTICAL REPORT")
print("=" * 55)
print(f"  Total Responses        : {len(df)}")
print(f"  Most Common Level      : {most_common}")
print(f"  Positive Satisfaction  : {positive_pct:.1f}%")
print(f"  Avg Service Score      : {df['ServiceScore'].mean():.2f} / 10")
print(f"  Avg Wait Time          : {df['WaitTime_min'].mean():.2f} min")
print(f"  Chi² p-value (Gender)  : {p:.4f}")
print(f"  Cramér's V             : {v:.4f}")
print(f"  95% CI                 : [{(p_hat-margin)*100:.1f}%, {(p_hat+margin)*100:.1f}%]")
print(f"  Z-test p-value         : {pval_z:.4f}")
print("=" * 55)

# ─────────────────────────────────────────────
# 12. EXPORT RESULTS
# ─────────────────────────────────────────────
result.to_csv("satisfaction_summary.csv")
crosstab_pct.to_csv("crosstab_gender_satisfaction.csv")
print("\n✅ CSVs exported: satisfaction_summary.csv, crosstab_gender_satisfaction.csv")

# ─────────────────────────────────────────────
# 13. VISUALIZATIONS  (6-panel figure)
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14))
fig.suptitle("Task 3 — Advanced Survey Statistical Analysis",
             fontsize=16, fontweight="bold", y=0.98)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.38)

# ── Panel 1: Bar chart with % labels ──────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
order = ["Very Satisfied", "Satisfied", "Neutral", "Dissatisfied", "Very Dissatisfied"]
bars = ax1.bar([o[:7] for o in order],
               [counts.get(o, 0) for o in order],
               color=PALETTE, edgecolor="white", linewidth=0.8)
for bar, o in zip(bars, order):
    h = bar.get_height()
    pct = percentages.get(o, 0)
    ax1.text(bar.get_x() + bar.get_width()/2, h + 1.5,
             f"{pct:.1f}%", ha="center", fontsize=8, fontweight="bold")
ax1.set_title("Satisfaction Distribution")
ax1.set_ylabel("Count")
ax1.set_ylim(0, counts.max() * 1.2)

# ── Panel 2: Pie chart ─────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
wedge_colors = PALETTE[:len(counts)]
wedges, texts, autotexts = ax2.pie(
    [counts.get(o, 0) for o in order],
    labels=[o.replace(" ", "\n") for o in order],
    autopct="%1.1f%%", colors=wedge_colors,
    startangle=140, pctdistance=0.75
)
for t in autotexts: t.set_fontsize(8)
for t in texts:     t.set_fontsize(7.5)
ax2.set_title("Satisfaction Pie Chart")

# ── Panel 3: Cross-tab heatmap ─────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
sns.heatmap(crosstab_pct, annot=True, fmt=".1f", cmap="YlOrRd",
            ax=ax3, cbar_kws={"label": "%"}, linewidths=0.5)
ax3.set_title("Cross-Tab: Gender × Satisfaction (%)")
ax3.set_xlabel("")
ax3.tick_params(axis="x", rotation=35)

# ── Panel 4: ServiceScore distribution ────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
sns.histplot(df["ServiceScore"], bins=20, kde=True, ax=ax4,
             color="#4C72B0", edgecolor="white")
ax4.axvline(df["ServiceScore"].mean(), color="red",
            linestyle="--", linewidth=1.5, label=f"Mean={df['ServiceScore'].mean():.1f}")
ax4.set_title("Service Score Distribution")
ax4.set_xlabel("Score")
ax4.legend(fontsize=8)

# ── Panel 5: Box plot — score by satisfaction ─────────────────
ax5 = fig.add_subplot(gs[1, 1])
order_plot = [o for o in order if o in df["Satisfaction"].unique()]
sns.boxplot(data=df, x="Satisfaction", y="ServiceScore",
            order=order_plot, palette=PALETTE, ax=ax5,
            width=0.55, linewidth=1.2)
ax5.set_title("Service Score by Satisfaction")
ax5.set_xlabel("")
ax5.tick_params(axis="x", rotation=35)

# ── Panel 6: Correlation heatmap ──────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
sns.heatmap(corr, annot=True, fmt=".3f", cmap="coolwarm",
            ax=ax6, vmin=-1, vmax=1, linewidths=1,
            cbar_kws={"label": "Pearson r"})
ax6.set_title("Correlation Heatmap")

# ── Panel 7: Wait time distribution ───────────────────────────
ax7 = fig.add_subplot(gs[2, 0])
sns.histplot(df["WaitTime_min"], bins=25, kde=True, ax=ax7,
             color="#55A868", edgecolor="white")
ax7.axvline(df["WaitTime_min"].median(), color="darkgreen",
            linestyle="--", linewidth=1.5,
            label=f"Median={df['WaitTime_min'].median():.1f} min")
ax7.set_title("Wait Time Distribution")
ax7.set_xlabel("Minutes")
ax7.legend(fontsize=8)

# ── Panel 8: CI visualisation ─────────────────────────────────
ax8 = fig.add_subplot(gs[2, 1])
ci_lo = (p_hat - margin) * 100
ci_hi = (p_hat + margin) * 100
ax8.barh(["Satisfaction\nRate"], [p_hat * 100],
         color="#4C72B0", height=0.35, alpha=0.85)
ax8.errorbar([p_hat * 100], ["Satisfaction\nRate"],
             xerr=[[p_hat*100 - ci_lo], [ci_hi - p_hat*100]],
             fmt="none", color="black", capsize=8, linewidth=2)
ax8.axvline(50, color="red", linestyle="--", linewidth=1.5, label="H₀ = 50%")
ax8.set_xlim(0, 100)
ax8.set_xlabel("Percentage (%)")
ax8.set_title("95% Confidence Interval")
ax8.legend(fontsize=8)
ax8.text(p_hat*100 + 2, 0, f"{p_hat*100:.1f}%\n[{ci_lo:.1f}–{ci_hi:.1f}]",
         va="center", fontsize=8, color="#333")

# ── Panel 9: Department satisfaction stacked bar ──────────────
ax9 = fig.add_subplot(gs[2, 2])
dept_ct = pd.crosstab(df["Department"], df["Satisfaction"])
dept_pct = dept_ct.div(dept_ct.sum(axis=1), axis=0).mul(100)
dept_pct[[c for c in order if c in dept_pct.columns]].plot(
    kind="bar", stacked=True, ax=ax9,
    color=PALETTE[:len(dept_pct.columns)], edgecolor="white",
    linewidth=0.5, legend=True
)
ax9.set_title("Satisfaction by Department (%)")
ax9.set_xlabel("")
ax9.set_ylabel("%")
ax9.tick_params(axis="x", rotation=30)
ax9.legend(fontsize=6.5, loc="lower right")

plt.savefig("task3_survey_analysis.png", dpi=180, bbox_inches="tight")
plt.show()
print("\n✅ Chart saved: task3_survey_analysis.png")
print("\nDone! 🎉")
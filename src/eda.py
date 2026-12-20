"""
eda.py
Exploratory Data Analysis: creates 7 charts and a text summary computed from the real data.
Charts are saved as PNG files in outputs/figures (no pop-up windows, so nothing can freeze).
"""
import matplotlib
matplotlib.use("Agg")  # save to files instead of opening windows
import matplotlib.pyplot as plt
import seaborn as sns
from src import config

sns.set_theme(style="whitegrid")
T = config.TARGET


def _save(name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / name, dpi=120)
    plt.close()


def chart_1_target_balance(df):
    plt.figure(figsize=(5, 4))
    ax = sns.countplot(data=df, x=T, hue=T, palette="Set2", legend=False)
    for container in ax.containers:
        ax.bar_label(container)
    plt.title("Chart 1: Target balance (HeartDisease 0 vs 1)")
    plt.xlabel("HeartDisease (0 or 1)")
    _save("01_target_balance.png")


def chart_2_age_distribution(df):
    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x="Age", hue=T, bins=20, kde=True, palette="Set1", multiple="layer")
    plt.title("Chart 2: Age distribution by HeartDisease")
    _save("02_age_distribution.png")


def chart_3_chest_pain(df):
    rate = df.groupby("ChestPainType")[T].mean().sort_values(ascending=False) * 100
    plt.figure(figsize=(6, 4))
    ax = sns.barplot(x=rate.index, y=rate.values, hue=rate.index, palette="viridis", legend=False)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f%%")
    plt.xlabel("ChestPainType (code)")
    plt.ylabel("% with HeartDisease = 1")
    plt.title("Chart 3: HeartDisease rate by chest pain type code")
    _save("03_chest_pain_rate.png")


def chart_4_correlation(df):
    cols = config.model_numeric_columns(df) + [T]
    plt.figure(figsize=(9, 7))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Chart 4: Correlation heatmap")
    _save("04_correlation_heatmap.png")


def chart_5_maxhr_vs_age(df):
    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=df, x="Age", y="MaxHR", hue=T, palette="Set1", alpha=0.7)
    plt.title("Chart 5: Maximum heart rate vs Age")
    _save("05_maxhr_vs_age.png")


def chart_6_stslope_exercise(df):
    plt.figure(figsize=(7, 4))
    order = sorted(df["ST_Slope"].unique())
    sns.barplot(data=df, x="ST_Slope", y=T, hue="ExerciseAngina", order=order,
                errorbar=None, palette="Set2")
    plt.ylabel("Share with HeartDisease = 1 (0 to 1)")
    plt.title("Chart 6: ST slope code and exercise angina code vs HeartDisease")
    _save("06_stslope_exercise.png")


def chart_7_vessels(df):
    """Uses the extra 'ca' column (NumMajorVessels). Skipped if the column does not exist."""
    if "NumMajorVessels" not in df.columns:
        return
    rate = df.groupby("NumMajorVessels")[T].agg(["mean", "count"])
    plt.figure(figsize=(6, 4))
    ax = sns.barplot(x=rate.index.astype(int).astype(str), y=rate["mean"] * 100,
                     hue=rate.index.astype(int).astype(str), palette="mako", legend=False)
    for patch, n in zip(ax.patches, rate["count"]):
        ax.annotate(f"n={n}", (patch.get_x() + patch.get_width() / 2, patch.get_height()),
                    ha="center", va="bottom", fontsize=9)
    plt.xlabel("NumMajorVessels (ca)")
    plt.ylabel("% with HeartDisease = 1")
    plt.title("Chart 7: HeartDisease rate by number of major vessels")
    _save("06b_vessels_rate.png")


def write_eda_summary(df):
    """Facts calculated from your actual data, to help you write chart observations."""
    lines = ["EDA SUMMARY (calculated from your data)", "=" * 45]
    lines.append(f"Rows used: {len(df)}")
    lines.append(f"Share of rows with HeartDisease = 1: {df[T].mean() * 100:.1f}%")
    for col in ["Sex", "ChestPainType", "ExerciseAngina", "ST_Slope", "Thalassemia"]:
        if col in df.columns:
            lines.append(f"\nShare with HeartDisease = 1 by {col} code (%) :")
            lines.append((df.groupby(col)[T].mean() * 100).round(1).to_string())
    avg_cols = [c for c in ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak", "NumMajorVessels"]
                if c in df.columns]
    lines.append("\nAverage values for HeartDisease = 0 and = 1:")
    lines.append(df.groupby(T)[avg_cols].mean().round(2).to_string())
    if "Cholesterol_Missing" in df.columns:
        lines.append("\nShare with HeartDisease = 1 when cholesterol was missing (1) vs present (0) (%):")
        lines.append((df.groupby("Cholesterol_Missing")[T].mean() * 100).round(1).to_string())
    lines.append("\nCorrelation of numeric columns with HeartDisease:")
    lines.append(df[config.model_numeric_columns(df) + [T]].corr()[T].drop(T).round(2).sort_values().to_string())
    text = "\n".join(lines)
    print("\n" + text)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "eda_summary.txt").write_text(text, encoding="utf-8")


def run_eda(df):
    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    for chart in (chart_1_target_balance, chart_2_age_distribution, chart_3_chest_pain,
                  chart_4_correlation, chart_5_maxhr_vs_age, chart_6_stslope_exercise, chart_7_vessels):
        chart(df)
        print(f"Saved: {chart.__name__}")
    write_eda_summary(df)

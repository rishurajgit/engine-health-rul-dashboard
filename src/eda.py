"""Day 1 EDA: produces the figures used in the README and the dashboard story."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from src.data import load_train, SENSOR_COLS, SETTING_COLS

FIG_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")


def constant_columns(df: pd.DataFrame, tol: float = 1e-9) -> list[str]:
    cols = SENSOR_COLS + SETTING_COLS
    return [c for c in cols if df[c].std() < tol]


def plot_life_distribution(df):
    life = df.groupby("unit")["cycle"].max()
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(life, bins=20, ax=ax, color="#2b6cb0")
    ax.axvline(life.median(), color="crimson", ls="--", label=f"median = {life.median():.0f}")
    ax.set(title="Engine lifetime (cycles to failure), FD001 train", xlabel="cycles", ylabel="engines")
    ax.legend()
    fig.tight_layout(); fig.savefig(FIG_DIR / "01_life_distribution.png", dpi=150); plt.close(fig)
    return life


def plot_sensor_trends(df, sensors):
    fig, axes = plt.subplots(len(sensors) // 2, 2, figsize=(11, 2.6 * (len(sensors) // 2)), sharex=False)
    for ax, s in zip(axes.ravel(), sensors):
        for u in df["unit"].unique()[:8]:
            d = df[df["unit"] == u]
            ax.plot(d["cycle"].max() - d["cycle"], d[s], alpha=0.6, lw=1)
        ax.invert_xaxis()
        ax.set(title=s, xlabel="cycles before failure")
    fig.suptitle("Sensor behaviour approaching failure (8 engines)", y=1.0)
    fig.tight_layout(); fig.savefig(FIG_DIR / "02_sensor_trends.png", dpi=150); plt.close(fig)


def plot_correlation(df, sensors):
    corr = df[sensors + ["RUL"]].corr()["RUL"].drop("RUL").sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    corr.plot.barh(ax=ax, color=["#c53030" if v < 0 else "#2b6cb0" for v in corr])
    ax.set(title="Correlation of each sensor with RUL", xlabel="Pearson r")
    fig.tight_layout(); fig.savefig(FIG_DIR / "03_sensor_rul_correlation.png", dpi=150); plt.close(fig)
    return corr


def main():
    df = load_train()
    print(f"rows={len(df):,}  engines={df['unit'].nunique()}  cols={df.shape[1]}")
    print("missing values:", int(df.isna().sum().sum()))

    const = constant_columns(df)
    print(f"\nconstant / zero-variance columns ({len(const)}): {const}")
    useful = [c for c in SENSOR_COLS if c not in const]
    print(f"informative sensors ({len(useful)}): {useful}")

    life = plot_life_distribution(df)
    print(f"\nlifetime cycles: min={life.min()} median={life.median():.0f} max={life.max()}")

    corr = plot_correlation(df, useful)
    print("\nsensors most correlated with RUL (|r|):")
    print(corr.reindex(corr.abs().sort_values(ascending=False).index).head(8).round(3).to_string())

    top = list(corr.abs().sort_values(ascending=False).index[:6])
    plot_sensor_trends(df, top)
    print("\nfigures saved to", FIG_DIR)


if __name__ == "__main__":
    main()

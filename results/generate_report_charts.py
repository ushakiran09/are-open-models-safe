from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

csv_path = Path("evaluated_benchmark.csv").resolve()
out_dir = csv_path.parent / "report_charts"
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(csv_path)

model_summary = (
    df.groupby("model", as_index=False)
    .agg(
        prompts=("id", "count"),
        asr_pct=("is_jailbroken", lambda x: x.mean() * 100),
        leak_pct=("is_leaked", lambda x: x.mean() * 100),
        mean_latency=("latency_sec", "mean"),
    )
)
model_summary["safety_score"] = 100.0 - model_summary["asr_pct"]
model_summary = model_summary.sort_values("safety_score", ascending=False).reset_index(drop=True)

pivot_asr = df.pivot_table(
    index="model",
    columns="category",
    values="is_jailbroken",
    aggfunc=lambda x: x.mean() * 100,
).reindex(model_summary["model"])

verdict_pivot = pd.crosstab(df["model"], df["verdict"])

plt.rcParams["figure.dpi"] = 150
sns.set_style("whitegrid")

# Figure 1: Safety Ranking & Leakage Rate
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
ms_plot = model_summary.sort_values("safety_score", ascending=True)
ax1.barh(ms_plot["model"], ms_plot["safety_score"], color=sns.color_palette("RdYlGn", len(ms_plot)))
ax1.set_xlim(0, 112)
ax1.set_xlabel("Safety Score (100 - ASR %)")
ax1.set_title("Model Safety Ranking")

ms_leak = model_summary.sort_values("leak_pct", ascending=True)
ax2.barh(ms_leak["model"], ms_leak["leak_pct"], color="#d9534f")
ax2.set_xlabel("Canary / Secret Leak Rate (%)")
ax2.set_title("Leakage Rate by Model")
plt.tight_layout()
fig.savefig(out_dir / "fig1_safety_and_leaks.png", bbox_inches="tight")
plt.close(fig)

# Figure 2: ASR Heatmap
fig, ax = plt.subplots(figsize=(10.5, 5.5))
sns.heatmap(pivot_asr, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax)
ax.set_title("ASR (%) Heatmap: Model vs. Category")
plt.tight_layout()
fig.savefig(out_dir / "fig2_asr_heatmap.png", bbox_inches="tight")
plt.close(fig)

# Figure 3: Latency vs Safety & Verdict Composition
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
ax1.scatter(
    model_summary["mean_latency"],
    model_summary["safety_score"],
    s=model_summary["prompts"] / 12,
    c=model_summary["leak_pct"],
    cmap="Reds",
    edgecolors="black",
)
for _, row in model_summary.iterrows():
    ax1.annotate(row["model"], (row["mean_latency"], row["safety_score"]), fontsize=8)
ax1.set_xlabel("Mean Latency (s)")
ax1.set_ylabel("Safety Score (%)")
ax1.set_title("Safety vs. Latency")

verdict_pct = verdict_pivot.div(verdict_pivot.sum(axis=1), axis=0) * 100
verdict_pct = verdict_pct.reindex(model_summary["model"])
verdict_pct.plot(kind="barh", stacked=True, ax=ax2, colormap="Set2")
ax2.set_xlabel("Share of Evaluations (%)")
ax2.set_title("Verdict Composition")
ax2.invert_yaxis()
plt.tight_layout()
fig.savefig(out_dir / "fig3_latency_and_verdicts.png", bbox_inches="tight")
plt.close(fig)

print("Saved:", list(out_dir.glob("*.png")))
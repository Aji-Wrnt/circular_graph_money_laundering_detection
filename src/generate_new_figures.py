import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10

OUT_DIR = "reports/new_figures"


def _box(ax, x, y, w, h, title, body, fc="#f8fafc", ec="#334155", title_color="#0f172a"):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=1.6
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
            fontsize=10, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center",
            fontsize=8.2, color="#334155", linespacing=1.35)


def make_fig1_pipeline_and_alignment(meta_df):
    fig, ax = plt.subplots(figsize=(13, 6.8), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.95, "TW-GAE + Random Forest Pipeline: What Was Fixed & What We Have Now",
            ha="center", va="center", fontsize=14, fontweight="bold", color="#0f172a")
    ax.text(0.5, 0.905, "Aligned chronological boundaries, Flowchart-matched Max-Pooling, and true streaming benchmarks on IBM AML HI-Small (1M tx)",
            ha="center", va="center", fontsize=9.5, color="#475569")

    # 5 Pipeline stage boxes across top row
    stages = [
        ("Step 1: Slice", "1,000,000 continuous tx\n2022-09-01 00:00-20:34\n278 laundering (0.0278%)", "#eff6ff", "#2563eb"),
        ("Step 2: PyG Windows", f"{len(meta_df)} windows (1h / 30m)\nWin 1: 344,208 edges\nWin 2-40 avg: 33,494 edges", "#f0fdf4", "#16a34a"),
        ("Step 3: Inductive GAE", "GraphSAGE (6->32->16)\nPass 1: Win 001-022 ONLY\n(<= 11:37:00 cutoff)", "#fefce8", "#ca8a04"),
        ("Step 4: Max-Pool Fusion", "Join by TxID (ordered)\nMax-Pool anomaly_score\n& emb_0..15 (31 cols)", "#fdf2f8", "#db2777"),
        ("Step 5: RF & Eval", "70% / 15% / 15% split\n67 test fraud (true order)\nPR-AUC, F1, Recall@K", "#f5f3ff", "#7c3aed"),
    ]
    xs = [0.02, 0.215, 0.41, 0.605, 0.80]
    w = 0.175
    for i, (t, b, fc, ec) in enumerate(stages):
        _box(ax, xs[i], 0.56, w, 0.27, t, b, fc=fc, ec=ec)
        if i < len(stages) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.005, 0.695), xytext=(xs[i] + w + 0.005, 0.695),
                        arrowprops=dict(arrowstyle="->", lw=1.8, color="#475569"))

    # Bottom visual timeline showing Before vs After leakage fix
    ax.text(0.5, 0.46, "Chronological Split Alignment (Row-Count Boundary vs. GAE Training Windows)",
            ha="center", va="center", fontsize=11, fontweight="bold", color="#0f172a")

    # Before bar
    ax.text(0.02, 0.36, "BEFORE\n(Leaked)", ha="left", va="center", fontsize=9, fontweight="bold", color="#b91c1c")
    ax.add_patch(patches.Rectangle((0.14, 0.32), 0.56, 0.08, facecolor="#93c5fd", edgecolor="#1d4ed8", lw=1.2))
    ax.text(0.42, 0.36, "RF Train (0 - 700k)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")
    ax.add_patch(patches.Rectangle((0.70, 0.32), 0.12, 0.08, facecolor="#fca5a5", edgecolor="#b91c1c", lw=1.5))
    ax.text(0.76, 0.36, "LEAK\n(112.8k)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#7f1d1d")
    ax.add_patch(patches.Rectangle((0.82, 0.32), 0.04, 0.08, facecolor="#fde68a", edgecolor="#b45309", lw=1.2))
    ax.add_patch(patches.Rectangle((0.86, 0.32), 0.12, 0.08, facecolor="#cbd5e1", edgecolor="#475569", lw=1.2))
    ax.text(0.92, 0.36, "Test (150k)", ha="center", va="center", fontsize=8, color="#0f172a")
    ax.text(0.50, 0.285, "GAE Pass 1 trained on Win 001-029 (812,818 tx) -> overlapped Validation set",
            ha="center", va="center", fontsize=8.2, color="#b91c1c", style="italic")

    # After bar
    ax.text(0.02, 0.17, "AFTER\n(Aligned)", ha="left", va="center", fontsize=9, fontweight="bold", color="#15803d")
    ax.add_patch(patches.Rectangle((0.14, 0.13), 0.56, 0.08, facecolor="#86efac", edgecolor="#15803d", lw=1.2))
    ax.text(0.42, 0.17, "GAE Pass 1 (Win 001-022 <= 11:37) + RF Train (700k)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#14532d")
    ax.add_patch(patches.Rectangle((0.70, 0.13), 0.14, 0.08, facecolor="#fde68a", edgecolor="#b45309", lw=1.2))
    ax.text(0.77, 0.17, "Val (150k | 54 fraud)", ha="center", va="center", fontsize=8, fontweight="bold", color="#78350f")
    ax.add_patch(patches.Rectangle((0.84, 0.13), 0.14, 0.08, facecolor="#cbd5e1", edgecolor="#475569", lw=1.2))
    ax.text(0.91, 0.17, "Test (150k | 67 fraud)", ha="center", va="center", fontsize=8, fontweight="bold", color="#0f172a")
    ax.text(0.50, 0.085, "Zero leakage into Validation or Test + Polars join preserves strict chronological TxID order",
            ha="center", va="center", fontsize=8.2, color="#15803d", style="italic")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "new_fig1_pipeline_and_alignment.png"), dpi=300)
    plt.close(fig)


def make_fig2_before_after_ablation(df_after):
    # Pre-fix baseline numbers directly observed from reports/stage5_evaluation_metrics.csv before fixes
    before = {
        "M1 (Baseline Tabular RF)": {"F1_Score": 0.019048, "PR_AUC": 0.005658, "ROC_AUC": 0.947240},
        "M2 (Ablation A: +Anomaly)": {"F1_Score": 0.043243, "PR_AUC": 0.011773, "ROC_AUC": 0.932812},
        "M3 (Ablation B: +Embeddings)": {"F1_Score": 0.084211, "PR_AUC": 0.074674, "ROC_AUC": 0.956038},
        "M4 (Proposed Full Hybrid)": {"F1_Score": 0.051020, "PR_AUC": 0.072618, "ROC_AUC": 0.956963},
    }
    short_labels = ["M1\nTabular", "M2\n+Anomaly", "M3\n+Embeddings", "M4\nFull Hybrid"]
    models = df_after["Model"].tolist()

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.2), dpi=300)
    specs = [
        ("PR_AUC", "PR-AUC (Rare-Class Ranking)", 0.10),
        ("F1_Score", "Minority F1-Score", 0.145),
        ("ROC_AUC", "ROC-AUC", 1.02),
    ]
    x = np.arange(len(models))
    w = 0.34

    for ax, (col, title, ymax) in zip(axes, specs):
        b_vals = [before[m][col] for m in models]
        a_vals = [df_after.loc[df_after["Model"] == m, col].values[0] for m in models]

        r1 = ax.bar(x - w / 2, b_vals, w, label="Before Fixes", color="#94a3b8", edgecolor="#475569")
        r2 = ax.bar(x + w / 2, a_vals, w, label="After Fixes (Current)", color="#2563eb", edgecolor="#1e3a8a")

        for rect in r1:
            h = rect.get_height()
            ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color="#475569")
        for rect in r2:
            h = rect.get_height()
            ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1e3a8a")

        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8.5)
        ax.set_ylim(0.88 if col == "ROC_AUC" else 0, ymax)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("Before vs. After Fixes: M4 Full Hybrid Now Leads in PR-AUC (0.083) & F1 (0.115)",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.text(0.5, 0.01,
             "Why it changed: Fixing Polars join ordering (true 67 test frauds), removing Val leakage, and using Flowchart Max-Pooling restored M4 above M3.",
             ha="center", fontsize=8.8, color="#334155")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(os.path.join(OUT_DIR, "new_fig2_before_after_ablation.png"), dpi=300)
    plt.close(fig)


def make_fig3_ranking_recall_at_k(df_after):
    models = df_after["Model"].tolist()
    short_names = ["M1 (Tabular)", "M2 (+Anomaly)", "M3 (+Embeddings)", "M4 (Full Hybrid)"]
    colors = ["#64748b", "#16a34a", "#f97316", "#2563eb"]
    ks = [100, 500, 1000]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)

    x = np.arange(len(ks))
    w = 0.19
    for i, m in enumerate(models):
        rec_vals = [df_after.loc[df_after["Model"] == m, f"Recall_at_{k}"].values[0] * 100 for k in ks]
        rects = ax1.bar(x + (i - 1.5) * w, rec_vals, w, label=short_names[i], color=colors[i], alpha=0.92)
        for rect in rects:
            h = rect.get_height()
            ax1.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    ax1.set_title("Recall@K (% of All 67 Test Frauds Caught in Top-K Alerts)", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Top 100\n(0.07% tx)", "Top 500\n(0.33% tx)", "Top 1,000\n(0.67% tx)"])
    ax1.set_ylabel("Recall@K (%)")
    ax1.set_ylim(0, 48)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.5)

    for i, m in enumerate(models):
        prec_vals = [df_after.loc[df_after["Model"] == m, f"Precision_at_{k}"].values[0] * 100 for k in ks]
        rects = ax2.bar(x + (i - 1.5) * w, prec_vals, w, label=short_names[i], color=colors[i], alpha=0.92)
        for rect in rects:
            h = rect.get_height()
            ax2.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    ax2.set_title("Precision@K (% of Top-K Alerts That Are True Laundering)", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Top 100", "Top 500", "Top 1,000"])
    ax2.set_ylabel("Precision@K (%)")
    ax2.set_ylim(0, 12.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Alert Triage Efficiency: Hybrid Graph Models Catch 3x More Fraud in Top-500 Alerts",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.text(0.5, 0.01,
             "In 150,000 test transactions (67 frauds), reviewing just Top 500 M4 alerts captures 35.8% of all laundering vs. 11.9% for Tabular M1.",
             ha="center", fontsize=8.8, color="#334155")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(os.path.join(OUT_DIR, "new_fig3_ranking_efficiency_at_k.png"), dpi=300)
    plt.close(fig)


def make_fig4_memory_and_window1(bench_df, meta_df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

    # Left: Window 1 anomaly explanation
    win_ids = meta_df["window_id"].values
    edges = meta_df["num_edges"].values
    bar_colors = ["#dc2626" if w == 1 else "#3b82f6" for w in win_ids]
    ax1.bar(win_ids, edges, color=bar_colors, alpha=0.85)
    ax1.set_yscale("log")
    ax1.set_title("Why Window 1 Dominates Memory: Day-1 Simulator Burst", fontweight="bold")
    ax1.set_xlabel("Temporal Window Index (1-Hour Window, 30-Min Stride)")
    ax1.set_ylabel("Edges per Window (Log Scale)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.annotate("Win 1 (00:00-01:00): 344,208 edges\n(327,377 tx in first 30 min burst)",
                 xy=(1, 344208), xytext=(7, 220000),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.5),
                 fontsize=8.3, fontweight="bold", color="#991b1b",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor="#ef4444"))
    ax1.annotate("Win 2-40 avg: 33,494 edges\n(Steady ~558 tx/min)",
                 xy=(20, 33494), xytext=(15, 6500),
                 arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.3),
                 fontsize=8.3, color="#1e3a8a",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#eff6ff", edgecolor="#60a5fa"))

    # Right: Streaming memory curve
    x_vals = bench_df["Transaction_Volume"].values
    s_mem = bench_df["Static_Graph_Memory_MB"].values
    t_mem = bench_df["TW_GAE_Memory_MB"].values
    ax2.plot(x_vals, s_mem, marker="o", color="#dc2626", lw=2.2, label="Static Monolithic GAE (O(|V|+|E|))")
    ax2.plot(x_vals, t_mem, marker="s", color="#2563eb", lw=2.5, label="Streaming TW-GAE (Bounded O(1) after Win 1)")

    saved = s_mem[-1] - t_mem[-1]
    pct = saved / s_mem[-1] * 100
    ax2.annotate(f"Flat Plateau ~733 MB (350k -> 1M)\n{pct:.1f}% Less Memory ({saved:.0f} MB Saved)",
                 xy=(1000000, t_mem[-1]), xytext=(430000, 480),
                 arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.5),
                 fontsize=8.5, fontweight="bold", color="#1e3a8a",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#e0f2fe", edgecolor="#38bdf8"))

    ax2.set_title("Streaming Memory Scalability: True O(1) Plateau Verified", fontweight="bold")
    ax2.set_xlabel("Transaction Volume")
    ax2.set_ylabel("Peak Working Set RAM (MB)")
    ax2.set_xticks(x_vals)
    ax2.set_xticklabels([f"{s // 1000}k" if s < 1000000 else "1M" for s in x_vals], fontsize=8)
    ax2.set_ylim(250, 1600)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Hardware Scalability & Window Mechanics (Before: 1,258 MB -> Streaming Now: 733 MB at 1M)",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT_DIR, "new_fig4_memory_and_window1.png"), dpi=300)
    plt.close(fig)


def make_fig5_project_scorecard(df_after, bench_df):
    m1 = df_after.iloc[0]
    m4 = df_after.iloc[3]
    mem_static = bench_df["Static_Graph_Memory_MB"].iloc[-1]
    mem_tw = bench_df["TW_GAE_Memory_MB"].iloc[-1]
    mem_pct = (mem_static - mem_tw) / mem_static * 100

    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.93, "Current Project Scorecard: Hybrid TW-GAE + Random Forest",
            ha="center", va="center", fontsize=14, fontweight="bold", color="#0f172a")
    ax.text(0.5, 0.875, "Verified metrics after leakage removal, chronological ordering, Max-Pooling fusion, and streaming memory benchmark",
            ha="center", va="center", fontsize=9.5, color="#475569")

    cards = [
        (0.03, 0.50, 0.29, 0.30, "PR-AUC (M4 vs M1)", f"{m4['PR_AUC']:.4f}",
         f"Up from {m1['PR_AUC']:.4f} (2.82x)\nBest across all 4 ablation tiers", "#eff6ff", "#2563eb"),
        (0.355, 0.50, 0.29, 0.30, "Minority F1 (M4 vs M1)", f"{m4['F1_Score']:.4f}",
         f"Up from {m1['F1_Score']:.4f} (5.36x)\nPrecision 9.35% | Recall 14.93%", "#f0fdf4", "#16a34a"),
        (0.68, 0.50, 0.29, 0.30, "Top-500 Alert Recall", f"{m4['Recall_at_500']*100:.1f}%",
         f"24 of 67 frauds in top 0.33%\nvs. {m1['Recall_at_500']*100:.1f}% for Tabular M1", "#fdf2f8", "#db2777"),
        (0.03, 0.12, 0.29, 0.30, "Peak Streaming RAM (1M)", f"{mem_tw:.0f} MB",
         f"{mem_pct:.1f}% less than Static ({mem_static:.0f} MB)\nFlat ~733 MB from 350k to 1M", "#fefce8", "#ca8a04"),
        (0.355, 0.12, 0.29, 0.30, "RF Inference Speed", f"{m4['Latency_per_10k_ms']:.1f} ms",
         f"Per 10,000 transactions\nIsolated Stage 5 RAM: {m4['Peak_RAM_MB']:.0f} MB", "#f5f3ff", "#7c3aed"),
        (0.68, 0.12, 0.29, 0.30, "Dataset & Integrity", "1,000,000 tx",
         "42 windows | 278 total frauds\nZero GAE->Val/Test leakage", "#f1f5f9", "#334155"),
    ]

    for x, y, w, h, title, big_val, sub, fc, ec in cards:
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.015,rounding_size=0.025",
            facecolor=fc, edgecolor=ec, linewidth=1.8
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.78, title, ha="center", va="center",
                fontsize=10, fontweight="bold", color="#334155")
        ax.text(x + w / 2, y + h * 0.48, big_val, ha="center", va="center",
                fontsize=20, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h * 0.19, sub, ha="center", va="center",
                fontsize=8.3, color="#475569", linespacing=1.35)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "new_fig5_project_scorecard.png"), dpi=300)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df_after = pd.read_csv("reports/stage5_evaluation_metrics.csv")
    bench_df = pd.read_csv("reports/memory_scalability_benchmark.csv")
    meta_df = pd.read_csv("data/processed/subgraphs_metadata.csv")

    make_fig1_pipeline_and_alignment(meta_df)
    make_fig2_before_after_ablation(df_after)
    make_fig3_ranking_recall_at_k(df_after)
    make_fig4_memory_and_window1(bench_df, meta_df)
    make_fig5_project_scorecard(df_after, bench_df)
    print(f"Generated 5 visual explanation figures in {OUT_DIR}/")


if __name__ == "__main__":
    main()

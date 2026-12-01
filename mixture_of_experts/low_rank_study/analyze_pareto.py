#!/usr/bin/env python3
"""
analyze_pareto.py (Phase 3)

Reads `benchmark_results.csv`, extracts the Pareto-optimal frontier (Params vs SI-SDRi),
and selects the optimal rank r* under:
- Criterion A: Fixed parameter budgets P_budget (e.g. 100k, 150k, 250k, 500k)
- Criterion B: Maximum tolerable drop Delta_max (0.25 dB, 0.50 dB) + Kneedle knee point
Generates `pareto_frontier.png`, `pareto_frontier.html`, and `pareto_summary.json`.
"""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

LORA_DIR = Path(__file__).resolve().parent


def compute_pareto_frontier(df: pd.DataFrame, metric_col: str = "best_val_sisdri") -> pd.DataFrame:
    df_s = df.sort_values("params_total", ascending=True).reset_index(drop=True)
    pareto_rows = []
    best_so_far = -float("inf")
    for _, row in df_s.iterrows():
        if row[metric_col] > best_so_far:
            best_so_far = row[metric_col]
            pareto_rows.append(row)
    return pd.DataFrame(pareto_rows).reset_index(drop=True)


def detect_knee_kneedle(pareto_df: pd.DataFrame, metric_col: str = "best_val_sisdri") -> dict:
    if len(pareto_df) < 2:
        return pareto_df.iloc[0].to_dict() if len(pareto_df) == 1 else {}
    p = pareto_df["params_total"].values.astype(float)
    s = pareto_df[metric_col].values.astype(float)
    p_norm = (p - p.min()) / max(1e-12, (p.max() - p.min()))
    s_norm = (s - s.min()) / max(1e-12, (s.max() - s.min()))
    scores = s_norm - p_norm
    idx = int(np.argmax(scores))
    res = pareto_df.iloc[idx].to_dict()
    res["kneedle_score"] = float(scores[idx])
    return res


def main():
    parser = argparse.ArgumentParser(description="Phase 3: Pareto Analysis & Optimal Rank r* Selection")
    parser.add_argument("--csv_path", type=str, default=str(LORA_DIR / "results" / "benchmark_results.csv"))
    parser.add_argument("--out_dir", type=str, default=str(LORA_DIR / "results" / "pareto"))
    parser.add_argument("--metric", type=str, default="best_val_sisdri", choices=["best_val_sisdri", "test_sisdri"])
    parser.add_argument("--budgets", type=int, nargs="+", default=[100000, 150000, 250000, 500000])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv_path)
    metric = args.metric

    pareto_df = compute_pareto_frontier(df, metric_col=metric)
    knee = detect_knee_kneedle(pareto_df, metric_col=metric)

    # Criterion A: Fixed Parameter Budgets
    budget_picks = {}
    for b in args.budgets:
        sub = df[df["params_total"] <= b]
        if not sub.empty:
            best_row = sub.loc[sub[metric].idxmax()].to_dict()
            budget_picks[str(b)] = best_row

    # Criterion B: Tolerance Delta_max per model_family
    tol_picks = {}
    for fam, grp in df.groupby("model_family"):
        full_rows = grp[grp["scope"] == "none"]
        if full_rows.empty:
            continue
        full_score = float(full_rows[metric].max())
        tol_picks[fam] = {}
        for delta in (0.25, 0.50):
            valid = grp[full_score - grp[metric] <= delta].sort_values("params_total")
            if not valid.empty:
                tol_picks[fam][f"delta_{delta:.2f}dB"] = valid.iloc[0].to_dict()

    summary = {
        "metric": metric,
        "pareto_frontier": pareto_df.to_dict(orient="records"),
        "criterion_A_budgets": budget_picks,
        "criterion_B_tolerance": tol_picks,
        "criterion_B_kneedle_knee": knee,
    }
    with open(out_dir / "pareto_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("=" * 72)
    print(f"PARETO FRONTIER ({metric})")
    print(pareto_df[["model_family", "scope", "rank_or_rho", "params_total", metric]].to_string(index=False))
    print("\n--- Criterion A: Best Model under Budget ---")
    for b, row in budget_picks.items():
        print(f"  P <= {int(b):>7,}: {row['model_family']} ({row['scope']}, {row['rank_or_rho']}) -> {row['params_total']:,} params | {row[metric]:.3f} dB")
    print(f"\n--- Criterion B: Kneedle Optimal Knee ---")
    if knee:
        print(f"  Knee: {knee['model_family']} ({knee['scope']}, {knee['rank_or_rho']}) -> {knee['params_total']:,} params | {knee[metric]:.3f} dB")
    print("=" * 72)

    # Static PNG Plot
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    for fam, grp in df.groupby("model_family"):
        ax.scatter(grp["params_total"] / 1e3, grp[metric], s=70, alpha=0.8, label=f"{fam} runs")
    ax.plot(pareto_df["params_total"] / 1e3, pareto_df[metric], "k--", linewidth=2.0, label="Pareto Frontier")
    if knee:
        ax.scatter([knee["params_total"] / 1e3], [knee[metric]], color="red", s=160, marker="*", zorder=10, label=f"Knee ({knee['model_family']} {knee['rank_or_rho']})")
    ax.set_xlabel("Total Parameters (k)", fontweight="bold")
    ax.set_ylabel(f"{metric} (dB)", fontweight="bold")
    ax.set_title("Low-Rank TIGER Pareto Frontier: Parameters vs SI-SDRi", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "pareto_frontier.png", dpi=250)
    plt.close()

    # Interactive HTML
    fig_html = px.scatter(
        df, x="params_total", y=metric, color="model_family", symbol="scope",
        hover_data=["rank_or_rho", "macs_3s", "peak_vram_mb", "test_sisdri"],
        title="Low-Rank TIGER Pareto Frontier (Params vs SI-SDRi)",
        template="plotly_white",
    )
    fig_html.write_html(str(out_dir / "pareto_frontier.html"))
    print(f"✅ Saved Pareto outputs to {out_dir}")


if __name__ == "__main__":
    main()

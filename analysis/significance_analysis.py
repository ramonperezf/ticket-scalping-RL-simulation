"""
Statistical analysis of the threshold-sensitivity experiment:
  - Mann-Whitney U test and Cohen's d comparing adaptive (at the
    main 0.35 threshold) vs static defender final-round capture
  - decision divergence rate: how often, across seeds, the
    adaptive defender's chosen action actually differed on a given
    round, at each swept threshold
  - a welfare metric (net_platform_value) combining fan value
    realized against the estimated value lost to false-positive
    rejections
  - a summary table across all three swept thresholds
"""

import json

import numpy as np
import pandas as pd
from scipy import stats

RESULTS_PATH = "experiments/results/threshold_sensitivity_results.json"
MAIN_THRESHOLD = 0.35


def load_results():
    with open(RESULTS_PATH) as f:
        return json.load(f)


def parse_key(key):
    parts = key.split("__")

    if parts[0] == "static":
        return "static", None, int(parts[1].replace("seed", ""))

    threshold = float(parts[1].replace("threshold", ""))
    seed = int(parts[2].replace("seed", ""))
    return "adaptive", threshold, seed


def build_long_dataframe(results):
    rows = []

    for key, history in results.items():
        defender_type, threshold, seed = parse_key(key)

        for round_index, round_entry in enumerate(history, start=1):
            row = dict(round_entry)
            row["defender_type"] = defender_type
            row["threshold"] = threshold
            row["seed"] = seed
            row["round"] = round_index
            rows.append(row)

    return pd.DataFrame(rows)


def compute_welfare(df):
    avg_value_per_fan_sale = df["total_fan_value"] / df["total_fan_units_granted"].replace(0, np.nan)
    estimated_lost_value = df["total_false_positive_rejections"] * avg_value_per_fan_sale.fillna(0)
    df["net_platform_value"] = df["total_fan_value"] - estimated_lost_value
    return df


def final_round_values(df, defender_type, threshold, column, num_final_rounds=3):
    subset = df[(df["defender_type"] == defender_type)]

    if threshold is not None:
        subset = subset[subset["threshold"] == threshold]

    max_round = subset["round"].max()
    final_subset = subset[subset["round"] >= max_round - num_final_rounds + 1]

    return final_subset.groupby("seed")[column].mean().values


def significance_test(df):
    adaptive_values = final_round_values(df, "adaptive", MAIN_THRESHOLD, "capture_rate")
    static_values = final_round_values(df, "static", None, "capture_rate")

    u_statistic, p_value = stats.mannwhitneyu(adaptive_values, static_values, alternative="two-sided")

    pooled_std = np.sqrt((adaptive_values.std(ddof=1) ** 2 + static_values.std(ddof=1) ** 2) / 2)
    cohens_d = (adaptive_values.mean() - static_values.mean()) / pooled_std if pooled_std > 0 else 0.0

    print("Significance test: adaptive (threshold=0.35) vs static, final-round capture rate")
    print(f"  adaptive mean={adaptive_values.mean():.4f}, std={adaptive_values.std(ddof=1):.4f}")
    print(f"  static   mean={static_values.mean():.4f}, std={static_values.std(ddof=1):.4f}")
    print(f"  Mann-Whitney U={u_statistic:.2f}, p={p_value:.4f}")
    print(f"  Cohen's d={cohens_d:.4f}")
    print()

    return {
        "adaptive_mean": float(adaptive_values.mean()),
        "adaptive_std": float(adaptive_values.std(ddof=1)),
        "static_mean": float(static_values.mean()),
        "static_std": float(static_values.std(ddof=1)),
        "u_statistic": float(u_statistic),
        "p_value": float(p_value),
        "cohens_d": float(cohens_d),
    }


def decision_divergence_rate(df, threshold):
    subset = df[(df["defender_type"] == "adaptive") & (df["threshold"] == threshold)]

    divergent_rounds = 0
    total_rounds = 0

    for round_number in sorted(subset["round"].unique()):
        round_actions = subset[subset["round"] == round_number]["action_taken"].tolist()
        total_rounds += 1

        if len(set(round_actions)) > 1:
            divergent_rounds += 1

    return divergent_rounds / total_rounds if total_rounds > 0 else 0.0


def threshold_summary(df):
    rows = []

    for threshold in sorted(df[df["defender_type"] == "adaptive"]["threshold"].dropna().unique()):
        capture_values = final_round_values(df, "adaptive", threshold, "capture_rate")
        welfare_values = final_round_values(df, "adaptive", threshold, "net_platform_value")
        divergence = decision_divergence_rate(df, threshold)

        rows.append(
            {
                "threshold": threshold,
                "mean_final_capture_rate": round(capture_values.mean(), 4),
                "std_final_capture_rate": round(capture_values.std(ddof=1), 4),
                "mean_final_net_platform_value": round(welfare_values.mean(), 2),
                "decision_divergence_rate": round(divergence, 4),
            }
        )

    static_capture = final_round_values(df, "static", None, "capture_rate")
    static_welfare = final_round_values(df, "static", None, "net_platform_value")

    rows.append(
        {
            "threshold": "static (n/a)",
            "mean_final_capture_rate": round(static_capture.mean(), 4),
            "std_final_capture_rate": round(static_capture.std(ddof=1), 4),
            "mean_final_net_platform_value": round(static_welfare.mean(), 2),
            "decision_divergence_rate": "n/a",
        }
    )

    return pd.DataFrame(rows)


def main():
    results = load_results()
    df = build_long_dataframe(results)
    df = compute_welfare(df)

    significance_results = significance_test(df)

    summary_df = threshold_summary(df)
    print("Threshold sensitivity summary:")
    print(summary_df.to_string(index=False))

    output_path = "analysis/plots/threshold_sensitivity_summary.csv"
    summary_df.to_csv(output_path, index=False)

    significance_path = "analysis/plots/significance_test_results.json"
    with open(significance_path, "w") as f:
        json.dump(significance_results, f, indent=2)

    print()
    print(f"Saved summary to {output_path} and significance results to {significance_path}")


if __name__ == "__main__":
    main()
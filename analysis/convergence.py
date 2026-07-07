"""
Loads the co-evolutionary loop's saved round-by-round results and
produces:
  - capture rate over rounds, adaptive vs static defender, with
    mean +/- std across seeds, per identity-pool scale
  - verification_strength and max_units_per_identity over rounds
    for the adaptive defender, to visualize oscillation
  - a summary table quantifying how much adaptation actually
    reduced capture relative to the static baseline
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")

RESULTS_PATH = "experiments/results/coevolution_results.json"
OUTPUT_DIR = "analysis/plots"


def load_results():
    with open(RESULTS_PATH) as f:
        return json.load(f)


def parse_trial_key(key):
    scale_label, defender_type, seed_label = key.split("__")
    seed = int(seed_label.replace("seed", ""))
    return scale_label, defender_type, seed


def build_long_dataframe(results):
    rows = []

    for key, history in results.items():
        scale_label, defender_type, seed = parse_trial_key(key)

        for round_index, round_entry in enumerate(history, start=1):
            rows.append(
                {
                    "scale": scale_label,
                    "defender_type": defender_type,
                    "seed": seed,
                    "round": round_index,
                    "capture_rate": round_entry["scalper_capture_rate"],
                    "false_positive_rate": round_entry["false_positive_rate"],
                    "verification_strength": round_entry["verification_strength"],
                    "max_units_per_identity": round_entry["max_units_per_identity"],
                    "action_taken": round_entry["action_taken"],
                }
            )

    return pd.DataFrame(rows)


def plot_capture_rate_comparison(df, scale_label, output_dir):
    scale_df = df[df["scale"] == scale_label]

    fig, ax = plt.subplots(figsize=(9, 5))

    for defender_type, color in [("adaptive", "tab:red"), ("static", "tab:gray")]:
        subset = scale_df[scale_df["defender_type"] == defender_type]
        grouped = subset.groupby("round")["capture_rate"]
        mean_by_round = grouped.mean()
        std_by_round = grouped.std()

        ax.plot(mean_by_round.index, mean_by_round.values, label=defender_type, color=color, linewidth=2)
        ax.fill_between(
            mean_by_round.index,
            mean_by_round.values - std_by_round.values,
            mean_by_round.values + std_by_round.values,
            color=color,
            alpha=0.15,
        )

    ax.set_xlabel("round")
    ax.set_ylabel("scalper capture rate")
    ax.set_title(f"Capture rate over rounds: adaptive vs static defender ({scale_label})")
    ax.legend()

    fig.tight_layout()
    fig.savefig(f"{output_dir}/capture_rate_{scale_label}.png", dpi=150)
    plt.close(fig)


def plot_defender_parameters(df, scale_label, output_dir):
    scale_df = df[(df["scale"] == scale_label) & (df["defender_type"] == "adaptive")]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    for seed in sorted(scale_df["seed"].unique()):
        seed_df = scale_df[scale_df["seed"] == seed]
        ax1.plot(seed_df["round"], seed_df["verification_strength"], marker="o", label=f"seed {seed}")
        ax2.plot(seed_df["round"], seed_df["max_units_per_identity"], marker="o", label=f"seed {seed}")

    ax1.set_ylabel("verification_strength")
    ax1.set_title(f"Adaptive defender parameters over rounds ({scale_label})")
    ax1.legend()

    ax2.set_ylabel("max_units_per_identity")
    ax2.set_xlabel("round")

    fig.tight_layout()
    fig.savefig(f"{output_dir}/defender_params_{scale_label}.png", dpi=150)
    plt.close(fig)


def detect_oscillation(seed_df, window=4):
    actions = seed_df.sort_values("round")["action_taken"].tolist()

    if len(actions) < window:
        return False

    for i in range(len(actions) - window + 1):
        recent = actions[i : i + window]
        if "raised_verification" in recent and "lowered_verification" in recent:
            return True

    return False


def summarize(df):
    summary_rows = []

    for scale_label in df["scale"].unique():
        for defender_type in ["adaptive", "static"]:
            subset = df[(df["scale"] == scale_label) & (df["defender_type"] == defender_type)]

            final_round = subset["round"].max()
            final_rounds_df = subset[subset["round"] >= final_round - 2]

            mean_final_capture = final_rounds_df["capture_rate"].mean()
            std_final_capture = final_rounds_df["capture_rate"].std()

            oscillating_seeds = 0
            for seed in subset["seed"].unique():
                seed_df = subset[subset["seed"] == seed]
                if defender_type == "adaptive" and detect_oscillation(seed_df):
                    oscillating_seeds += 1

            summary_rows.append(
                {
                    "scale": scale_label,
                    "defender_type": defender_type,
                    "mean_capture_last_3_rounds": round(mean_final_capture, 4),
                    "std_capture_last_3_rounds": round(std_final_capture, 4),
                    "num_seeds_oscillating": oscillating_seeds if defender_type == "adaptive" else "n/a",
                }
            )

    return pd.DataFrame(summary_rows)


def main():
    import os

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results = load_results()
    df = build_long_dataframe(results)

    for scale_label in df["scale"].unique():
        plot_capture_rate_comparison(df, scale_label, OUTPUT_DIR)
        plot_defender_parameters(df, scale_label, OUTPUT_DIR)

    summary_df = summarize(df)

    print()
    print("Summary (mean capture rate over final 3 rounds, adaptive vs static):")
    print(summary_df.to_string(index=False))

    summary_df.to_csv(f"{OUTPUT_DIR}/summary.csv", index=False)

    print()
    print(f"Plots and summary saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
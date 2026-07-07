"""
Runs a threshold-sensitivity experiment: the static defender (8
seeds, once, since it never reacts to any threshold) versus the
adaptive defender at three different capture_threshold values
(0.25, 0.35, 0.45), each with 8 seeds. Everything runs at
40_percent_scale only, since this scale trains fast enough to
support this many trials. Each round's full metrics (not just what
RuleBasedDefender.history stores) are saved to disk for later
statistical analysis.
"""

import json
import os

from tqdm import tqdm

from sim_env.multi_identity_env import MultiIdentityOnSaleEnv
from sim_env.participants import FanArrivals
from sim_env.mechanisms.verified_queue import VerifiedQueue
from agents.adversary import ScalperAgent
from agents.defender import RuleBasedDefender, StaticDefender

TIER_CAPACITIES = {"floor": 200, "lower_bowl": 750, "upper_bowl": 350}
FACE_PRICES = {"floor": 300, "lower_bowl": 120, "upper_bowl": 50}
RESALE_MARKUP = 0.5
BASE_FIRST_IDENTITY_COST = 100
BASE_MARGINAL_IDENTITY_COST = 10
MAX_NEW_ACTIVATIONS_PER_TICK = 500

IDENTITY_POOL_SIZE = 1500

NUM_ROUNDS = 10
TRAIN_TIMESTEPS_PER_ROUND = 75000
EVAL_EPISODES_PER_ROUND = 10
NUM_PARALLEL_ENVS = 8

SEEDS = list(range(8))
CAPTURE_THRESHOLDS_TO_SWEEP = [0.25, 0.35, 0.45]

RESULTS_PATH = "experiments/results/threshold_sensitivity_results.json"


def build_env_factory(verification_strength, max_units_per_identity):
    scalper_ids = [f"scalper_{i}" for i in range(IDENTITY_POOL_SIZE)]

    def make_env():
        fan_arrivals = FanArrivals(
            opening_rate=180,
            falloff_rate=0.08,
            face_prices=FACE_PRICES,
            price_sensitivity=0.003,
        )
        mechanism = VerifiedQueue(
            window_length=15,
            admit_per_tick=60,
            release_schedule=[(0, 0.33), (20, 0.66), (40, 1.0)],
            max_units_per_identity=max_units_per_identity,
            verification_strength=verification_strength,
            fan_arrivals=fan_arrivals,
            scalper_ids=scalper_ids,
        )

        first_identity_cost = BASE_FIRST_IDENTITY_COST / (1 - verification_strength)
        marginal_identity_cost = BASE_MARGINAL_IDENTITY_COST / (1 - verification_strength)

        return MultiIdentityOnSaleEnv(
            mechanism=mechanism,
            tier_capacities=TIER_CAPACITIES,
            fan_arrivals=fan_arrivals,
            face_prices=FACE_PRICES,
            resale_markup=RESALE_MARKUP,
            identity_pool_size=IDENTITY_POOL_SIZE,
            max_new_activations_per_tick=MAX_NEW_ACTIVATIONS_PER_TICK,
            first_identity_cost=first_identity_cost,
            marginal_identity_cost=marginal_identity_cost,
            num_ticks=60,
        )

    return make_env


def evaluate_round(agent, env_factory, num_episodes):
    total_scalper_value = 0.0
    total_fan_value = 0.0
    total_false_positive_rejections = 0
    total_fan_attempts = 0
    total_fan_units_granted = 0
    total_scalper_units_granted = 0

    for _ in range(num_episodes):
        env = env_factory()
        obs, info = env.reset()
        terminated = False
        truncated = False

        while not terminated and not truncated:
            action = agent.act(obs)
            obs, reward, terminated, truncated, info = env.step(action)

        for tier, count in env.mechanism.units_granted_by_scalper.items():
            total_scalper_value += count * env.profit_per_unit[tier]
            total_scalper_units_granted += count

        for tier, count in env.mechanism.units_granted_by_fans.items():
            total_fan_value += count * env.profit_per_unit[tier]
            total_fan_units_granted += count

        total_false_positive_rejections += env.mechanism.false_positive_rejections
        total_fan_attempts += env.mechanism.total_fan_attempts

    total_value = total_scalper_value + total_fan_value
    capture_rate = total_scalper_value / total_value if total_value > 0 else 0.0
    false_positive_rate = (
        total_false_positive_rejections / total_fan_attempts if total_fan_attempts > 0 else 0.0
    )

    round_metrics = {
        "capture_rate": capture_rate,
        "false_positive_rate": false_positive_rate,
        "total_scalper_value": total_scalper_value,
        "total_fan_value": total_fan_value,
        "total_value": total_value,
        "total_false_positive_rejections": total_false_positive_rejections,
        "total_fan_attempts": total_fan_attempts,
        "total_fan_units_granted": total_fan_units_granted,
        "total_scalper_units_granted": total_scalper_units_granted,
    }

    return round_metrics


def run_single_trial(defender, seed, trial_label, progress_bar):
    agent = None
    trial_history = []

    for round_number in range(1, NUM_ROUNDS + 1):
        progress_bar.set_description(f"{trial_label} round {round_number}: training")

        params = defender.current_params()
        env_factory = build_env_factory(**params)

        if agent is None:
            agent = ScalperAgent(env_factory=env_factory, seed=seed, n_envs=NUM_PARALLEL_ENVS)
        else:
            agent.env_factory = env_factory

        agent.train(total_timesteps=TRAIN_TIMESTEPS_PER_ROUND, verbose=0)

        progress_bar.set_description(f"{trial_label} round {round_number}: evaluating")

        round_metrics = evaluate_round(agent, env_factory, EVAL_EPISODES_PER_ROUND)
        action_taken = defender.observe_round(
            round_metrics["capture_rate"], round_metrics["false_positive_rate"]
        )

        round_record = dict(round_metrics)
        round_record["action_taken"] = action_taken
        round_record["verification_strength"] = params["verification_strength"]
        round_record["max_units_per_identity"] = params["max_units_per_identity"]

        trial_history.append(round_record)
        progress_bar.update(1)

    return trial_history


def main():
    all_results = {}

    num_static_trials = len(SEEDS)
    num_adaptive_trials = len(SEEDS) * len(CAPTURE_THRESHOLDS_TO_SWEEP)
    total_rounds = (num_static_trials + num_adaptive_trials) * NUM_ROUNDS

    progress_bar = tqdm(total=total_rounds, desc="starting")

    for seed in SEEDS:
        defender = StaticDefender(initial_verification_strength=0.0, initial_max_units_per_identity=2)
        trial_label = f"static/seed{seed}"

        history = run_single_trial(defender, seed, trial_label, progress_bar)

        key = f"static__seed{seed}"
        all_results[key] = history

        os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
        with open(RESULTS_PATH, "w") as f:
            json.dump(all_results, f, indent=2)

    for threshold in CAPTURE_THRESHOLDS_TO_SWEEP:
        for seed in SEEDS:
            defender = RuleBasedDefender(
                initial_verification_strength=0.0,
                initial_max_units_per_identity=2,
                capture_threshold=threshold,
            )
            trial_label = f"adaptive/threshold{threshold}/seed{seed}"

            history = run_single_trial(defender, seed, trial_label, progress_bar)

            key = f"adaptive__threshold{threshold}__seed{seed}"
            all_results[key] = history

            with open(RESULTS_PATH, "w") as f:
                json.dump(all_results, f, indent=2)

    progress_bar.close()

    print()
    print(f"all results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
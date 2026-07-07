"""
Drives the co-evolutionary loop across multiple random seeds, for
both the adaptive rule-based defender and a static (never-changes)
baseline, at two identity-pool scales. Results are saved to disk
as JSON so they can be plotted/analyzed later without rerunning
training.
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

NUM_ROUNDS = 10
TRAIN_TIMESTEPS_PER_ROUND = 75000
EVAL_EPISODES_PER_ROUND = 10
NUM_PARALLEL_ENVS = 8

POOL_SIZES_TO_TEST = {
    "40_percent_scale": 1500,
    "90_percent_scale": 20000,
}

DEFENDER_TYPES = ["adaptive", "static"]
SEEDS = [0, 1, 2]

RESULTS_PATH = "experiments/results/coevolution_results.json"


def build_env_factory(identity_pool_size, verification_strength, max_units_per_identity, seed):
    scalper_ids = [f"scalper_{i}" for i in range(identity_pool_size)]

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
            identity_pool_size=identity_pool_size,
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

        for tier, count in env.mechanism.units_granted_by_fans.items():
            total_fan_value += count * env.profit_per_unit[tier]

        total_false_positive_rejections += env.mechanism.false_positive_rejections
        total_fan_attempts += env.mechanism.total_fan_attempts

    total_value = total_scalper_value + total_fan_value
    capture_rate = total_scalper_value / total_value if total_value > 0 else 0.0
    false_positive_rate = (
        total_false_positive_rejections / total_fan_attempts if total_fan_attempts > 0 else 0.0
    )

    return capture_rate, false_positive_rate


def make_defender(defender_type):
    if defender_type == "adaptive":
        return RuleBasedDefender(
            initial_verification_strength=0.0,
            initial_max_units_per_identity=2,
        )

    return StaticDefender(
        initial_verification_strength=0.0,
        initial_max_units_per_identity=2,
    )


def run_single_trial(scale_label, identity_pool_size, defender_type, seed, progress_bar):
    defender = make_defender(defender_type)
    agent = None

    for round_number in range(1, NUM_ROUNDS + 1):
        progress_bar.set_description(
            f"{scale_label}/{defender_type}/seed{seed} round {round_number}: training"
        )

        params = defender.current_params()
        env_factory = build_env_factory(
            identity_pool_size=identity_pool_size, seed=seed, **params
        )

        if agent is None:
            agent = ScalperAgent(env_factory=env_factory, seed=seed, n_envs=NUM_PARALLEL_ENVS)
        else:
            agent.env_factory = env_factory

        agent.train(total_timesteps=TRAIN_TIMESTEPS_PER_ROUND, verbose=0)

        progress_bar.set_description(
            f"{scale_label}/{defender_type}/seed{seed} round {round_number}: evaluating"
        )

        capture_rate, false_positive_rate = evaluate_round(agent, env_factory, EVAL_EPISODES_PER_ROUND)
        defender.observe_round(capture_rate, false_positive_rate)

        progress_bar.update(1)

    return defender.history


def main():
    all_results = {}

    total_trials = len(POOL_SIZES_TO_TEST) * len(DEFENDER_TYPES) * len(SEEDS)
    total_rounds = total_trials * NUM_ROUNDS
    progress_bar = tqdm(total=total_rounds, desc="starting")

    for scale_label, identity_pool_size in POOL_SIZES_TO_TEST.items():
        for defender_type in DEFENDER_TYPES:
            for seed in SEEDS:
                history = run_single_trial(
                    scale_label, identity_pool_size, defender_type, seed, progress_bar
                )

                key = f"{scale_label}__{defender_type}__seed{seed}"
                all_results[key] = history

                os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
                with open(RESULTS_PATH, "w") as f:
                    json.dump(all_results, f, indent=2)

    progress_bar.close()

    print()
    print(f"all results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
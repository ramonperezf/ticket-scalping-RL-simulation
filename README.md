# Reinforcement Learning Simulation of Adversarial Bots vs. Adaptive Ticket-Allocation Defense

A PPO-trained reinforcement learning agent controls a growing pool of bot identities trying to buy up scarce tickets. A rule-based defender responds by tightening identity verification and per-account limits. The project tests whether that back and forth ever settles down or just keeps cycling.

## Project Overview

The project aims to:

- Model a layered ticket-allocation defense (randomized queue, staggered release, per-identity caps, identity verification), not a single mechanism tested in isolation
- Train an RL adversary that controls a pool of up to 20,000 bot identities as one shared strategy, instead of treating each bot as its own agent
- Run a loop where the adversary retrains and the defender adjusts its parameters in response, round after round
- Check whether that loop converges to a stable setup or oscillates
- Measure the tradeoff between blocking bots and wrongly filtering out real customers

## Project Structure

    .
    ├── config/
    │   └── calibration.yaml        # Venue, pricing, and demand parameters
    ├── sim_env/
    │   ├── inventory.py
    │   ├── participants.py          # Genuine fan arrival and demand model
    │   ├── allocation_env.py        # Single-identity Gymnasium environment
    │   ├── multi_identity_env.py    # Multi-identity (botnet) environment
    │   └── mechanisms/
    │       ├── base.py
    │       ├── fcfs_queue.py
    │       ├── lottery.py
    │       ├── staggered_caps.py
    │       └── verified_queue.py    # Combined mechanism used in the final experiments
    ├── agents/
    │   ├── adversary.py              # PPO scalper wrapper
    │   └── defender.py               # Rule-based adaptive defender and static baseline
    ├── experiments/
    │   ├── run_coevolution.py
    │   ├── run_threshold_sensitivity.py
    │   └── results/                  # Saved JSON results from experiment runs
    ├── analysis/
    │   ├── convergence.py            # Plots and summary stats
    │   ├── significance_analysis.py  # Statistical tests, welfare metric
    │   └── plots/                    # Generated figures and CSV summaries
    ├── tests/
    └── requirements.txt

## Setup

1. Create a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate

2. Install dependencies:

    pip install -r requirements.txt

## Running the Simulation

Run the full co-evolutionary loop (adversary retrains, defender adapts, repeated across rounds and identity-pool scales):

    python3 -m experiments.run_coevolution

Run the threshold-sensitivity experiment (multi-seed comparison of adaptive vs. static defense):

    python3 -m experiments.run_threshold_sensitivity

Generate plots and summary statistics from saved results:

    python3 -m analysis.convergence
    python3 -m analysis.significance_analysis

## Components

Mechanism (VerifiedQueue): combines several defensive layers at once instead of testing them separately. A randomized waiting room queue that removes any advantage from showing up early, inventory released in waves, a hard per-identity purchase cap, and a tunable identity-verification strength that makes bot accounts more expensive to create as it goes up, at the cost of occasionally blocking real customers too.

Adversary: one PPO policy controls a growing pool of bot identities as a single coordinated botnet. Each tick it decides which tier to target and how many new identities to activate. This matches how a real bot operator runs one script across many accounts, and keeps the RL problem's difficulty independent of how big the pool gets.

Defender: a rule-based policy that raises verification strength when capture rate is too high, backs off if it starts rejecting too many real fans, and tightens the per-identity cap once verification alone stops working.

## Findings

- The system never settles into a stable setup. Verification strength cycles between two levels indefinitely, even after every lever the defender has has already been used.
- Bot population size doesn't scale simply with capture rate. A mid-sized bot pool did more damage than either a smaller or a much larger one, which points to queue-processing speed, not raw bot count, as the real bottleneck.
- The adaptive defender's biggest advantage over a static one wasn't a lower average capture rate. It kept results in a narrow, predictable range round after round, while the static defender swung widely.
- The most aggressive verification setting had the lowest capture rate but not the best outcome overall. Once you account for real fans getting wrongly blocked, a more balanced setting left the platform about $3,500 per episode better off.
- Comparing adaptive and static defense across 8 seeds gave a moderate effect size (Cohen's d of about -0.70) using a Mann-Whitney U test.

## Calibration

Parameters come from a mix of published sources and direct testing against the simulation:

- Bot traffic share and identity acquisition costs based on published estimates of ticketing bot prevalence and real CAPTCHA-solving and proxy costs
- Secondary market resale markup (50%) from a peer-reviewed study on concert ticket resale
- Verification's customer-friction ceiling based on a Stanford finding on CAPTCHA-driven conversion loss
- Tier capacity ratios and fan demand parameters tuned directly against the simulation where no clean published number existed

## License

MIT License
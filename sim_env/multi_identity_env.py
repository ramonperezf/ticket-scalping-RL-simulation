"""
Gymnasium environment variant supporting a scalper that controls a
growing pool of identities via one shared strategy - each tick, the
agent picks which tier the whole active botnet is currently
targeting, and how many new identities to activate this tick.
Every already-active identity automatically submits a request for
the currently selected tier; there is no per-identity independent
decision, matching how a real bot operator runs one script across
many accounts rather than deciding for each individually.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim_env.inventory import Inventory
from sim_env.mechanisms.base import BuyRequest


class MultiIdentityOnSaleEnv(gym.Env):

    def __init__(
        self,
        mechanism,
        tier_capacities,
        fan_arrivals,
        face_prices,
        resale_markup,
        identity_pool_size,
        max_new_activations_per_tick,
        first_identity_cost,
        marginal_identity_cost,
        num_ticks=60,
    ):
        super().__init__()

        self.mechanism = mechanism
        self.tier_capacities = tier_capacities
        self.fan_arrivals = fan_arrivals
        self.face_prices = face_prices
        self.resale_markup = resale_markup
        self.identity_pool_size = identity_pool_size
        self.max_new_activations_per_tick = max_new_activations_per_tick
        self.first_identity_cost = first_identity_cost
        self.marginal_identity_cost = marginal_identity_cost
        self.num_ticks = num_ticks

        self.tier_names = list(tier_capacities.keys())
        self.num_tiers = len(self.tier_names)
        self.scalper_ids = [f"scalper_{i}" for i in range(identity_pool_size)]

        self.profit_per_unit = {
            tier: price * resale_markup for tier, price in face_prices.items()
        }

        self.action_space = spaces.MultiDiscrete(
            [self.num_tiers + 1, max_new_activations_per_tick + 1]
        )

        self.observation_space = spaces.Box(
            low=0,
            high=np.inf,
            shape=(3 + self.num_tiers,),
            dtype=np.float32,
        )

        self.inventory = None
        self.tick = 0
        self.active_identities = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.inventory = Inventory.from_capacities(self.tier_capacities)
        self.tick = 0
        self.active_identities = []
        self.mechanism.start_new_round()

        observation = self._build_observation()
        info = {}

        return observation, info

    def step(self, action):
        target_tier_action, num_new_activations = int(action[0]), int(action[1])

        activation_cost = self._activate_new_identities(num_new_activations)

        scalper_requests = []

        if target_tier_action > 0:
            tier_name = self.tier_names[target_tier_action - 1]
            for identity in self.active_identities:
                scalper_requests.append(
                    BuyRequest(identity=identity, tier=tier_name, quantity=1)
                )

        fan_requests = self._build_fan_requests()
        all_requests = fan_requests + scalper_requests

        results = self.mechanism.allocate(all_requests, self.inventory, self.tick)

        reward = self._compute_reward(results) - activation_cost

        self.tick += 1

        terminated = self.inventory.is_sold_out()
        truncated = self.tick >= self.num_ticks

        observation = self._build_observation()
        info = {}

        return observation, reward, terminated, truncated, info

    def _activate_new_identities(self, num_requested):
        room_left = self.identity_pool_size - len(self.active_identities)
        num_to_activate = min(num_requested, room_left)

        activation_cost = 0.0

        for _ in range(num_to_activate):
            identity = self.scalper_ids[len(self.active_identities)]

            if len(self.active_identities) == 0:
                activation_cost += self.first_identity_cost
            else:
                activation_cost += self.marginal_identity_cost

            self.active_identities.append(identity)

        return activation_cost

    def _build_fan_requests(self):
        num_arrivals = self.fan_arrivals.draw_arrivals(self.tick)

        requests = []

        for fan_index in range(num_arrivals):
            identity = f"fan_t{self.tick}_{fan_index}"
            requests.append(BuyRequest(identity=identity, tier=None, quantity=1))

        return requests

    def _compute_reward(self, results):
        active_set = set(self.active_identities)
        reward = 0.0

        for result in results:
            if result.identity in active_set and result.granted > 0:
                reward += result.granted * self.profit_per_unit[result.tier]

        return reward

    def _build_observation(self):
        remaining = [self.inventory.tiers[tier].remaining() for tier in self.tier_names]
        num_active = float(len(self.active_identities))
        pool_room_left = float(self.identity_pool_size - len(self.active_identities))
        observation = [float(self.tick), num_active, pool_room_left] + [float(v) for v in remaining]
        return np.array(observation, dtype=np.float32)
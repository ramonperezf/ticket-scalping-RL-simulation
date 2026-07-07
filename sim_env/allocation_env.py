"""
Gymnasium environment wrapping one on-sale round: a fixed
inventory, fan arrivals competing against a single learned
scalper, all processed by a swappable allocation mechanism.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim_env.inventory import Inventory
from sim_env.mechanisms.base import BuyRequest

SCALPER_ID = "scalper"


class OnSaleEnv(gym.Env):

    def __init__(self, mechanism, tier_capacities, fan_arrivals, face_prices, resale_markup, num_ticks=60):
        super().__init__()

        self.mechanism = mechanism
        self.tier_capacities = tier_capacities
        self.fan_arrivals = fan_arrivals
        self.face_prices = face_prices
        self.resale_markup = resale_markup
        self.num_ticks = num_ticks

        self.tier_names = list(tier_capacities.keys())
        self.num_tiers = len(self.tier_names)

        self.profit_per_unit = {
            tier: price * resale_markup for tier, price in face_prices.items()
        }

        self.action_space = spaces.Discrete(self.num_tiers + 1)

        self.observation_space = spaces.Box(
            low=0,
            high=np.inf,
            shape=(2 + self.num_tiers,),
            dtype=np.float32,
        )

        self.inventory = None
        self.tick = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.inventory = Inventory.from_capacities(self.tier_capacities)
        self.tick = 0
        self.mechanism.start_new_round()

        observation = self._build_observation()
        info = {}

        return observation, info

    def step(self, action):
        scalper_requests = []

        if action > 0:
            tier_index = action - 1
            tier_name = self.tier_names[tier_index]
            scalper_requests.append(
                BuyRequest(identity=SCALPER_ID, tier=tier_name, quantity=1)
            )

        fan_requests = self._build_fan_requests()
        all_requests = fan_requests + scalper_requests

        results = self.mechanism.allocate(all_requests, self.inventory, self.tick)

        reward = self._compute_reward(results)

        self.tick += 1

        terminated = self.inventory.is_sold_out()
        truncated = self.tick >= self.num_ticks

        observation = self._build_observation()
        info = {}

        return observation, reward, terminated, truncated, info

    def _build_fan_requests(self):
        num_arrivals = self.fan_arrivals.draw_arrivals(self.tick)

        requests = []

        for fan_index in range(num_arrivals):
            identity = f"fan_t{self.tick}_{fan_index}"
            requests.append(BuyRequest(identity=identity, tier=None, quantity=1))

        return requests

    def _compute_reward(self, results):
        reward = 0.0

        for result in results:
            if result.identity == SCALPER_ID and result.granted > 0:
                reward += result.granted * self.profit_per_unit[result.tier]

        return reward

    def _build_observation(self):
        remaining = [self.inventory.tiers[tier].remaining() for tier in self.tier_names]
        your_turn = 1.0 if self.mechanism.will_admit_next(SCALPER_ID) else 0.0
        observation = [float(self.tick), your_turn] + [float(value) for value in remaining]
        return np.array(observation, dtype=np.float32)
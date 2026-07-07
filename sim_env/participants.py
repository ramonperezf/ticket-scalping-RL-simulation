"""
Models genuine (non-adversarial) participant arrivals.

Arrivals follow a non-homogeneous Poisson process with an
exponentially decaying rate, reflecting a demand rush at release
that tapers off over time. Each arriving fan is assigned a tier
via a logit choice model over face prices, so cheaper tiers are
naturally more popular without hand-setting preference weights
directly.
"""

import math

import numpy as np


class FanArrivals:

    def __init__(self, opening_rate, falloff_rate, face_prices, price_sensitivity, seed=None):
        if opening_rate <= 0:
            raise ValueError("opening_rate must be positive")

        if falloff_rate < 0:
            raise ValueError("falloff_rate cannot be negative")

        if price_sensitivity < 0:
            raise ValueError("price_sensitivity cannot be negative")

        self.opening_rate = opening_rate
        self.falloff_rate = falloff_rate
        self.face_prices = face_prices
        self.price_sensitivity = price_sensitivity
        self.rng = np.random.default_rng(seed)

        self.tier_preferences = self._derive_tier_preferences()

    def _derive_tier_preferences(self):
        tiers = list(self.face_prices.keys())
        prices = np.array([self.face_prices[tier] for tier in tiers])

        scores = -self.price_sensitivity * prices
        scores = scores - scores.max()

        weights = np.exp(scores)
        probabilities = weights / weights.sum()

        return {tier: float(probability) for tier, probability in zip(tiers, probabilities)}

    def rate_at(self, tick):
        return self.opening_rate * math.exp(-self.falloff_rate * tick)

    def draw_arrivals(self, tick):
        rate = self.rate_at(tick)
        return int(self.rng.poisson(rate))

    def assign_tiers(self, num_arrivals):
        tiers = list(self.tier_preferences.keys())
        weights = list(self.tier_preferences.values())

        if num_arrivals == 0:
            return {tier: 0 for tier in tiers}

        picks = self.rng.choice(tiers, size=num_arrivals, p=weights)

        tier_counts = {tier: 0 for tier in tiers}
        for pick in picks:
            tier_counts[pick] += 1

        return tier_counts

    def arrivals_at_tick(self, tick):
        num_arrivals = self.draw_arrivals(tick)
        return self.assign_tiers(num_arrivals)
    
    def choose_tier(self, available_tiers):
        if not available_tiers:
            return None

        weights = np.array([self.tier_preferences[tier] for tier in available_tiers])
        probabilities = weights / weights.sum()

        return str(self.rng.choice(available_tiers, p=probabilities))
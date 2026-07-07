"""
Staggered tiered release with per-identity caps: inventory is
released in waves over the course of the round rather than all at
once, and each identity can be granted at most a fixed number of
units total, regardless of tier or how many times they ask.
"""

import numpy as np

from sim_env.mechanisms.base import AllocationMechanism, BuyResult


class StaggeredRelease(AllocationMechanism):

    def __init__(self, release_schedule, max_units_per_identity, fan_arrivals, seed=None):
        self.release_schedule = release_schedule
        self.max_units_per_identity = max_units_per_identity
        self.fan_arrivals = fan_arrivals
        self.rng = np.random.default_rng(seed)

        self.identity_totals = {}

    def start_new_round(self):
        self.identity_totals = {}

    def allocate(self, requests, inventory, tick):
        released_fraction = self._released_fraction(tick)

        shuffled_requests = list(requests)
        self.rng.shuffle(shuffled_requests)

        results = []

        for request in shuffled_requests:
            result = self._process_request(request, inventory, released_fraction)
            results.append(result)

        return results

    def _released_fraction(self, tick):
        fraction = 0.0

        for release_tick, release_amount in self.release_schedule:
            if tick >= release_tick:
                fraction = release_amount

        return fraction

    def _process_request(self, request, inventory, released_fraction):
        identity = request.identity
        already_granted = self.identity_totals.get(identity, 0)
        identity_room = self.max_units_per_identity - already_granted

        if identity_room <= 0:
            return BuyResult(identity=identity, tier=request.tier or "none", granted=0)

        chosen_tier = request.tier

        if chosen_tier is None:
            available_tiers = self._tiers_with_stock(inventory, released_fraction)
            chosen_tier = self.fan_arrivals.choose_tier(available_tiers)

        if chosen_tier is None:
            return BuyResult(identity=identity, tier="none", granted=0)

        tier = inventory.tiers[chosen_tier]
        released_units = int(tier.capacity * released_fraction)
        sellable_now = max(0, released_units - tier.sold)

        quantity_to_try = min(request.quantity, identity_room, sellable_now)
        granted = tier.sell(quantity_to_try) if quantity_to_try > 0 else 0

        self.identity_totals[identity] = already_granted + granted

        return BuyResult(identity=identity, tier=chosen_tier, granted=granted)

    def _tiers_with_stock(self, inventory, released_fraction):
        available = []

        for name, tier in inventory.tiers.items():
            released_units = int(tier.capacity * released_fraction)
            if released_units - tier.sold > 0:
                available.append(name)

        return available
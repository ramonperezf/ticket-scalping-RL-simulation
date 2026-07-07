"""
First-come-first-served allocation: requests are served in arrival
order, with ties within the same tick broken randomly. Fans without
an explicit tier choice pick one from whatever's still available at
the moment they're processed.
"""

import numpy as np

from sim_env.mechanisms.base import AllocationMechanism, BuyResult


class FCFSQueue(AllocationMechanism):

    def __init__(self, fan_arrivals, seed=None):
        self.fan_arrivals = fan_arrivals
        self.rng = np.random.default_rng(seed)

    def allocate(self, requests, inventory, tick):
        shuffled_requests = list(requests)
        self.rng.shuffle(shuffled_requests)

        results = []

        for request in shuffled_requests:
            chosen_tier = request.tier

            if chosen_tier is None:
                available_tiers = [
                    name for name, tier in inventory.tiers.items() if not tier.is_sold_out()
                ]
                chosen_tier = self.fan_arrivals.choose_tier(available_tiers)

            if chosen_tier is None:
                granted = 0
                tier_label = "none"
            else:
                tier = inventory.tiers[chosen_tier]
                granted = tier.sell(request.quantity)
                tier_label = chosen_tier

            result = BuyResult(identity=request.identity, tier=tier_label, granted=granted)
            results.append(result)

        return results
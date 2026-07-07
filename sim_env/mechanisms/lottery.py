"""
Randomized queue-position lottery: identities appearing during a
waiting-room window get one queue slot each, fixed by a one-time
random shuffle as soon as the window closes. Anyone arriving after
the window is appended to the end, in arrival order. Tier choice
is deferred until each identity is actually processed: fans without
an explicit choice pick from whatever's still available; the
designated scalper identity forfeits its turn if it isn't actively
requesting a tier at that exact moment.
"""

import numpy as np

from sim_env.mechanisms.base import AllocationMechanism, BuyResult


class WaitingRoomLottery(AllocationMechanism):

    def __init__(self, window_length, admit_per_tick, fan_arrivals, scalper_id, seed=None):
        self.window_length = window_length
        self.admit_per_tick = admit_per_tick
        self.fan_arrivals = fan_arrivals
        self.scalper_id = scalper_id
        self.rng = np.random.default_rng(seed)

        self.registered_identities = set()
        self.queue = []
        self.window_closed = False
        self.current_tier_choice = {}

    def start_new_round(self):
        self.registered_identities = set()
        self.queue = []
        self.window_closed = False
        self.current_tier_choice = {}

    def will_admit_next(self, identity):
        if not self.window_closed:
            return False

        return identity in self.queue[: self.admit_per_tick]

    def allocate(self, requests, inventory, tick):
        self.current_tier_choice = {}
        for request in requests:
            if request.tier is not None:
                self.current_tier_choice[request.identity] = request.tier

        if tick < self.window_length:
            for request in requests:
                self.registered_identities.add(request.identity)

            if tick == self.window_length - 1:
                self._finalize_queue()

            return []

        for request in requests:
            if request.identity not in self.registered_identities:
                self.registered_identities.add(request.identity)
                self.queue.append(request.identity)

        batch = self.queue[: self.admit_per_tick]
        self.queue = self.queue[self.admit_per_tick :]

        return self._process_batch(batch, inventory)

    def _finalize_queue(self):
        queue_order = list(self.registered_identities)
        self.rng.shuffle(queue_order)
        self.queue = queue_order
        self.window_closed = True

    def _process_batch(self, batch, inventory):
        results = []

        for identity in batch:
            chosen_tier = self.current_tier_choice.get(identity)

            if chosen_tier is None and identity != self.scalper_id:
                available_tiers = [
                    name for name, tier in inventory.tiers.items() if not tier.is_sold_out()
                ]
                chosen_tier = self.fan_arrivals.choose_tier(available_tiers)

            if chosen_tier is None:
                granted = 0
                tier_label = "none"
            else:
                tier = inventory.tiers[chosen_tier]
                granted = tier.sell(1)
                tier_label = chosen_tier

            results.append(BuyResult(identity=identity, tier=tier_label, granted=granted))

        return results
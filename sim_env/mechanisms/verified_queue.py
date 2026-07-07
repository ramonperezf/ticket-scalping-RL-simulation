"""
Combined layered mechanism: a randomized waiting-room queue (as in
WaitingRoomLottery), inventory released in waves over the round (as
in StaggeredRelease), a per-identity cap, and an identity
verification layer. Verification strength raises the cost of
acquiring additional adversary identities (handled by the
environment, not here) and, past a threshold, starts wrongly
rejecting a fraction of genuine fans before they even enter the
queue. Tracks enough round-level bookkeeping (fan attempts, false
positives, units granted by scalper vs. fans) to support the
defender's metrics.
"""

import numpy as np

from sim_env.mechanisms.base import AllocationMechanism, BuyResult


class VerifiedQueue(AllocationMechanism):

    def __init__(
        self,
        window_length,
        admit_per_tick,
        release_schedule,
        max_units_per_identity,
        verification_strength,
        fan_arrivals,
        scalper_ids,
        false_positive_threshold=0.5,
        max_false_positive_rate=0.4,
        seed=None,
    ):
        self.window_length = window_length
        self.admit_per_tick = admit_per_tick
        self.release_schedule = release_schedule
        self.max_units_per_identity = max_units_per_identity
        self.fan_arrivals = fan_arrivals
        self.scalper_ids = set(scalper_ids)
        self.rng = np.random.default_rng(seed)

        self.false_positive_rate = self._compute_false_positive_rate(
            verification_strength, false_positive_threshold, max_false_positive_rate
        )

        self.registered_identities = set()
        self.queue = []
        self.window_closed = False
        self.current_tier_choice = {}
        self.identity_totals = {}
        self.false_positive_rejections = 0
        self.total_fan_attempts = 0
        self.units_granted_by_scalper = {}
        self.units_granted_by_fans = {}

    def start_new_round(self):
        self.registered_identities = set()
        self.queue = []
        self.window_closed = False
        self.current_tier_choice = {}
        self.identity_totals = {}
        self.false_positive_rejections = 0
        self.total_fan_attempts = 0
        self.units_granted_by_scalper = {}
        self.units_granted_by_fans = {}

    def will_admit_next(self, identity):
        if not self.window_closed:
            return False

        return identity in self.queue[: self.admit_per_tick]

    def allocate(self, requests, inventory, tick):
        self.current_tier_choice = {}
        for request in requests:
            if request.tier is not None:
                self.current_tier_choice[request.identity] = request.tier

        surviving_requests = self._apply_verification_check(requests)

        if tick < self.window_length:
            for request in surviving_requests:
                self.registered_identities.add(request.identity)

            if tick == self.window_length - 1:
                self._finalize_queue()

            return []

        for request in surviving_requests:
            if request.identity not in self.registered_identities:
                self.registered_identities.add(request.identity)
                self.queue.append(request.identity)

        released_fraction = self._released_fraction(tick)

        batch = self.queue[: self.admit_per_tick]
        self.queue = self.queue[self.admit_per_tick :]

        return self._process_batch(batch, inventory, released_fraction)

    def _apply_verification_check(self, requests):
        surviving = []

        for request in requests:
            if request.identity in self.scalper_ids:
                surviving.append(request)
                continue

            if request.identity in self.registered_identities:
                surviving.append(request)
                continue

            self.total_fan_attempts += 1

            if self.rng.random() < self.false_positive_rate:
                self.false_positive_rejections += 1
                continue

            surviving.append(request)

        return surviving

    def _compute_false_positive_rate(self, strength, threshold, max_rate):
        if strength <= threshold:
            return 0.0

        ramp = (strength - threshold) / (1 - threshold)
        return ramp * max_rate

    def _released_fraction(self, tick):
        fraction = 0.0

        for release_tick, release_amount in self.release_schedule:
            if tick >= release_tick:
                fraction = release_amount

        return fraction

    def _finalize_queue(self):
        queue_order = list(self.registered_identities)
        self.rng.shuffle(queue_order)
        self.queue = queue_order
        self.window_closed = True

    def _process_batch(self, batch, inventory, released_fraction):
        results = []

        for identity in batch:
            result = self._process_identity(identity, inventory, released_fraction)
            results.append(result)

        return results

    def _process_identity(self, identity, inventory, released_fraction):
        already_granted = self.identity_totals.get(identity, 0)
        identity_room = self.max_units_per_identity - already_granted

        if identity_room <= 0:
            return BuyResult(identity=identity, tier="none", granted=0)

        chosen_tier = self.current_tier_choice.get(identity)

        if chosen_tier is None and identity not in self.scalper_ids:
            available_tiers = self._tiers_with_stock(inventory, released_fraction)
            chosen_tier = self.fan_arrivals.choose_tier(available_tiers)

        if chosen_tier is None:
            return BuyResult(identity=identity, tier="none", granted=0)

        tier = inventory.tiers[chosen_tier]
        released_units = int(tier.capacity * released_fraction)
        sellable_now = max(0, released_units - tier.sold)

        quantity_to_try = min(identity_room, sellable_now)
        granted = tier.sell(quantity_to_try) if quantity_to_try > 0 else 0

        self.identity_totals[identity] = already_granted + granted

        if granted > 0:
            bucket = self.units_granted_by_scalper if identity in self.scalper_ids else self.units_granted_by_fans
            bucket[chosen_tier] = bucket.get(chosen_tier, 0) + granted

        return BuyResult(identity=identity, tier=chosen_tier, granted=granted)

    def _tiers_with_stock(self, inventory, released_fraction):
        available = []

        for name, tier in inventory.tiers.items():
            released_units = int(tier.capacity * released_fraction)
            if released_units - tier.sold > 0:
                available.append(name)

        return available
"""
Represents a fixed, finite inventory of items split across tiers
(e.g. floor, lower bowl, upper bowl). Mechanisms draw down this
inventory; it never replenishes within a round.
"""

from dataclasses import dataclass, field


@dataclass
class Tier:
    """A single inventory tier with a name, total capacity, and units sold so far."""
    name: str
    capacity: int
    sold: int = 0

    def remaining(self) -> int:
        return self.capacity - self.sold

    def is_sold_out(self) -> bool:
        return self.remaining() <= 0

    def sell(self, quantity: int) -> int:
        """
        Attempt to sell `quantity` units. Returns the number actually sold
        (may be less than requested if remaining inventory is insufficient).
        Never sells a negative amount and never oversells.
        """
        if quantity < 0:
            raise ValueError(f"Cannot sell a negative quantity: {quantity}")

        actual = min(quantity, self.remaining())
        self.sold += actual
        return actual


@dataclass
class Inventory:
    """A collection of tiers representing the full inventory for one event/round."""
    tiers: dict[str, Tier] = field(default_factory=dict)

    @classmethod
    def from_capacities(cls, capacities: dict[str, int]) -> "Inventory":
        """Build an Inventory from a simple {tier_name: capacity} dict."""
        tiers = {name: Tier(name=name, capacity=cap) for name, cap in capacities.items()}
        return cls(tiers=tiers)

    def total_capacity(self) -> int:
        return sum(t.capacity for t in self.tiers.values())

    def total_sold(self) -> int:
        return sum(t.sold for t in self.tiers.values())

    def total_remaining(self) -> int:
        return sum(t.remaining() for t in self.tiers.values())

    def is_sold_out(self) -> bool:
        return self.total_remaining() <= 0

    def reset(self) -> None:
        """Reset all tiers to unsold. Used at the start of each new round."""
        for tier in self.tiers.values():
            tier.sold = 0
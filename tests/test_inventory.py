"""
Tests for sim_env/inventory.py.

These lock in the core guarantees the rest of the project depends on:
- inventory never oversells
- inventory never sells a negative amount
- capacity/sold/remaining bookkeeping is always consistent
- reset() actually returns everything to unsold
"""

import pytest

from sim_env.inventory import Tier, Inventory


# Tier tests

def test_tier_starts_unsold():
    tier = Tier(name="floor", capacity=100)
    assert tier.sold == 0
    assert tier.remaining() == 100
    assert not tier.is_sold_out()


def test_tier_sell_within_capacity():
    tier = Tier(name="floor", capacity=100)
    sold = tier.sell(30)
    assert sold == 30
    assert tier.sold == 30
    assert tier.remaining() == 70


def test_tier_sell_exact_remaining_sells_out():
    tier = Tier(name="floor", capacity=50)
    sold = tier.sell(50)
    assert sold == 50
    assert tier.remaining() == 0
    assert tier.is_sold_out()


def test_tier_sell_more_than_remaining_caps_at_remaining():
    """This is the 'partial sell' behavior flagged as intentional, not a bug."""
    tier = Tier(name="floor", capacity=10)
    sold = tier.sell(999)
    assert sold == 10
    assert tier.remaining() == 0
    assert tier.is_sold_out()


def test_tier_sell_after_sold_out_returns_zero():
    tier = Tier(name="floor", capacity=10)
    tier.sell(10)
    sold_again = tier.sell(5)
    assert sold_again == 0
    assert tier.remaining() == 0


def test_tier_sell_negative_quantity_raises():
    tier = Tier(name="floor", capacity=10)
    with pytest.raises(ValueError):
        tier.sell(-5)


def test_tier_sell_zero_is_a_noop():
    tier = Tier(name="floor", capacity=10)
    sold = tier.sell(0)
    assert sold == 0
    assert tier.remaining() == 10


# Inventory Tests

def test_inventory_from_capacities_builds_correct_tiers():
    inv = Inventory.from_capacities({"floor": 100, "upper_bowl": 500})
    assert set(inv.tiers.keys()) == {"floor", "upper_bowl"}
    assert inv.tiers["floor"].capacity == 100
    assert inv.tiers["upper_bowl"].capacity == 500
    assert inv.total_capacity() == 600
    assert inv.total_sold() == 0
    assert inv.total_remaining() == 600
    assert not inv.is_sold_out()


def test_inventory_total_sold_and_remaining_across_tiers():
    inv = Inventory.from_capacities({"floor": 100, "upper_bowl": 500})
    inv.tiers["floor"].sell(40)
    inv.tiers["upper_bowl"].sell(500)

    assert inv.total_sold() == 540
    assert inv.total_remaining() == 60
    assert not inv.is_sold_out()
    assert inv.tiers["upper_bowl"].is_sold_out()


def test_inventory_is_sold_out_only_when_all_tiers_exhausted():
    inv = Inventory.from_capacities({"floor": 10, "upper_bowl": 10})
    inv.tiers["floor"].sell(10)
    assert not inv.is_sold_out()

    inv.tiers["upper_bowl"].sell(10)
    assert inv.is_sold_out()


def test_inventory_reset_clears_all_tiers():
    inv = Inventory.from_capacities({"floor": 100, "upper_bowl": 500})
    inv.tiers["floor"].sell(50)
    inv.tiers["upper_bowl"].sell(500)
    assert inv.is_sold_out() is False

    inv.reset()

    assert inv.total_sold() == 0
    assert inv.total_remaining() == inv.total_capacity()
    for tier in inv.tiers.values():
        assert tier.sold == 0
        assert not tier.is_sold_out()


def test_empty_inventory_is_trivially_sold_out():
    """An inventory with no tiers at all has zero remaining, which counts as sold out."""
    inv = Inventory()
    assert inv.total_capacity() == 0
    assert inv.total_remaining() == 0
    assert inv.is_sold_out()
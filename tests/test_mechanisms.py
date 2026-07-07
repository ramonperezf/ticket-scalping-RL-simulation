"""
Tests for the allocation mechanisms.

Currently covers FCFSQueue. As lottery and staggered_caps are
added, their tests get appended to this same file rather than
one file per mechanism, since they'll share a lot of the same
setup (building an Inventory, a batch of BuyRequests).
"""

import pytest

from sim_env.inventory import Inventory
from sim_env.mechanisms.base import BuyRequest
from sim_env.mechanisms.fcfs_queue import FCFSQueue


def build_inventory():
    return Inventory.from_capacities({"floor": 10, "upper_bowl": 20})


def test_single_request_within_capacity_is_fully_granted():
    inventory = build_inventory()
    queue = FCFSQueue(seed=1)

    requests = [BuyRequest(identity="fan_1", tier="floor", quantity=3)]
    results = queue.allocate(requests, inventory, tick=0)

    assert len(results) == 1
    assert results[0].identity == "fan_1"
    assert results[0].tier == "floor"
    assert results[0].granted == 3
    assert inventory.tiers["floor"].sold == 3


def test_every_request_gets_a_result_even_if_denied():
    inventory = Inventory.from_capacities({"floor": 5})
    queue = FCFSQueue(seed=1)

    requests = [
        BuyRequest(identity="fan_1", tier="floor", quantity=5),
        BuyRequest(identity="fan_2", tier="floor", quantity=5),
    ]
    results = queue.allocate(requests, inventory, tick=0)

    assert len(results) == 2

    total_granted = sum(result.granted for result in results)
    assert total_granted == 5

    grants = {result.identity: result.granted for result in results}
    assert 0 in grants.values()


def test_requests_are_served_until_tier_runs_out():
    inventory = Inventory.from_capacities({"floor": 10})
    queue = FCFSQueue(seed=1)

    requests = [
        BuyRequest(identity="fan_1", tier="floor", quantity=4),
        BuyRequest(identity="fan_2", tier="floor", quantity=4),
        BuyRequest(identity="fan_3", tier="floor", quantity=4),
    ]
    results = queue.allocate(requests, inventory, tick=0)

    total_granted = sum(result.granted for result in results)
    assert total_granted == 10
    assert inventory.tiers["floor"].is_sold_out()


def test_separate_tiers_do_not_interfere_with_each_other():
    inventory = build_inventory()
    queue = FCFSQueue(seed=1)

    requests = [
        BuyRequest(identity="fan_1", tier="floor", quantity=10),
        BuyRequest(identity="fan_2", tier="upper_bowl", quantity=20),
    ]
    results = queue.allocate(requests, inventory, tick=0)

    grants = {result.identity: result.granted for result in results}
    assert grants["fan_1"] == 10
    assert grants["fan_2"] == 20
    assert inventory.tiers["floor"].is_sold_out()
    assert inventory.tiers["upper_bowl"].is_sold_out()


def test_empty_request_list_returns_empty_results():
    inventory = build_inventory()
    queue = FCFSQueue(seed=1)

    results = queue.allocate([], inventory, tick=0)

    assert results == []
    assert inventory.total_sold() == 0


def test_allocation_is_reproducible_with_a_fixed_seed():
    requests = [
        BuyRequest(identity=f"fan_{i}", tier="floor", quantity=1)
        for i in range(10)
    ]

    inventory_one = Inventory.from_capacities({"floor": 5})
    queue_one = FCFSQueue(seed=99)
    results_one = queue_one.allocate(list(requests), inventory_one, tick=0)

    inventory_two = Inventory.from_capacities({"floor": 5})
    queue_two = FCFSQueue(seed=99)
    results_two = queue_two.allocate(list(requests), inventory_two, tick=0)

    grants_one = [(result.identity, result.granted) for result in results_one]
    grants_two = [(result.identity, result.granted) for result in results_two]

    assert grants_one == grants_two


def test_shuffling_does_not_mutate_the_caller_list():
    inventory = build_inventory()
    queue = FCFSQueue(seed=1)

    original_requests = [
        BuyRequest(identity="fan_1", tier="floor", quantity=1),
        BuyRequest(identity="fan_2", tier="floor", quantity=1),
        BuyRequest(identity="fan_3", tier="floor", quantity=1),
    ]
    identities_before = [request.identity for request in original_requests]

    queue.allocate(original_requests, inventory, tick=0)

    identities_after = [request.identity for request in original_requests]
    assert identities_before == identities_after
"""
Tests for sim_env/participants.py.

These lock in the decay math (deterministic, no randomness),
the logit-derived tier preferences, the constructor's input
validation, and the statistical behavior of the random arrival
and tier-assignment steps using fixed seeds for reproducibility.
"""

import math

import pytest

from sim_env.participants import FanArrivals


# Constructor validation tests

def test_rejects_zero_opening_rate():
    with pytest.raises(ValueError):
        FanArrivals(
            opening_rate=0,
            falloff_rate=0.1,
            face_prices={"floor": 100},
            price_sensitivity=0.01,
        )


def test_rejects_negative_opening_rate():
    with pytest.raises(ValueError):
        FanArrivals(
            opening_rate=-5,
            falloff_rate=0.1,
            face_prices={"floor": 100},
            price_sensitivity=0.01,
        )


def test_rejects_negative_falloff_rate():
    with pytest.raises(ValueError):
        FanArrivals(
            opening_rate=100,
            falloff_rate=-0.1,
            face_prices={"floor": 100},
            price_sensitivity=0.01,
        )


def test_allows_zero_falloff_rate():
    fans = FanArrivals(
        opening_rate=100,
        falloff_rate=0,
        face_prices={"floor": 100},
        price_sensitivity=0.01,
    )
    assert fans.rate_at(0) == fans.rate_at(50)


def test_rejects_negative_price_sensitivity():
    with pytest.raises(ValueError):
        FanArrivals(
            opening_rate=100,
            falloff_rate=0.1,
            face_prices={"floor": 100},
            price_sensitivity=-0.01,
        )


def test_allows_zero_price_sensitivity():
    fans = FanArrivals(
        opening_rate=100,
        falloff_rate=0.1,
        face_prices={"floor": 200, "upper_bowl": 50},
        price_sensitivity=0,
    )
    assert fans.tier_preferences["floor"] == pytest.approx(0.5)
    assert fans.tier_preferences["upper_bowl"] == pytest.approx(0.5)


# Tier preference derivation tests

def test_tier_preferences_sum_to_one():
    fans = FanArrivals(
        opening_rate=100,
        falloff_rate=0.1,
        face_prices={"floor": 300, "lower_bowl": 150, "upper_bowl": 60},
        price_sensitivity=0.02,
    )
    total = sum(fans.tier_preferences.values())
    assert total == pytest.approx(1.0)


def test_cheaper_tier_gets_higher_preference():
    fans = FanArrivals(
        opening_rate=100,
        falloff_rate=0.1,
        face_prices={"floor": 300, "upper_bowl": 60},
        price_sensitivity=0.02,
    )
    assert fans.tier_preferences["upper_bowl"] > fans.tier_preferences["floor"]


def test_higher_price_sensitivity_sharpens_the_preference_gap():
    low_sensitivity_fans = FanArrivals(
        opening_rate=100,
        falloff_rate=0.1,
        face_prices={"floor": 300, "upper_bowl": 60},
        price_sensitivity=0.001,
    )
    high_sensitivity_fans = FanArrivals(
        opening_rate=100,
        falloff_rate=0.1,
        face_prices={"floor": 300, "upper_bowl": 60},
        price_sensitivity=0.05,
    )

    low_gap = (
        low_sensitivity_fans.tier_preferences["upper_bowl"]
        - low_sensitivity_fans.tier_preferences["floor"]
    )
    high_gap = (
        high_sensitivity_fans.tier_preferences["upper_bowl"]
        - high_sensitivity_fans.tier_preferences["floor"]
    )

    assert high_gap > low_gap


def test_equal_prices_produce_equal_preferences():
    fans = FanArrivals(
        opening_rate=100,
        falloff_rate=0.1,
        face_prices={"floor": 100, "lower_bowl": 100, "upper_bowl": 100},
        price_sensitivity=0.02,
    )
    preferences = list(fans.tier_preferences.values())
    assert preferences[0] == pytest.approx(preferences[1])
    assert preferences[1] == pytest.approx(preferences[2])


# Rate math tests

def test_rate_at_zero_equals_opening_rate():
    fans = FanArrivals(
        opening_rate=200,
        falloff_rate=0.05,
        face_prices={"floor": 100},
        price_sensitivity=0.01,
    )
    assert fans.rate_at(0) == pytest.approx(200)


def test_rate_decreases_over_time():
    fans = FanArrivals(
        opening_rate=200,
        falloff_rate=0.05,
        face_prices={"floor": 100},
        price_sensitivity=0.01,
    )
    early_rate = fans.rate_at(1)
    late_rate = fans.rate_at(50)
    assert late_rate < early_rate


def test_rate_matches_exponential_formula_directly():
    opening_rate = 150
    falloff_rate = 0.1
    fans = FanArrivals(
        opening_rate=opening_rate,
        falloff_rate=falloff_rate,
        face_prices={"floor": 100},
        price_sensitivity=0.01,
    )

    tick = 10
    expected = opening_rate * math.exp(-falloff_rate * tick)

    assert fans.rate_at(tick) == pytest.approx(expected)


def test_rate_approaches_zero_far_into_the_tail():
    fans = FanArrivals(
        opening_rate=200,
        falloff_rate=0.5,
        face_prices={"floor": 100},
        price_sensitivity=0.01,
    )
    assert fans.rate_at(1000) == pytest.approx(0, abs=1e-6)


# Arrival sampling tests

def test_draw_arrivals_is_reproducible_with_a_fixed_seed():
    fans_one = FanArrivals(
        opening_rate=100,
        falloff_rate=0.1,
        face_prices={"floor": 100},
        price_sensitivity=0.01,
        seed=42,
    )
    fans_two = FanArrivals(
        opening_rate=100,
        falloff_rate=0.1,
        face_prices={"floor": 100},
        price_sensitivity=0.01,
        seed=42,
    )

    sequence_one = [fans_one.draw_arrivals(tick) for tick in range(10)]
    sequence_two = [fans_two.draw_arrivals(tick) for tick in range(10)]

    assert sequence_one == sequence_two


def test_draw_arrivals_returns_a_plain_int():
    fans = FanArrivals(
        opening_rate=100,
        falloff_rate=0.1,
        face_prices={"floor": 100},
        price_sensitivity=0.01,
        seed=1,
    )
    result = fans.draw_arrivals(0)
    assert isinstance(result, int)


def test_draw_arrivals_average_roughly_matches_rate_over_many_draws():
    fans = FanArrivals(
        opening_rate=100,
        falloff_rate=0,
        face_prices={"floor": 100},
        price_sensitivity=0.01,
        seed=7,
    )

    draws = [fans.draw_arrivals(0) for _ in range(2000)]
    average_draw = sum(draws) / len(draws)

    assert average_draw == pytest.approx(100, rel=0.1)


# Tier assignment tests

def test_assign_tiers_with_zero_arrivals_returns_all_zero():
    fans = FanArrivals(
        opening_rate=100,
        falloff_rate=0.1,
        face_prices={"floor": 300, "upper_bowl": 60},
        price_sensitivity=0.02,
    )

    result = fans.assign_tiers(0)

    assert result == {"floor": 0, "upper_bowl": 0}


def test_assign_tiers_counts_sum_to_num_arrivals():
    fans = FanArrivals(
        opening_rate=100,
        falloff_rate=0.1,
        face_prices={"floor": 300, "upper_bowl": 60},
        price_sensitivity=0.02,
        seed=3,
    )

    result = fans.assign_tiers(500)

    assert sum(result.values()) == 500


def test_assign_tiers_roughly_matches_derived_preferences():
    fans = FanArrivals(
        opening_rate=100,
        falloff_rate=0.1,
        face_prices={"floor": 300, "upper_bowl": 60},
        price_sensitivity=0.02,
        seed=11,
    )

    result = fans.assign_tiers(5000)

    expected_share = fans.tier_preferences["upper_bowl"]
    actual_share = result["upper_bowl"] / 5000

    assert actual_share == pytest.approx(expected_share, abs=0.05)


def test_assign_tiers_with_single_tier_sends_everyone_there():
    fans = FanArrivals(
        opening_rate=100,
        falloff_rate=0.1,
        face_prices={"only_tier": 100},
        price_sensitivity=0.02,
    )

    result = fans.assign_tiers(200)

    assert result == {"only_tier": 200}


# Full composition tests

def test_arrivals_at_tick_returns_counts_for_every_tier():
    fans = FanArrivals(
        opening_rate=200,
        falloff_rate=0.05,
        face_prices={"floor": 300, "upper_bowl": 60},
        price_sensitivity=0.02,
        seed=5,
    )

    result = fans.arrivals_at_tick(0)

    assert set(result.keys()) == {"floor", "upper_bowl"}
    assert all(count >= 0 for count in result.values())


def test_arrivals_at_tick_is_reproducible_with_a_fixed_seed():
    fans_one = FanArrivals(
        opening_rate=200,
        falloff_rate=0.05,
        face_prices={"floor": 300, "upper_bowl": 60},
        price_sensitivity=0.02,
        seed=9,
    )
    fans_two = FanArrivals(
        opening_rate=200,
        falloff_rate=0.05,
        face_prices={"floor": 300, "upper_bowl": 60},
        price_sensitivity=0.02,
        seed=9,
    )

    results_one = [fans_one.arrivals_at_tick(tick) for tick in range(5)]
    results_two = [fans_two.arrivals_at_tick(tick) for tick in range(5)]

    assert results_one == results_two
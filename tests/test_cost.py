from decimal import Decimal

import pytest

from llm_cost import ModelPrice, UnknownModelError, estimate_cost


def test_input_and_output_cost():
    cost = estimate_cost("claude-opus-5-5", 1_000_000, 500_000)
    assert cost.input_cost == Decimal("4")
    assert cost.output_cost == Decimal("10")
    assert cost.total == Decimal("14")
    assert cost.long_context is False


def test_cache_tokens_are_billed_separately():
    cost = estimate_cost(
        "claude-sonnet-4-6",
        input_tokens=0,
        cache_read_tokens=1_000_000,
        cache_write_tokens=1_000_000,
    )
    assert cost.cache_read_cost == Decimal("0.3")
    assert cost.cache_write_cost == Decimal("3.75")
    assert cost.total == Decimal("4.05")


def test_long_context_tier_applies_above_threshold():
    below = estimate_cost("claude-haiku-5-5", 100_000, 1_000)
    above = estimate_cost("claude-haiku-5-5", 100_001, 1_000)
    assert below.long_context is False
    assert below.input_cost == Decimal("0.01")
    assert above.long_context is True
    assert above.input_cost == Decimal("100001") * Decimal("0.50") / Decimal(1_000_000)
    assert above.output_cost == Decimal("0.0025")


def test_cached_tokens_count_towards_long_context_threshold():
    cost = estimate_cost("claude-haiku-5-5", 10, cache_read_tokens=100_000)
    assert cost.long_context is True
    # Cache reads are scaled by the same factor as the input price (0.50 / 0.10 = 5x).
    assert cost.cache_read_cost == Decimal("100000") * Decimal("0.05") / Decimal(1_000_000)


def test_accepts_model_price_directly():
    price = ModelPrice("acme", "m", Decimal("1"), Decimal("2"))
    cost = estimate_cost(price, 2_000_000, 1_000_000)
    assert cost.model == "m"
    assert cost.total == Decimal("4")


def test_custom_price_table():
    prices = {"m": ModelPrice("acme", "m", Decimal("1"), Decimal("1"))}
    assert estimate_cost("m", 1_000_000, prices=prices).total == Decimal("1")
    with pytest.raises(UnknownModelError):
        estimate_cost("claude-opus-5-5", 1, prices=prices)


@pytest.mark.parametrize("bad", [-1, 1.5, True, "10"])
def test_rejects_invalid_token_counts(bad):
    with pytest.raises(ValueError, match="non-negative integer"):
        estimate_cost("claude-opus-5-5", bad)


def test_to_dict_is_json_friendly():
    data = estimate_cost("claude-opus-5-5", 1000, 1000).to_dict()
    assert data["total"] == pytest.approx(0.024)
    assert data["model"] == "claude-opus-5-5"
    assert isinstance(data["input_cost"], float)


def test_float_prices_work_end_to_end():
    cost = estimate_cost(ModelPrice("acme", "m", 1.5, 2.0), 1_000_000, 1_000_000)
    assert cost.total == Decimal("3.5")


def test_long_tier_cache_rates_with_free_base_input():
    price = ModelPrice("acme", "m", 0, 1, long_input_threshold=10, long_input=1, long_output=2)
    cost = estimate_cost(price, 0, cache_read_tokens=1_000_000, cache_write_tokens=1_000_000)
    assert cost.long_context is True
    assert cost.cache_read_cost == Decimal("0.1")
    assert cost.cache_write_cost == Decimal("1.25")


def test_one_hour_cache_write_costs_twice_the_input_price():
    five = estimate_cost("claude-opus-5-5", 0, cache_write_tokens=1_000_000)
    hour = estimate_cost("claude-opus-5-5", 0, cache_write_tokens=1_000_000, cache_ttl="1h")
    assert five.cache_write_cost == Decimal("5")
    assert hour.cache_write_cost == Decimal("8")
    assert hour.cache_ttl == "1h"
    assert hour.to_dict()["cache_ttl"] == "1h"


def test_explicit_one_hour_price_overrides_default():
    price = ModelPrice("acme", "x", "1", "2", cache_write_1h="3")
    cost = estimate_cost(price, 0, cache_write_tokens=1_000_000, cache_ttl="1h")
    assert cost.cache_write_cost == Decimal("3")


def test_batch_halves_every_token_type():
    kw = {"cache_read_tokens": 1_000_000, "cache_write_tokens": 1_000_000}
    full = estimate_cost("claude-opus-5-5", 1_000_000, 1_000_000, **kw)
    half = estimate_cost("claude-opus-5-5", 1_000_000, 1_000_000, batch=True, **kw)
    assert half.input_cost == full.input_cost / 2
    assert half.output_cost == full.output_cost / 2
    assert half.cache_read_cost == full.cache_read_cost / 2
    assert half.cache_write_cost == full.cache_write_cost / 2
    assert half.total == Decimal("29.2") / 2
    assert half.batch is True and full.batch is False


def test_batch_stacks_with_long_context_and_one_hour_cache():
    cost = estimate_cost(
        "claude-haiku-5-5",
        100_001,
        1_000_000,
        cache_write_tokens=1_000_000,
        cache_ttl="1h",
        batch=True,
    )
    assert cost.long_context is True
    assert cost.output_cost == Decimal("1.25")  # 2.50 long-tier output, halved
    assert cost.cache_write_cost == Decimal("0.5")  # 2x the 0.50 long-tier input, halved


def test_long_tier_one_hour_write_with_free_base_input():
    price = ModelPrice(
        "acme", "x", "0", "1", long_input_threshold=10, long_input="1", long_output="2"
    )
    cost = estimate_cost(price, 11, cache_write_tokens=1_000_000, cache_ttl="1h")
    assert cost.cache_write_cost == Decimal("2")


@pytest.mark.parametrize("kwargs", [{"cache_ttl": "2h"}, {"cache_ttl": None}, {"batch": 1}])
def test_rejects_bad_ttl_and_batch(kwargs):
    with pytest.raises(ValueError):
        estimate_cost("claude-opus-5-5", 1, **kwargs)


def test_long_tier_keeps_explicit_cache_prices_with_free_base_input():
    price = ModelPrice(
        "acme",
        "x",
        "0",
        "1",
        cache_read="0.3",
        cache_write_1h="5",
        long_input_threshold=10,
        long_input="1",
        long_output="2",
    )
    kw = {"cache_read_tokens": 1_000_000, "cache_write_tokens": 1_000_000}
    hour = estimate_cost(price, 11, cache_ttl="1h", **kw)
    five = estimate_cost(price, 11, **kw)
    assert hour.cache_read_cost == Decimal("0.3")
    assert hour.cache_write_cost == Decimal("5")
    assert five.cache_write_cost == Decimal("1.25")  # no explicit 5m price: derived

"""Cost calculation from token counts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal

from llm_cost.pricing import (
    BATCH_MULTIPLIER,
    CACHE_READ_MULTIPLIER,
    CACHE_WRITE_1H_MULTIPLIER,
    CACHE_WRITE_MULTIPLIER,
    ModelPrice,
    get_price,
)

_MILLION = Decimal(1_000_000)
CACHE_TTLS = ("5m", "1h")


@dataclass(frozen=True)
class CostBreakdown:
    """Cost of one request in USD, split by token type."""

    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    input_cost: Decimal
    output_cost: Decimal
    cache_read_cost: Decimal
    cache_write_cost: Decimal
    long_context: bool
    cache_ttl: str = "5m"
    batch: bool = False

    @property
    def total(self) -> Decimal:
        return self.input_cost + self.output_cost + self.cache_read_cost + self.cache_write_cost

    def to_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "input_cost": float(self.input_cost),
            "output_cost": float(self.output_cost),
            "cache_read_cost": float(self.cache_read_cost),
            "cache_write_cost": float(self.cache_write_cost),
            "total": float(self.total),
            "long_context": self.long_context,
            "cache_ttl": self.cache_ttl,
            "batch": self.batch,
        }


def estimate_cost(
    model: str | ModelPrice,
    input_tokens: int,
    output_tokens: int = 0,
    *,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_ttl: str = "5m",
    batch: bool = False,
    prices: Mapping[str, ModelPrice] | None = None,
) -> CostBreakdown:
    """Compute the cost of a request.

    ``input_tokens`` is the uncached part of the prompt, as reported by the API's
    ``usage.input_tokens``; cache reads and writes are billed separately.
    ``cache_ttl`` (``"5m"`` or ``"1h"``) picks the cache write price, and ``batch``
    applies the batch API discount (half price on every token type).
    """
    if cache_ttl not in CACHE_TTLS:
        raise ValueError(f"cache_ttl must be one of {', '.join(CACHE_TTLS)}, got {cache_ttl!r}")
    if not isinstance(batch, bool):
        raise ValueError(f"batch must be a bool, got {batch!r}")
    for name, value in (
        ("input_tokens", input_tokens),
        ("output_tokens", output_tokens),
        ("cache_read_tokens", cache_read_tokens),
        ("cache_write_tokens", cache_write_tokens),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")

    price = model if isinstance(model, ModelPrice) else get_price(model, prices)
    in_rate, out_rate = price.input, price.output
    one_hour = cache_ttl == "1h"
    cache_read_rate = price.effective_cache_read
    cache_write_rate = price.effective_cache_write_1h if one_hour else price.effective_cache_write

    prompt_tokens = input_tokens + cache_read_tokens + cache_write_tokens
    long_context = (
        price.long_input_threshold is not None and prompt_tokens > price.long_input_threshold
    )
    if long_context:
        assert price.long_input is not None and price.long_output is not None
        # Cache prices follow the input price into the long tier.
        if price.input:
            scale = price.long_input / price.input
            cache_read_rate *= scale
            cache_write_rate *= scale
        else:
            # Nothing to scale from: keep explicit cache prices, derive the rest from the tier.
            if price.cache_read is None:
                cache_read_rate = price.long_input * CACHE_READ_MULTIPLIER
            if (price.cache_write_1h if one_hour else price.cache_write) is None:
                write_multiplier = CACHE_WRITE_1H_MULTIPLIER if one_hour else CACHE_WRITE_MULTIPLIER
                cache_write_rate = price.long_input * write_multiplier
        in_rate, out_rate = price.long_input, price.long_output

    if batch:
        in_rate *= BATCH_MULTIPLIER
        out_rate *= BATCH_MULTIPLIER
        cache_read_rate *= BATCH_MULTIPLIER
        cache_write_rate *= BATCH_MULTIPLIER

    return CostBreakdown(
        model=price.model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        input_cost=input_tokens * in_rate / _MILLION,
        output_cost=output_tokens * out_rate / _MILLION,
        cache_read_cost=cache_read_tokens * cache_read_rate / _MILLION,
        cache_write_cost=cache_write_tokens * cache_write_rate / _MILLION,
        long_context=long_context,
        cache_ttl=cache_ttl,
        batch=batch,
    )

"""Estimate what a Claude request cost from the token counts it reports.

Prices are US dollars per million tokens at Anthropic's standard API rates
(update them here if they change). The result is an estimate: it doesn't
account for fallback credits, batch discounts or fast-mode pricing.
"""

from dataclasses import dataclass

# Writing to the 5-minute prompt cache costs 1.25x the input price.
CACHE_WRITE_MULTIPLIER = 1.25
# Some models charge a higher rate for the whole request once the prompt
# (input plus cached input tokens) is longer than this.
LONG_PROMPT_TOKENS = 100_000


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    long_prompt: "Price | None" = None  # rates for prompts over LONG_PROMPT_TOKENS


PRICES: dict[str, Price] = {
    "claude-haiku-5-5": Price(
        input=0.10, output=0.50, cache_read=0.01, long_prompt=Price(input=0.50, output=2.50, cache_read=0.05)
    ),
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_read=0.20),
    "claude-opus-5": Price(input=5.00, output=25.00, cache_read=0.50),
    "claude-opus-4-8": Price(input=5.00, output=25.00, cache_read=0.50),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_read=0.10),
    "claude-sonnet-5": Price(input=2.00, output=10.00, cache_read=0.20),
}


def _tokens(usage, field: str) -> int:
    return getattr(usage, field, None) or 0


def usage_summary(usage) -> dict[str, int]:
    """The token counts worth reporting, with missing counts as 0."""
    return {
        "input_tokens": _tokens(usage, "input_tokens"),
        "output_tokens": _tokens(usage, "output_tokens"),
        "cache_creation_input_tokens": _tokens(usage, "cache_creation_input_tokens"),
        "cache_read_input_tokens": _tokens(usage, "cache_read_input_tokens"),
    }


def _cost(price: Price, usage) -> float:
    prompt_tokens = sum(
        _tokens(usage, f) for f in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )
    if price.long_prompt is not None and prompt_tokens > LONG_PROMPT_TOKENS:
        price = price.long_prompt
    return (
        _tokens(usage, "input_tokens") * price.input
        + _tokens(usage, "cache_creation_input_tokens") * price.input * CACHE_WRITE_MULTIPLIER
        + _tokens(usage, "cache_read_input_tokens") * price.cache_read
        + _tokens(usage, "output_tokens") * price.output
    ) / 1_000_000


def estimate_cost_usd(usage, model: str) -> float | None:
    """Estimated cost of one response, or None if a model's price is unknown.

    When a fallback model took over, `usage.iterations` lists each model's
    tokens separately, and each part is priced at that model's rates.
    """
    parts = [(it.model, it) for it in (getattr(usage, "iterations", None) or []) if getattr(it, "model", None)]
    if not parts:
        parts = [(model, usage)]

    total = 0.0
    for part_model, part_usage in parts:
        price = PRICES.get(part_model)
        if price is None:
            return None
        total += _cost(price, part_usage)
    return round(total, 6)

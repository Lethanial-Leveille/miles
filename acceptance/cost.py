"""What a run cost, from the usage the API reported, at list prices.

Dollars per million tokens: (input, output, cache read, cache write 5 minute),
read from acceptance/prices.toml (list prices as of Nov 2026). src/config.py MODEL_PRICES_PER_MTOK is the
app's own copy; the runner never imports src/, so this table is kept here on
purpose and the two are updated by hand.
"""
import re

from . import prices

# The table lives in prices.toml, shared with the metering proxy.
PRICES = {model: tuple(r / 1_000_000 for r in rates) for model, rates in prices.load().items()}
# The API may return a dated id (claude-haiku-4-5-20251001); the table is keyed
# by the alias, and the one dated Sonnet id the spec names maps to it too.
_DATED = re.compile(r"-\d{8}$")
_FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")

# A model nobody priced is charged at the highest rate of each column, so the
# estimate errs high and the cap trips early, never late.
HIGHEST = tuple(max(rates[i] for rates in PRICES.values()) for i in range(4))


def rates_for(model):
    """(rates, estimated). estimated is True when the model is not in the table."""
    name = _DATED.sub("", model or "")
    if name in PRICES:
        return PRICES[name], False
    return HIGHEST, True


def model_cost(model, counts):
    rates, estimated = rates_for(model)
    dollars = sum(int(counts.get(f, 0) or 0) * rate for f, rate in zip(_FIELDS, rates)) / 1_000_000
    return dollars, estimated


def total(models):
    """(dollars, names of models priced at list, names priced as an estimate)."""
    dollars, known, guessed = 0.0, [], []
    for model, counts in sorted(models.items()):
        part, estimated = model_cost(model, counts)
        dollars += part
        (guessed if estimated else known).append(model or "unknown")
    return dollars, known, guessed


def line(models):
    """The cost line a report ends with."""
    dollars, known, guessed = total(models)
    if guessed:
        return (f"  cost ${dollars:.3f} estimated at the highest list prices: "
                f"no price for {', '.join(guessed)}")
    if not known:
        return "  cost $0.000 (no model usage counted)"
    return f"  cost ${dollars:.3f} at list prices ({', '.join(known)})"

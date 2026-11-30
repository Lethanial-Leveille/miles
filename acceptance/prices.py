"""List prices from acceptance/prices.toml, in integer microdollars.

A price of P dollars per million tokens is P microdollars per token, so a cost
is tokens * P rounded up to a whole microdollar. Money is never a float here.
"""
import re
import tomllib
from decimal import Decimal
from pathlib import Path

PRICES_FILE = Path(__file__).resolve().parent / "prices.toml"
FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
CACHE_1H_FIELD = "cache_write_1h_tokens"     # the part of cache_creation_input_tokens written with a 1 hour TTL
_KEYS = ("input", "output", "cache_read", "cache_write")
_DATED = re.compile(r"-\d{8}$")


class PriceError(Exception):
    pass


def load(path=PRICES_FILE):
    """{model: (input, output, cache read, cache write)} in microdollars per
    million tokens (the dollar price times a million, exact)."""
    try:
        data = tomllib.loads(Path(path).read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise PriceError(f"price file unreadable: {type(exc).__name__}")
    table = {}
    for model, row in data.get("models", {}).items():
        if set(row) != set(_KEYS) or not all(isinstance(row[k], (int, float)) and row[k] >= 0 for k in _KEYS):
            raise PriceError(f"price for {model} needs exactly {', '.join(_KEYS)}")
        table[model] = tuple(int(Decimal(str(row[k])) * 1_000_000) for k in _KEYS)
    if not table:
        raise PriceError("no prices")
    return table


def lookup(table, model):
    """The rates for a model id (a dated id maps to its alias), or None."""
    if not isinstance(model, str):
        return None
    return table.get(_DATED.sub("", model))


def tokens_cost(rates, counts):
    """Microdollars for token counts, each field at its price, rounded up once.
    Cache writes with a 1 hour TTL cost twice the input price, not the 5 minute
    cache write price."""
    total = sum(int(counts.get(f, 0) or 0) * rate for f, rate in zip(FIELDS, rates))
    written = int(counts.get("cache_creation_input_tokens", 0) or 0)
    hour = min(int(counts.get(CACHE_1H_FIELD, 0) or 0), written)
    total += hour * (max(2 * rates[0], rates[3]) - rates[3])
    return -(-total // 1_000_000)


def worst_case(rates, request_bytes, max_tokens):
    """The most a call can cost: the request counted by length (bytes / 3,
    rounded up) at the dearest way input can be billed (the input price, the
    5 minute cache write price or the 1 hour cache write price, 2x input),
    plus max_tokens at the output price."""
    input_tokens = -(-request_bytes // 3)
    input_rate = max(rates[0], rates[3], 2 * rates[0])
    return -(-(input_tokens * input_rate + max_tokens * rates[1]) // 1_000_000)

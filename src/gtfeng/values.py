# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Jiayu Feng
"""How two values are compared.

GT-FENG asks whether an answer A equals a documented rule's gold value G. Values can be numbers, Booleans,
strings, or sets, so each value is first turned into a comparison key, and two values are equal when their keys
are equal.
"""
from __future__ import annotations

from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal

import pandas as pd

COLLECTIONS = (list, tuple, set, frozenset)
ROUNDING = {"half_even": ROUND_HALF_EVEN, "half_up": ROUND_HALF_UP}


def is_missing(value) -> bool:
    """True for an empty cell: None, NaN, pd.NA, or NaT. Collections are never missing as a whole."""
    if isinstance(value, COLLECTIONS):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def round_number(number: float, decimals: int, rounding: str = "half_even") -> float:
    """Round a number to `decimals` places as written in decimal: "half_even" (Python's round) or "half_up"
    (2.5 -> 3, the usual rounding of published tables)."""
    if rounding not in ROUNDING:
        raise ValueError(f'rounding must be "half_even" or "half_up", got {rounding!r}')
    if rounding == "half_even":
        return round(number, decimals)
    step = Decimal(1).scaleb(-decimals)
    return float(Decimal(repr(number)).quantize(step, rounding=ROUNDING[rounding]))


def normalize(value, decimals: int | None = None, rounding: str = "half_even"):
    """Return the comparison key of a value, or None when the value is missing.

    - Booleans are compared exactly (True is not the number 1).
    - Numbers are compared as floats (so 205 equals 205.0). With `decimals`, they are first rounded to that many
      places; `rounding="half_up"` rounds 40.5 to 41, the default "half_even" rounds it to 40.
    - Lists, tuples, and sets are compared as sets (order and repeats do not matter). A collection with a
      missing member counts as missing.
    - Anything else is compared as text.
    """
    if is_missing(value):
        return None
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        number = float(value)
        return ("number", round_number(number, decimals, rounding) if decimals is not None else number)
    if isinstance(value, COLLECTIONS):
        members = [normalize(item, decimals, rounding) for item in value]
        return None if None in members else ("set", frozenset(members))
    return ("text", str(value))

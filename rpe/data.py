"""Demonstration subsets for the data-scaling axis."""

from __future__ import annotations

import random

TOTAL_PUSHT_EPISODES = 206


def demo_subset(n: int, seed: int = 0, total: int = TOTAL_PUSHT_EPISODES) -> list[int]:
    """A fixed random subset of ``n`` episode indices out of ``total``.

    The indices are the first ``n`` of one seeded shuffle, so for a given seed a smaller subset is
    always contained in a larger one (nested). Moving right on the scaling curve therefore only *adds*
    demonstrations; it never swaps them. A private ``random.Random`` keeps the shuffle independent of
    any global RNG state.
    """
    if not 0 < n <= total:
        raise ValueError(f"n must be in [1, {total}], got {n}")
    order = list(range(total))
    random.Random(seed).shuffle(order)
    return sorted(order[:n])

"""Deterministic, auditable token-level robustness attacks."""

from __future__ import annotations

import random
from typing import Iterable


def _positions(length: int, rate: float, seed: int) -> list[int]:
    if not 0 <= rate <= 1:
        raise ValueError("Attack rate must be between 0 and 1.")
    count = min(length, max(0, round(length * rate)))
    return sorted(random.Random(seed).sample(range(length), count)) if count else []


def random_token_substitution(
    token_ids: Iterable[int], rate: float, seed: int, replacement_pool: Iterable[int]
) -> dict:
    """Replace an exact fraction of continuation tokens with valid vocabulary IDs."""
    original = [int(token) for token in token_ids]
    pool = tuple(dict.fromkeys(int(token) for token in replacement_pool))
    if not pool:
        raise ValueError("The replacement pool is empty.")
    positions = _positions(len(original), rate, seed)
    attacked = original.copy()
    rng = random.Random(seed ^ 0x51A7)
    for position in positions:
        choices = [token for token in pool if token != original[position]]
        if not choices:
            raise ValueError("The replacement pool needs at least two token IDs.")
        attacked[position] = choices[rng.randrange(len(choices))]
    return {
        "token_ids": attacked,
        "changed_positions": positions,
        "requested_rate": rate,
        "actual_rate": len(positions) / len(original) if original else 0.0,
        "seed": seed,
    }


def random_token_deletion(token_ids: Iterable[int], rate: float, seed: int) -> dict:
    """Delete an exact fraction of continuation token positions."""
    original = [int(token) for token in token_ids]
    positions = _positions(len(original), rate, seed)
    removed = set(positions)
    return {
        "token_ids": [token for index, token in enumerate(original) if index not in removed],
        "changed_positions": positions,
        "requested_rate": rate,
        "actual_rate": len(positions) / len(original) if original else 0.0,
        "seed": seed,
    }

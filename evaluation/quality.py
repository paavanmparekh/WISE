"""Conditional language-model quality proxies for paired continuations."""

from __future__ import annotations

import math
from typing import Any, Iterable


def continuation_nll(model: Any, prompt_ids: Iterable[int], continuation_ids: Iterable[int]) -> dict:
    """Score only continuation targets while conditioning on their prompt."""
    import torch
    import torch.nn.functional as functional

    prompt = [int(token) for token in prompt_ids]
    continuation = [int(token) for token in continuation_ids]
    if not prompt or not continuation:
        raise ValueError("Perplexity requires prompt and continuation tokens.")
    combined = prompt + continuation
    max_positions = int(getattr(model.config, "max_position_embeddings", len(combined)))
    if len(combined) > max_positions:
        raise ValueError(f"Prompt and response exceed the evaluator context window ({max_positions} tokens).")
    input_ids = torch.tensor([combined], dtype=torch.long)
    with torch.inference_mode():
        logits = model(input_ids=input_ids).logits[0]
    start = len(prompt) - 1
    prediction_logits = logits[start:-1]
    targets = input_ids[0, len(prompt):]
    losses = functional.cross_entropy(prediction_logits, targets, reduction="none")
    nll_sum = float(losses.sum().item())
    token_count = int(targets.numel())
    mean_nll = nll_sum / token_count
    perplexity = math.exp(mean_nll) if mean_nll < 700 else float("inf")
    if not math.isfinite(perplexity):
        raise ValueError("Perplexity overflowed for this response.")
    return {"nll_sum": nll_sum, "mean_nll": mean_nll, "perplexity": perplexity, "token_count": token_count}


def distinct_n(token_ids: Iterable[int], n: int = 2) -> float:
    tokens = [int(token) for token in token_ids]
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[index:index + n]) for index in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams)

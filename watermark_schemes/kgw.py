"""KGW watermark generation and detection.

Compatibility profile
---------------------
This module implements the MarkLLM KGW ``time`` + ``left`` profile with a
one-token context. Generator and detector must use the same tokenizer
vocabulary, key, gamma, and compatibility profile.

References
----------
- Kirchenbauer et al., "A Watermark for Large Language Models"
  https://arxiv.org/abs/2301.10226
- MarkLLM KGW implementation
  https://github.com/THU-BPM/MarkLLM/blob/main/watermark/kgw/kgw.py
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import torch
from transformers import LogitsProcessor


KGW_PROFILE = "markllm-kgw-left-time-h1-v1"


def _quantized(value: Any, minimum: float, maximum: float, step: float) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    if not minimum <= number <= maximum:
        return False
    steps = round((number - minimum) / step)
    return abs(number - (minimum + steps * step)) < 1e-8


def validate_parameters(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate public KGW controls and add the locked compatibility profile."""
    gamma = float(payload.get("gamma"))
    delta = float(payload.get("delta"))
    z_threshold = float(payload.get("z_threshold"))
    raw_key = payload.get("hash_key")
    if isinstance(raw_key, bool) or not str(raw_key).isdigit():
        raise ValueError("Watermark key must be a whole positive integer.")
    hash_key = int(raw_key)
    if not _quantized(gamma, 0.10, 0.90, 0.05):
        raise ValueError("Gamma must be 0.10–0.90 in increments of 0.05.")
    if not _quantized(delta, 0.0, 10.0, 0.1):
        raise ValueError("Delta must be 0.0–10.0 in increments of 0.1.")
    if not _quantized(z_threshold, 0.0, 10.0, 0.1):
        raise ValueError("Detection threshold must be 0.0–10.0 in increments of 0.1.")
    if not 1 <= hash_key <= 2_147_483_647:
        raise ValueError("Watermark key must be a positive 31-bit integer.")
    return {
        "gamma": round(gamma, 2),
        "delta": round(delta, 1),
        "z_threshold": round(z_threshold, 1),
        "hash_key": hash_key,
        "context_width": 1,
        "f_scheme": "time",
        "window_scheme": "left",
        "compatibility_profile": KGW_PROFILE,
    }


class KGWLogitsProcessor(LogitsProcessor):
    """Apply a keyed green-list bias to next-token logits.

    A dedicated generator is used for vocabulary partitions so watermark RNG
    operations never consume the language model sampling RNG.
    """

    def __init__(self, vocab_size: int, parameters: dict[str, Any], device: str = "cpu"):
        self.parameters = validate_parameters(parameters)
        self.vocab_size = int(vocab_size)
        self.gamma = float(self.parameters["gamma"])
        self.delta = float(self.parameters["delta"])
        self.hash_key = int(self.parameters["hash_key"])
        self.device = device
        self.rng = torch.Generator(device=device)
        self.rng.manual_seed(self.hash_key)
        self.prf = torch.randperm(self.vocab_size, generator=self.rng, device=device)

    def greenlist(self, context: Sequence[int] | torch.Tensor) -> torch.Tensor:
        """Return the deterministic green-list token IDs for the last token."""
        last_token = int(context[-1].item() if isinstance(context, torch.Tensor) else context[-1])
        prf_value = int(self.prf[last_token % self.vocab_size].item())
        seed = (self.hash_key * prf_value) % self.vocab_size
        self.rng.manual_seed(seed)
        permutation = torch.randperm(self.vocab_size, generator=self.rng, device=self.device)
        return permutation[: int(self.vocab_size * self.gamma)]

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        for row_index in range(input_ids.shape[0]):
            green = self.greenlist(input_ids[row_index]).to(scores.device)
            scores[row_index, green] += self.delta
        return scores


def build_kgw_processor(vocab_size: int, parameters: dict[str, Any], device: str = "cpu") -> KGWLogitsProcessor:
    return KGWLogitsProcessor(vocab_size, parameters, device=device)


class KGWDetector:
    """Reusable KGW detector with cached green lists and calibrated scoring."""

    def __init__(
        self,
        vocab_size: int,
        parameters: dict[str, Any],
        *,
        ignore_repeated_ngrams: bool = True,
    ):
        self.processor = build_kgw_processor(vocab_size, parameters)
        self.ignore_repeated_ngrams = bool(ignore_repeated_ngrams)
        self._green_cache: dict[int, set[int]] = {}

    def _green(self, previous: int) -> set[int]:
        if previous not in self._green_cache:
            self._green_cache[previous] = set(self.processor.greenlist([previous]).tolist())
        return self._green_cache[previous]

    def score(
        self,
        prompt_token_ids: Sequence[int],
        continuation_token_ids: Iterable[int],
    ) -> dict[str, Any]:
        if not prompt_token_ids:
            raise ValueError("Detection requires prompt context.")
        continuation = [int(token) for token in continuation_token_ids]
        if not continuation:
            raise ValueError("Detection requires at least one continuation token.")

        previous = int(prompt_token_ids[-1])
        seen: set[tuple[int, int]] = set()
        green_count = 0
        scored_count = 0
        excluded_count = 0
        for token_id in continuation:
            event = (previous, token_id)
            if self.ignore_repeated_ngrams and event in seen:
                excluded_count += 1
            else:
                green_count += int(token_id in self._green(previous))
                scored_count += 1
                seen.add(event)
            previous = token_id

        if scored_count == 0:
            raise ValueError("Detection has no unique token events to score.")
        expected = self.processor.gamma * scored_count
        denominator = math.sqrt(scored_count * self.processor.gamma * (1.0 - self.processor.gamma))
        z_score = (green_count - expected) / denominator
        threshold = float(self.processor.parameters["z_threshold"])
        return {
            "profile": KGW_PROFILE,
            "input_token_count": len(continuation),
            "token_count": scored_count,
            "scored_token_count": scored_count,
            "repeated_events_excluded": excluded_count,
            "ignore_repeated_ngrams": self.ignore_repeated_ngrams,
            "green_count": green_count,
            "green_fraction": green_count / scored_count,
            "expected_green_count": expected,
            "gamma": self.processor.gamma,
            "z_score": z_score,
            "p_value": 0.5 * math.erfc(z_score / math.sqrt(2.0)),
            "z_threshold": threshold,
            "is_watermarked": z_score >= threshold,
        }


def detect(
    prompt_token_ids: Sequence[int],
    continuation_token_ids: Iterable[int],
    vocab_size: int,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    """Score a continuation with the same KGW partitioning used at generation.

    The first generated token is scored against the final prompt token. Every
    later generated token is scored against its preceding generated token.
    This basic profile counts every token position; repeated-ngram filtering can
    be added as an explicit evaluation policy later.
    """
    return KGWDetector(vocab_size, parameters).score(prompt_token_ids, continuation_token_ids)

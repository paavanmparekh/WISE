"""Google DeepMind SynthID-Text integration for WISE.

Generation delegates to the official Hugging Face Transformers implementation.
Detection reproduces Google DeepMind's training-free weighted-mean scorer and
adds an explicitly exploratory normal-null z score for an interpretable binary
decision. Production deployments should calibrate a threshold on an independent,
representative unwatermarked corpus at their target false-positive rate.

Primary references:
- Dathathri et al., "Scalable watermarking for identifying large language
  model outputs", Nature 634, 818-823 (2024).
- https://github.com/google-deepmind/synthid-text
- https://huggingface.co/blog/synthid-text
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import torch
from transformers import SynthIDTextWatermarkLogitsProcessor, SynthIDTextWatermarkingConfig


SYNTHID_PROFILE = "hf-synthid-text-nondistortionary-weighted-mean-v1"
DEFAULT_KEYS = [
    654, 400, 836, 123, 340, 443, 597, 160, 57, 29,
    590, 639, 13, 715, 468, 990, 966, 226, 324, 585,
    118, 504, 421, 521, 129, 669, 732, 225, 90, 960,
]


def default_parameters() -> dict[str, Any]:
    """Return the public Google/Hugging Face demonstration profile."""
    return {
        "ngram_len": 5,
        "keys": list(DEFAULT_KEYS),
        "sampling_table_size": 65_536,
        "sampling_table_seed": 0,
        "context_history_size": 1_024,
        "skip_first_ngram_calls": False,
        "debug_mode": False,
        "detector_z_threshold": 4.0,
        "detector": "weighted_mean_exploratory_z",
        "compatibility_profile": SYNTHID_PROFILE,
    }


def _strict_integer(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a whole number.")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    text = str(value).strip()
    if not text or (text[0] == "-" and not text[1:].isdigit()) or (text[0] != "-" and not text.isdigit()):
        raise ValueError(f"{label} must be a whole number.")
    return int(text)


def _parse_keys(value: Any) -> list[int]:
    if isinstance(value, str):
        raw = [item.strip() for item in value.replace("\n", ",").split(",") if item.strip()]
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        raw = list(value)
    else:
        raise ValueError("SynthID keys must be a comma-separated list or an integer list.")
    keys = [_strict_integer(item, "Each SynthID key") for item in raw]
    if not 1 <= len(keys) <= 64:
        raise ValueError("SynthID requires between 1 and 64 keys; 20-30 unique keys are recommended.")
    if len(set(keys)) != len(keys):
        raise ValueError("SynthID keys must be unique.")
    if any(key < 0 or key > 2_147_483_647 for key in keys):
        raise ValueError("Each SynthID key must be between 0 and 2,147,483,647.")
    return keys


def validate_parameters(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate SynthID's public configuration surface."""
    defaults = default_parameters()
    ngram_len = _strict_integer(payload.get("ngram_len", defaults["ngram_len"]), "N-gram length")
    keys = _parse_keys(payload.get("keys", defaults["keys"]))
    table_size = _strict_integer(
        payload.get("sampling_table_size", defaults["sampling_table_size"]), "Sampling-table size"
    )
    table_seed = _strict_integer(
        payload.get("sampling_table_seed", defaults["sampling_table_seed"]), "Sampling-table seed"
    )
    history_size = _strict_integer(
        payload.get("context_history_size", defaults["context_history_size"]), "Context-history size"
    )
    threshold = float(payload.get("detector_z_threshold", defaults["detector_z_threshold"]))

    if not 2 <= ngram_len <= 8:
        raise ValueError("SynthID n-gram length must be between 2 and 8.")
    if not 1_024 <= table_size <= 16_777_216:
        raise ValueError("SynthID sampling-table size must be between 1,024 and 16,777,216.")
    if table_size & (table_size - 1):
        raise ValueError("SynthID sampling-table size must be a power of two.")
    if not 0 <= table_seed <= 2_147_483_647:
        raise ValueError("SynthID sampling-table seed must be between 0 and 2,147,483,647.")
    if not 1 <= history_size <= 8_192:
        raise ValueError("SynthID context-history size must be between 1 and 8,192.")
    if not 0.0 <= threshold <= 10.0 or round(threshold * 10) != threshold * 10:
        raise ValueError("SynthID detector z-threshold must be 0.0-10.0 in steps of 0.1.")

    return {
        "ngram_len": ngram_len,
        "keys": keys,
        "sampling_table_size": table_size,
        "sampling_table_seed": table_seed,
        "context_history_size": history_size,
        "skip_first_ngram_calls": False,
        "debug_mode": False,
        "detector_z_threshold": round(threshold, 1),
        "detector": "weighted_mean_exploratory_z",
        "compatibility_profile": SYNTHID_PROFILE,
    }


def build_watermarking_config(parameters: dict[str, Any]) -> SynthIDTextWatermarkingConfig:
    """Build the official Transformers generation configuration."""
    values = validate_parameters(parameters)
    return SynthIDTextWatermarkingConfig(
        ngram_len=values["ngram_len"],
        keys=values["keys"],
        sampling_table_size=values["sampling_table_size"],
        sampling_table_seed=values["sampling_table_seed"],
        context_history_size=values["context_history_size"],
        skip_first_ngram_calls=values["skip_first_ngram_calls"],
        debug_mode=values["debug_mode"],
    )


def build_logits_processor(parameters: dict[str, Any], device: str | torch.device = "cpu") -> SynthIDTextWatermarkLogitsProcessor:
    """Construct the official processor for feature extraction and conformance tests."""
    values = validate_parameters(parameters)
    return SynthIDTextWatermarkLogitsProcessor(
        ngram_len=values["ngram_len"],
        keys=values["keys"],
        sampling_table_size=values["sampling_table_size"],
        sampling_table_seed=values["sampling_table_seed"],
        context_history_size=values["context_history_size"],
        device=torch.device(device),
        skip_first_ngram_calls=values["skip_first_ngram_calls"],
        debug_mode=values["debug_mode"],
    )


class SynthIDWeightedMeanDetector:
    """Training-free detector from the public SynthID-Text reference code.

    The raw weighted-mean statistic is official. The reported z score assumes
    independent Bernoulli(0.5) g-values under the null and is intentionally
    marked exploratory until calibrated on an independent negative corpus.
    """

    def __init__(self, parameters: dict[str, Any], *, eos_token_id: int | None = None):
        self.parameters = validate_parameters(parameters)
        self.processor = build_logits_processor(self.parameters, device="cpu")
        self.eos_token_id = eos_token_id

    def score(
        self,
        prompt_token_ids: Sequence[int] | None,
        continuation_token_ids: Iterable[int],
    ) -> dict[str, Any]:
        del prompt_token_ids  # SynthID detection intentionally scores the continuation only.
        continuation = [int(token) for token in continuation_token_ids]
        ngram_len = int(self.parameters["ngram_len"])
        depth = len(self.parameters["keys"])
        threshold = float(self.parameters["detector_z_threshold"])
        def insufficient_result() -> dict[str, Any]:
            return {
                "profile": SYNTHID_PROFILE,
                "input_token_count": len(continuation),
                "token_count": 0,
                "scored_token_count": 0,
                "watermark_depth": depth,
                "weighted_mean": None,
                "mean_g_value": None,
                "expected_unwatermarked_mean": 0.5,
                "z_score": 0.0,
                "p_value": 1.0,
                "z_threshold": threshold,
                "is_watermarked": False,
                "insufficient_evidence": True,
                "threshold_calibration": "exploratory_normal_null",
            }

        if len(continuation) < ngram_len:
            return insufficient_result()

        tokens = torch.tensor([continuation], dtype=torch.long)
        with torch.no_grad():
            g_values = self.processor.compute_g_values(tokens).to(torch.float64)
            mask = self.processor.compute_context_repetition_mask(tokens).to(torch.bool)
            if self.eos_token_id is not None:
                eos_mask = self.processor.compute_eos_token_mask(tokens, int(self.eos_token_id))[:, ngram_len - 1 :]
                mask = mask & eos_mask.to(torch.bool)

        scored_positions = int(mask.sum().item())
        if scored_positions == 0:
            return insufficient_result()

        weights = torch.linspace(10.0, 1.0, depth, dtype=torch.float64)
        weights *= depth / weights.sum()
        expanded_mask = mask.to(torch.float64).unsqueeze(2)
        weighted_mean = float((g_values * weights.view(1, 1, depth) * expanded_mask).sum().item() / (depth * scored_positions))
        mean_g = float((g_values * expanded_mask).sum().item() / (depth * scored_positions))
        null_variance = 0.25 * float(torch.square(weights).sum().item()) / (depth * depth * scored_positions)
        z_score = (weighted_mean - 0.5) / math.sqrt(null_variance)

        return {
            "profile": SYNTHID_PROFILE,
            "input_token_count": len(continuation),
            "token_count": scored_positions,
            "scored_token_count": scored_positions,
            "watermark_depth": depth,
            "weighted_mean": weighted_mean,
            "mean_g_value": mean_g,
            "expected_unwatermarked_mean": 0.5,
            "effective_null_samples": depth * depth * scored_positions / float(torch.square(weights).sum().item()),
            "z_score": z_score,
            "p_value": 0.5 * math.erfc(z_score / math.sqrt(2.0)),
            "z_threshold": threshold,
            "is_watermarked": z_score >= threshold,
            "insufficient_evidence": False,
            "threshold_calibration": "exploratory_normal_null",
        }


def detect(
    prompt_token_ids: Sequence[int] | None,
    continuation_token_ids: Iterable[int],
    parameters: dict[str, Any],
    *,
    eos_token_id: int | None = None,
) -> dict[str, Any]:
    return SynthIDWeightedMeanDetector(parameters, eos_token_id=eos_token_id).score(
        prompt_token_ids, continuation_token_ids
    )

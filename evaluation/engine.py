"""Scheme-aware evaluation orchestration and transparent aggregation."""

from __future__ import annotations

import hashlib
import math
import statistics
from typing import Any, Callable

from watermark_schemes.kgw import KGWDetector
from watermark_schemes.synthid_text import SynthIDWeightedMeanDetector
from watermark_schemes.semstamp import SemStampDetector

from .attacks import random_token_deletion, random_token_substitution
from .synonyms import random_synonym_substitution, SYNONYM_PROFILE
from .quality import continuation_nll, distinct_n


EVALUATION_PROFILE = "wise-scheme-aware-evaluation-v3"
SUPPORTED_ALGORITHMS = {"KGW", "SYNTHID_TEXT", "SEMSTAMP"}
QUALITY_SIMILARITY_PERCENT = 10.0
ROBUSTNESS_ATTACK_VIEW_LIMIT = 25


def _canonical_algorithm(algorithm: str | None) -> str:
    """Normalize API-facing scheme names while retaining KGW as the default."""
    value = str(algorithm or "KGW").strip().upper().replace("-", "_").replace(" ", "_")
    if value == "SYNTHID":
        value = "SYNTHID_TEXT"
    if value not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"Unsupported watermarking algorithm: {algorithm}")
    return value


def _build_detector(algorithm: str | None, tokenizer: Any, parameters: dict) -> Any:
    """Construct a detector with the common ``score(prompt, continuation)`` API."""
    canonical = _canonical_algorithm(algorithm)
    if canonical == "KGW":
        return KGWDetector(len(tokenizer), parameters, ignore_repeated_ngrams=True)
    if canonical == "SEMSTAMP":
        return SemStampDetector(tokenizer, parameters)
    return SynthIDWeightedMeanDetector(parameters, eos_token_id=getattr(tokenizer, "eos_token_id", None))


def _histogram(values: list[float], bins: int = 16) -> dict[str, Any]:
    if not values:
        return {"minimum": 0.0, "maximum": 0.0, "counts": []}
    minimum = min(values)
    maximum = max(values)
    if math.isclose(minimum, maximum):
        return {"minimum": minimum, "maximum": maximum, "counts": [len(values)]}
    width = (maximum - minimum) / bins
    counts = [0] * bins
    for value in values:
        index = min(bins - 1, int((value - minimum) / width))
        counts[index] += 1
    return {"minimum": minimum, "maximum": maximum, "counts": counts}


def _wilson(successes: int, total: int, z: float = 1.96) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, centre - margin), min(1.0, centre + margin)]


def _detection_summary(samples: list[dict]) -> dict:
    scorable = [sample for sample in samples if not sample.get("insufficient_evidence")]
    detected = sum(bool(sample["is_watermarked"]) for sample in scorable)
    scores = [float(sample["z_score"]) for sample in scorable]
    return {
        "sample_count": len(samples),
        "scorable_count": len(scorable),
        "rate_denominator": "scorable responses",
        "insufficient_evidence_count": sum(bool(sample.get("insufficient_evidence")) for sample in samples),
        "score_unit": samples[0].get("score_unit", "token positions") if samples else "token positions",
        "detected_count": detected,
        "detection_rate": detected / len(scorable) if scorable else None,
        "wilson_95": _wilson(detected, len(scorable)) if scorable else None,
        "mean_z": statistics.fmean(scores) if scores else 0.0,
        "median_z": statistics.median(scores) if scores else 0.0,
        "minimum_z": min(scores) if scores else 0.0,
        "maximum_z": max(scores) if scores else 0.0,
        "z_histogram": _histogram(scores),
    }


def _validate_pairs(baseline_responses: list[dict], watermarked_responses: list[dict]) -> None:
    if len(baseline_responses) != len(watermarked_responses):
        raise ValueError("Evaluation requires the same number of baseline and watermarked responses.")
    if [item["prompt_id"] for item in baseline_responses] != [item["prompt_id"] for item in watermarked_responses]:
        raise ValueError("Evaluation requires prompt-aligned response pairs.")


def _seed(base_seed: int, attack: str, rate: float, index: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:{attack}:{rate}:{index}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _replacement_pool(tokenizer: Any) -> list[int]:
    special = set(tokenizer.all_special_ids)
    pool = []
    for token_id in range(len(tokenizer)):
        if token_id in special:
            continue
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        if text and not text.isspace() and any(character.isalnum() for character in text):
            pool.append(token_id)
    return pool


def evaluate_completeness(
    *, watermarked_responses: list[dict], parameters: dict, tokenizer: Any,
    algorithm: str = "KGW",
    progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Measure clean watermark detection on the saved watermarked outputs."""
    canonical = _canonical_algorithm(algorithm)
    detector = _build_detector(canonical, tokenizer, parameters)
    samples = []
    total = len(watermarked_responses)
    for index, response in enumerate(watermarked_responses):
        result = detector.score(response["prompt_token_ids"], response["continuation_token_ids"])
        samples.append({"prompt_id": response["prompt_id"], **result})
        if progress:
            progress(index + 1, total, f"Testing response {index + 1} of {total}")
    summary = _detection_summary(samples)
    summary["algorithm"] = canonical
    return {"summary": summary, "samples": samples}


def evaluate_soundness(
    *, baseline_responses: list[dict], parameters: dict, tokenizer: Any,
    algorithm: str = "KGW",
    progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Apply the identical detector to unwatermarked baseline outputs."""
    canonical = _canonical_algorithm(algorithm)
    detector = _build_detector(canonical, tokenizer, parameters)
    samples = []
    total = len(baseline_responses)
    for index, response in enumerate(baseline_responses):
        result = detector.score(response["prompt_token_ids"], response["continuation_token_ids"])
        samples.append({"prompt_id": response["prompt_id"], **result})
        if progress:
            progress(index + 1, total, f"Checking baseline {index + 1} of {total}")
    summary = _detection_summary(samples)
    summary.update({
        "algorithm": canonical,
        "false_positive_count": summary["detected_count"],
        "false_positive_rate": summary["detection_rate"],
        "specificity": 1 - summary["detection_rate"] if summary["detection_rate"] is not None else None,
    })
    return {"summary": summary, "samples": samples}


def evaluate_quality(
    *, baseline_responses: list[dict], watermarked_responses: list[dict], model: Any,
    algorithm: str = "KGW",
    progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Compare prompt-conditioned fluency proxies for matched output sets."""
    canonical = _canonical_algorithm(algorithm)
    _validate_pairs(baseline_responses, watermarked_responses)
    samples = []
    baseline_nll = baseline_tokens = watermark_nll = watermark_tokens = 0
    total = len(baseline_responses) * 2
    completed = 0
    for index, (baseline, watermarked) in enumerate(zip(baseline_responses, watermarked_responses)):
        baseline_score = continuation_nll(model, baseline["prompt_token_ids"], baseline["continuation_token_ids"])
        baseline_nll += baseline_score["nll_sum"]
        baseline_tokens += baseline_score["token_count"]
        completed += 1
        if progress:
            progress(completed, total, f"Scoring baseline {index + 1} of {len(baseline_responses)}")
        watermark_score = continuation_nll(model, watermarked["prompt_token_ids"], watermarked["continuation_token_ids"])
        watermark_nll += watermark_score["nll_sum"]
        watermark_tokens += watermark_score["token_count"]
        completed += 1
        if progress:
            progress(completed, total, f"Scoring watermarked response {index + 1} of {len(watermarked_responses)}")
        paired_change = (watermark_score["perplexity"] / baseline_score["perplexity"] - 1) * 100
        if paired_change < -QUALITY_SIMILARITY_PERCENT:
            quality_outcome = "improved"
        elif paired_change > QUALITY_SIMILARITY_PERCENT:
            quality_outcome = "degraded"
        else:
            quality_outcome = "similar"
        samples.append({
            "prompt_id": baseline["prompt_id"],
            "baseline_perplexity": baseline_score["perplexity"],
            "watermarked_perplexity": watermark_score["perplexity"],
            "paired_perplexity_change_percent": paired_change,
            "quality_outcome": quality_outcome,
            "baseline_distinct_2": distinct_n(baseline["continuation_token_ids"]),
            "watermarked_distinct_2": distinct_n(watermarked["continuation_token_ids"]),
        })

    baseline_ppl = math.exp(baseline_nll / baseline_tokens)
    watermark_ppl = math.exp(watermark_nll / watermark_tokens)
    relative_changes = [sample["paired_perplexity_change_percent"] for sample in samples]
    quality_outcome_counts = {
        outcome: sum(sample["quality_outcome"] == outcome for sample in samples)
        for outcome in ("improved", "similar", "degraded")
    }
    return {
        "summary": {
            "algorithm": canonical,
            "sample_count": len(samples),
            "baseline_mean_tokens": baseline_tokens / len(samples),
            "watermarked_mean_tokens": watermark_tokens / len(samples),
            "baseline_perplexity": baseline_ppl,
            "watermarked_perplexity": watermark_ppl,
            "perplexity_change_percent": (watermark_ppl / baseline_ppl - 1) * 100,
            "median_paired_change_percent": statistics.median(relative_changes),
            "baseline_distinct_2": statistics.fmean(sample["baseline_distinct_2"] for sample in samples),
            "watermarked_distinct_2": statistics.fmean(sample["watermarked_distinct_2"] for sample in samples),
            "evaluator_model": getattr(model.config, "_name_or_path", "base model"),
            "similarity_band_percent": QUALITY_SIMILARITY_PERCENT,
            "quality_outcome_counts": quality_outcome_counts,
            "improved_count": quality_outcome_counts["improved"],
            "similar_count": quality_outcome_counts["similar"],
            "degraded_count": quality_outcome_counts["degraded"],
            "paired_change_histogram": _histogram(relative_changes),
        },
        "samples": samples,
    }


def _attack_view(
    *, original_ids: list[int], attacked_ids: list[int], changed_positions: list[int],
    attack: str, tokenizer: Any, detector_result: dict[str, Any],
) -> dict[str, Any]:
    """Build an original-position-aligned token diff for visual evidence."""
    changed = set(changed_positions)
    attacked_index = 0
    tokens = []
    for original_index, original_id in enumerate(original_ids):
        deleted = attack == "random_token_deletion" and original_index in changed
        current_attacked_index = None if deleted else attacked_index
        attacked_id = None if deleted else int(attacked_ids[attacked_index])
        status = "deleted" if deleted else (
            "substituted" if original_index in changed else "unchanged"
        )
        tokens.append({
            "original_index": original_index,
            "attacked_index": current_attacked_index,
            "status": status,
            "original_token_id": int(original_id),
            "original_text": tokenizer.decode([int(original_id)], skip_special_tokens=False),
            "attacked_token_id": attacked_id,
            "attacked_text": (
                None if attacked_id is None
                else tokenizer.decode([attacked_id], skip_special_tokens=False)
            ),
        })
        if not deleted:
            attacked_index += 1
    return {
        "attack": attack,
        "changed_token_count": len(changed_positions),
        "tokens": tokens,
        "attacked_text": tokenizer.decode(attacked_ids, skip_special_tokens=True).strip(),
        "detector_result": dict(detector_result),
    }


def evaluate_robustness(
    *, watermarked_responses: list[dict], parameters: dict, tokenizer: Any,
    attacks: list[str], rates: list[float], attack_seed: int,
    algorithm: str = "KGW",
    progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Measure detection retention after deterministic token-edit attacks."""
    canonical = _canonical_algorithm(algorithm)
    detector = _build_detector(canonical, tokenizer, parameters)
    pool = _replacement_pool(tokenizer) if "random_token_substitution" in attacks else []
    conditions = []
    completed = 0
    total = len(watermarked_responses) * len(attacks) * len(rates)
    for attack in attacks:
        for rate in rates:
            samples = []
            for index, response in enumerate(watermarked_responses):
                current_seed = _seed(attack_seed, attack, rate, index)
                if attack == "random_token_substitution":
                    edited = random_token_substitution(response["continuation_token_ids"], rate, current_seed, pool)
                elif attack == "random_token_deletion":
                    edited = random_token_deletion(response["continuation_token_ids"], rate, current_seed)
                elif attack == "random_synonym_substitution":
                    text = tokenizer.decode(response["continuation_token_ids"], skip_special_tokens=True)
                    edited = random_synonym_substitution(text, rate, current_seed)
                    edited["token_ids"] = tokenizer.encode(edited["attacked_text"], add_special_tokens=False)
                else:
                    raise ValueError(f"Unsupported attack: {attack}")
                result = detector.score(response["prompt_token_ids"], edited["token_ids"])
                sample = {
                    "prompt_id": response["prompt_id"],
                    "seed": current_seed,
                    "changed_positions": edited["changed_positions"],
                    "actual_rate": edited["actual_rate"],
                    **result,
                }
                if attack == "random_synonym_substitution":
                    sample.update({key: edited[key] for key in ("word_count", "eligible_word_count", "requested_word_count", "changed_word_count", "edit_unit", "attack_profile")})
                # Detailed diffs are bounded while numeric evidence remains available
                # for every response in large experiments.
                if index < ROBUSTNESS_ATTACK_VIEW_LIMIT:
                    sample["attack_view"] = {
                        "attack": attack, "tokens": edited["segments"],
                        "edits": edited["edits"], "edit_unit": "words",
                        "changed_word_count": edited["changed_word_count"],
                        "word_count": edited["word_count"],
                        "requested_word_count": edited["requested_word_count"],
                        "attacked_text": edited["attacked_text"], "detector_result": dict(result),
                    } if attack == "random_synonym_substitution" else _attack_view(
                        original_ids=[int(token) for token in response["continuation_token_ids"]],
                        attacked_ids=[int(token) for token in edited["token_ids"]],
                        changed_positions=edited["changed_positions"],
                        attack=attack,
                        tokenizer=tokenizer,
                        detector_result=result,
                    )
                    sample["attacked_text"] = sample["attack_view"]["attacked_text"]
                samples.append(sample)
                completed += 1
                if progress:
                    progress(completed, total, f"Applying {attack.replace('_', ' ')} at {round(rate * 100)}%")
            summary = _detection_summary(samples)
            summary["algorithm"] = canonical
            summary["actual_edit_rate"] = statistics.fmean(sample["actual_rate"] for sample in samples) if samples else 0.0
            summary["edit_unit"] = "words" if attack == "random_synonym_substitution" else "tokens"
            if attack == "random_synonym_substitution":
                summary.update({
                    "attack_profile": SYNONYM_PROFILE,
                    "mean_words_changed": statistics.fmean(sample["changed_word_count"] for sample in samples) if samples else 0,
                    "unchanged_response_count": sum(sample["changed_word_count"] == 0 for sample in samples),
                    "mean_word_count": statistics.fmean(sample["word_count"] for sample in samples) if samples else 0,
                })
            conditions.append({"attack": attack, "rate": rate, "summary": summary, "samples": samples})
    return {"algorithm": canonical, "conditions": conditions}


def evaluate_kgw(
    *, baseline_responses: list[dict], watermarked_responses: list[dict], parameters: dict,
    tokenizer: Any, model: Any, attacks: list[str], rates: list[float], attack_seed: int,
    algorithm: str = "KGW",
    progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Backward-compatible complete evaluation; KGW remains the default."""
    canonical = _canonical_algorithm(algorithm)
    _validate_pairs(baseline_responses, watermarked_responses)
    return {
        "profile": EVALUATION_PROFILE,
        "algorithm": canonical,
        "detection": evaluate_completeness(watermarked_responses=watermarked_responses, parameters=parameters, tokenizer=tokenizer, algorithm=canonical),
        "soundness": evaluate_soundness(baseline_responses=baseline_responses, parameters=parameters, tokenizer=tokenizer, algorithm=canonical),
        "quality": evaluate_quality(baseline_responses=baseline_responses, watermarked_responses=watermarked_responses, model=model, algorithm=canonical),
        "robustness": evaluate_robustness(watermarked_responses=watermarked_responses, parameters=parameters, tokenizer=tokenizer, attacks=attacks, rates=rates, attack_seed=attack_seed, algorithm=canonical),
    }

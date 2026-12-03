"""Read-only cross-scheme comparisons of one experiment's current evidence.

Only saved aggregates are exposed. Keys, response text, and per-token artifacts
are deliberately absent from the comparison contract.
"""

from __future__ import annotations

import math
from typing import Any


PROPERTIES = {"completeness": "detection", "soundness": "soundness", "quality": "quality", "robustness": "robustness"}
LABELS = {"KGW": "KGW", "SYNTHID_TEXT": "SynthID-Text", "SEMSTAMP": "SemStamp", "SEMANTIC": "Semantic watermark"}
SUMMARY_FIELDS = {
    "sample_count", "detected_count", "detection_rate", "wilson_95",
    "false_positive_count", "false_positive_rate", "specificity",
    "baseline_perplexity", "watermarked_perplexity", "perplexity_change_percent",
    "baseline_mean_tokens", "watermarked_mean_tokens",
    "median_paired_change_percent", "baseline_distinct_2", "watermarked_distinct_2",
    "evaluator_model", "similarity_band_percent", "quality_outcome_counts",
    "improved_count", "similar_count", "degraded_count", "actual_edit_rate",
    "insufficient_evidence_count", "scorable_count", "rate_denominator", "score_unit",
    "edit_unit", "attack_profile", "mean_words_changed", "mean_word_count", "unchanged_response_count",
}


def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite(item) for item in value]
    return value


def _summary(value: dict | None) -> dict | None:
    return _finite({key: item for key, item in value.items() if key in SUMMARY_FIELDS}) if value else None


def _matching_run(experiment: dict, configuration: dict) -> dict | None:
    prompt_ids = [item["id"] for item in experiment["setup"].get("prompts", [])]
    for run in reversed(experiment.get("runs", [])):
        if (
            run.get("configuration_id") == configuration["id"]
            and run.get("status") == "completed"
            and run.get("setup_fingerprint") == experiment["setup"]["fingerprint"]
            and run.get("configuration_fingerprint") == configuration["fingerprint"]
            and run.get("id")
            and [item.get("prompt_id") for item in run.get("responses", [])] == prompt_ids
        ):
            return run
    return None


def _matching_evaluation(experiment: dict, configuration: dict, run: dict | None) -> dict | None:
    if not run:
        return None
    for evaluation in reversed(experiment.get("evaluations", [])):
        if (
            evaluation.get("status") != "stale"
            and evaluation.get("configuration_id") == configuration["id"]
            and evaluation.get("configuration_fingerprint") == configuration["fingerprint"]
            and evaluation.get("setup_fingerprint") == experiment["setup"]["fingerprint"]
            and evaluation.get("baseline_run_id") == experiment["baseline"]["id"]
            and evaluation.get("watermarked_run_id") == run["id"]
        ):
            return evaluation
    return None


def build_comparison(experiment: dict, configuration_ids: list[str]) -> dict:
    """Build current, prompt-aligned aggregates without mutating the experiment.

    A missing generation/evaluation is a visible gap, never a zero score. A
    regenerated baseline or run invalidates old evidence even when parameters
    remain identical. Partial comparisons are permitted to reveal such gaps.
    """
    if not isinstance(configuration_ids, list) or any(not isinstance(item, str) for item in configuration_ids):
        raise ValueError("Select at least two watermark schemes in this experiment.")
    if len(configuration_ids) < 2 or len(set(configuration_ids)) != len(configuration_ids):
        raise ValueError("Select at least two distinct watermark schemes.")
    configurations = {item["id"]: item for item in experiment.get("configurations", [])}
    if any(item not in configurations for item in configuration_ids):
        raise ValueError("Every selected watermark must belong to this experiment.")
    selected = [configurations[item] for item in configuration_ids]
    if len({item["algorithm"] for item in selected}) != len(selected):
        raise ValueError("Compare different watermark schemes, not configurations of the same scheme.")

    setup = experiment["setup"]
    baseline = experiment.get("baseline", {})
    prompt_ids = [item["id"] for item in setup.get("prompts", [])]
    if (
        baseline.get("status") != "completed"
        or baseline.get("setup_fingerprint") != setup["fingerprint"]
        or not baseline.get("id")
        or not prompt_ids
        or [item.get("prompt_id") for item in baseline.get("responses", [])] != prompt_ids
    ):
        raise ValueError("Generate the current shared baseline before comparing watermark schemes.")

    schemes = []
    evaluations = []
    cautions = [
        "Detection rates use each scheme's saved threshold; they are not calibrated to a common false-positive rate.",
        "Intervals are 95% Wilson intervals over responses. These prompts may not represent other tasks or domains.",
        "Perplexity and lexical variety are quality proxies, not measurements of correctness or human preference.",
        "The same nominal attack strength may change different schemes' text by different amounts; inspect realized edit rates.",
    ]
    for configuration in selected:
        run = _matching_run(experiment, configuration)
        evaluation = _matching_evaluation(experiment, configuration, run)
        evaluations.append(evaluation)
        properties = {}
        for name, result_key in PROPERTIES.items():
            result = (evaluation or {}).get("results", {}).get(result_key)
            status = (evaluation or {}).get("property_status", {}).get(name)
            if status is None:
                status = "completed" if result else "not_started"
            # Explicit status takes priority: reruns must not expose older scores.
            complete = status == "completed" and bool(result)
            if name == "robustness":
                complete = complete and bool(result.get("conditions"))
                properties[name] = {
                    "status": status if complete or status != "completed" else "not_started",
                    "conditions": [
                        {"attack": item["attack"], "rate": item["rate"], "summary": _summary(item.get("summary"))}
                        for item in result.get("conditions", [])
                    ] if complete else [],
                }
            else:
                summary = _summary(result.get("summary")) if complete else None
                properties[name] = {"status": status if summary or status != "completed" else "not_started", "summary": summary}
        completed = sum(item["status"] == "completed" for item in properties.values())
        parameters = configuration.get("parameters", {})
        schemes.append({
            "configuration_id": configuration["id"],
            "algorithm": configuration["algorithm"],
            "label": LABELS.get(configuration["algorithm"], configuration["algorithm"]),
            "status": "needs_generation" if not run else "ready" if completed == 4 else "partial",
            "completed_tests": completed,
            "threshold": parameters.get("detector_z_threshold", parameters.get("z_threshold")),
            "provenance": {
                "configuration_fingerprint": configuration["fingerprint"],
                "run_id": run.get("id") if run else None,
                "evaluation_id": evaluation.get("id") if evaluation else None,
                "evaluation_profile": evaluation.get("profile") if evaluation else None,
                "generation_profile": setup.get("generation_profile"),
                "response_count": len(run.get("responses", [])) if run else 0,
            },
            "properties": properties,
        })

    condition_keys = sorted({
        (condition["attack"], condition["rate"])
        for scheme in schemes for condition in scheme["properties"]["robustness"]["conditions"]
    })
    robustness_conditions = []
    if any(attack == "random_synonym_substitution" for attack, rate in condition_keys):
        cautions.append("Synonym rates count words, not tokenizer tokens. WordNet substitutions may change meaning; inspect the replacements and actual edit rates.")
    for attack, rate in condition_keys:
        results = []
        seeds = []
        profiles = []
        for scheme, evaluation in zip(schemes, evaluations):
            condition = next((item for item in scheme["properties"]["robustness"]["conditions"] if item["attack"] == attack and item["rate"] == rate), None)
            summary = condition.get("summary") if condition else None
            results.append({"configuration_id": scheme["configuration_id"], "status": "completed" if summary else "not_tested", "summary": summary})
            seeds.append((evaluation or {}).get("property_options", {}).get("robustness", {}).get("attack_seed"))
            profiles.append((evaluation or {}).get("profile"))
        complete = all(
            item["summary"]
            and item["summary"].get("sample_count") == len(prompt_ids)
            and item["summary"].get("scorable_count", len(prompt_ids)) == len(prompt_ids)
            and item["summary"].get("unchanged_response_count", 0) == 0
            for item in results
        )
        attack_profiles = {item["summary"].get("attack_profile") for item in results if item["summary"]}
        matched = complete and len(attack_profiles) == 1 and None not in seeds and len(set(seeds)) == 1 and None not in profiles and len(set(profiles)) == 1
        reason = None if matched else "Run this attack at the same strength, seed, evaluation version, and prompt coverage for every selected scheme. Every response must be edited and scorable."
        robustness_conditions.append({"attack": attack, "rate": rate, "comparable": matched, "reason": reason, "results": results})

    quality = [scheme["properties"]["quality"]["summary"] for scheme in schemes]
    quality_models = {item.get("evaluator_model") for item in quality if item}
    quality_profiles = {(evaluation or {}).get("profile") for evaluation in evaluations}
    quality_comparable = (
        all(item and item.get("sample_count") == len(prompt_ids) for item in quality)
        and len(quality_models) == 1 and None not in quality_models
        and len(quality_profiles) == 1 and None not in quality_profiles
        and all(item.get("baseline_perplexity") is not None and item.get("watermarked_perplexity") is not None for item in quality if item)
    )
    if not quality_comparable:
        cautions.append("Quality comparison needs complete prompt coverage and finite perplexities using the same evaluator model and evaluation version for all selected schemes.")
    if any(
        item.get("baseline_mean_tokens") != item.get("watermarked_mean_tokens")
        for item in quality if item and item.get("baseline_mean_tokens") is not None and item.get("watermarked_mean_tokens") is not None
    ):
        cautions.append("Some watermarked responses have a different realized length from the shared baseline. Token-normalized perplexity then covers different text spans.")
    if any(scheme["completed_tests"] < 4 for scheme in schemes):
        cautions.append("Some current tests are missing. Empty cells are untested or outdated evidence, not zero scores.")
    if any(
        summary and summary.get("insufficient_evidence_count", 0)
        for scheme in schemes
        for name in ("completeness", "soundness")
        for summary in (scheme["properties"][name].get("summary"),)
    ):
        cautions.append("Some responses lacked enough evidence for detection; their rates exclude those responses and should not be read as full-set rates.")
    return _finite({
        "experiment_id": experiment["id"],
        "baseline": {"id": baseline["id"], "prompt_count": len(prompt_ids), "model_id": setup.get("model_id"), "setup_fingerprint": setup["fingerprint"]},
        "schemes": schemes,
        "quality_comparable": bool(quality_comparable),
        "robustness_conditions": robustness_conditions,
        "cautions": cautions,
    })

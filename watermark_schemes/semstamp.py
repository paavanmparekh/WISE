"""SemStamp sentence-level semantic watermark (Hou et al., NAACL 2024).

Paper: https://arxiv.org/abs/2310.03991
Reference: https://github.com/abehou/SemStamp

This is an explicit CPU profile of Algorithms 1/2: the official fine-tuned
encoder, NearPy-compatible random hyperplanes, seeded valid-region masks,
margin-constrained sentence rejection sampling and sentence transition z-test.
CPU torch.randperm differs from the reference CUDA permutation, so keys alone
do not make this profile interoperable with their CUDA outputs. Both WISE
generation and detection use this same profile. No surrogate embedder is used.
"""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import re
from typing import Any, Callable, Sequence

import numpy as np
import torch

SEMSTAMP_PROFILE = "wise-semstamp-lsh-cpu-v1"
ENCODER_ID = "AbeHou/SemStamp-c4-sbert"
ENCODER_REVISION = "a77dce8530e100ac1101981e4be390546c1cb282"
ASSET_DIR = Path(__file__).resolve().parent.parent / "wise-app" / "data" / "semantic_assets"


def _integer(value: Any, label: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not re.fullmatch(r"[0-9]+", str(value)):
        raise ValueError(f"{label} must be a whole number from {low} to {high}.")
    number = int(value)
    if not low <= number <= high:
        raise ValueError(f"{label} must be from {low} to {high}.")
    return number


def _number(value: Any, label: str, low: float, high: float, step: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be numeric.") from None
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{label} must be from {low} to {high}.")
    if not math.isclose((number - low) / step, round((number - low) / step), abs_tol=1e-7):
        raise ValueError(f"{label} must use increments of {step}.")
    return number


def validate_parameters(payload: dict[str, Any]) -> dict[str, Any]:
    dimension = _integer(payload.get("lsh_dim", 3), "LSH dimension", 2, 8)
    gamma = _number(payload.get("gamma", .25), "Valid-region ratio", .125, .875, .125)
    if not math.isclose(gamma * 2**dimension, round(gamma * 2**dimension)):
        raise ValueError("Valid-region ratio must select a whole number of LSH regions.")
    return {
        "lsh_dim": dimension,
        "gamma": gamma,
        "margin": _number(payload.get("margin", .02), "Rejection margin", 0, .1, .001),
        "max_trials": _integer(payload.get("max_trials", 100), "Maximum trials", 1, 100),
        "hash_key": _integer(payload.get("hash_key", 15485863), "Watermark key", 1, 2147483647),
        "z_threshold": _number(payload.get("z_threshold", 2.3), "Detection threshold", 0, 10, .1),
        "encoder_id": ENCODER_ID,
        "encoder_revision": ENCODER_REVISION,
        "projection_seed": 1234,
        "compatibility_profile": SEMSTAMP_PROFILE,
        "sentence_splitter": "nltk-punkt-tab-english",
        "mask_device": "cpu",
    }


@lru_cache(maxsize=1)
def load_encoder(local_files_only=True):
    from .semantic_encoder import PinnedSentenceEncoder
    snapshot = ASSET_DIR / "models" / "models--AbeHou--SemStamp-c4-sbert" / "snapshots" / ENCODER_REVISION
    if local_files_only and not (snapshot / "pytorch_model.bin").exists():
        raise RuntimeError("SemStamp encoder is missing. Run python -m watermark_schemes.prepare_semstamp from Project.")
    if not local_files_only:
        from huggingface_hub import snapshot_download
        snapshot = Path(snapshot_download(
            repo_id=ENCODER_ID, revision=ENCODER_REVISION, cache_dir=str(ASSET_DIR / "models"),
            allow_patterns=["config.json", "pytorch_model.bin", "tokenizer*", "special_tokens_map.json", "vocab.txt"],
        ))
    return PinnedSentenceEncoder(snapshot)


@lru_cache(maxsize=1)
def sentence_splitter():
    import nltk
    from nltk.tokenize import PunktTokenizer
    location = str(ASSET_DIR / "nltk_data")
    if location not in nltk.data.path:
        nltk.data.path.insert(0, location)
    try:
        return PunktTokenizer("english")
    except LookupError as exc:
        raise RuntimeError("SemStamp sentence tokenizer is missing. Run python -m watermark_schemes.prepare_semstamp from Project.") from exc


def sentences(text: str) -> list[str]:
    return sentence_splitter().tokenize(text.strip()) if text.strip() else []


def complete_sentence(text: str) -> bool:
    return any(character.isalnum() for character in text) and bool(re.search(r"[.!?][\"'\u201d\u2019)\]]*$", text.strip()))


class SemanticSpace:
    def __init__(self, parameters: dict, encoder=None):
        self.parameters = validate_parameters(parameters)
        self.encoder = encoder if encoder is not None else load_encoder()
        dimension = self.encoder.get_sentence_embedding_dimension()
        # Matches NearPy RandomBinaryProjections(seed=1234).reset(dimension).
        self.normals = np.random.RandomState(1234).randn(self.parameters["lsh_dim"], dimension)
        self.normal_lengths = np.linalg.norm(self.normals, axis=1)

    def describe(self, text: str) -> tuple[int, float]:
        vector = np.asarray(self.encoder.encode([text], show_progress_bar=False)[0], dtype=np.float64)
        projections = self.normals @ vector
        signature = sum(int(value > 0) << (len(projections) - i - 1) for i, value in enumerate(projections))
        norm = np.linalg.norm(vector)
        margin = float(np.min(np.abs(projections) / (self.normal_lengths * norm))) if norm else 0.0
        return signature, margin

    def valid_regions(self, previous_signature: int) -> set[int]:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.parameters["hash_key"] * int(previous_signature))
        size = 2**self.parameters["lsh_dim"]
        count = int(size * self.parameters["gamma"])
        return set(torch.randperm(size, generator=generator, device="cpu")[:count].tolist())


class SemStampDetector:
    def __init__(self, tokenizer, parameters: dict, space=None):
        self.parameters = validate_parameters(parameters)
        self.tokenizer = tokenizer
        self.space = space if space is not None else SemanticSpace(self.parameters)

    def score(self, prompt_ids: Sequence[int], continuation_ids: Sequence[int]) -> dict:
        prompt = self.tokenizer.decode(list(prompt_ids), skip_special_tokens=True).strip()
        continuation = self.tokenizer.decode(list(continuation_ids), skip_special_tokens=True).strip()
        return self.score_text(prompt, continuation, len(continuation_ids))

    def score_text(self, prompt: str, continuation: str, token_count: int = 0) -> dict:
        parts = sentences(continuation)
        trailing_excluded = bool(parts and not complete_sentence(parts[-1]))
        if trailing_excluded:
            parts = parts[:-1]
        # For standalone detection the first sentence seeds the transition chain.
        if prompt.strip():
            context = prompt.strip()
        elif parts:
            context, parts = parts[0], parts[1:]
        else:
            context = ""
        records = []
        if context:
            previous, _ = self.space.describe(context)
            for index, sentence in enumerate(parts):
                signature, margin = self.space.describe(sentence)
                valid = signature in self.space.valid_regions(previous)
                records.append({"sentence": sentence, "index": index + 1, "signature": signature,
                                "previous_signature": previous, "valid_region": valid, "margin": margin})
                previous = signature
        count = len(records)
        valid_count = sum(item["valid_region"] for item in records)
        gamma = self.parameters["gamma"]
        z = (valid_count - gamma * count) / math.sqrt(count * gamma * (1 - gamma)) if count else 0.0
        return {
            "algorithm": "SEMSTAMP", "profile": SEMSTAMP_PROFILE,
            "z_score": z, "z_threshold": self.parameters["z_threshold"],
            "p_value": .5 * math.erfc(z / math.sqrt(2)) if count else 1.0,
            "is_watermarked": bool(count and z >= self.parameters["z_threshold"]),
            "insufficient_evidence": count == 0,
            "token_count": token_count, "scored_token_count": count,
            "score_unit": "sentence transitions", "sentence_count": count,
            "green_token_count": valid_count, "green_fraction": valid_count / count if count else 0.0,
            "valid_sentence_count": valid_count, "sentence_evidence": records,
            "trailing_fragment_excluded": trailing_excluded,
            "threshold_calibration": "exploratory_uncalibrated",
        }


def rejection_sample(space, previous_signature: int, sample: Callable[[], tuple[str, list[int]]], max_trials: int,
                     on_trial: Callable[[int], None] | None = None) -> dict:
    """Bounded Algorithm 1 loop; only complete sentences can be accepted."""
    allowed = space.valid_regions(previous_signature)
    last = None
    for trial in range(1, max_trials + 1):
        if on_trial:
            on_trial(trial)
        text, ids = sample()
        finished = complete_sentence(text)
        # Unfinished candidates are always rejected. Their embedding cannot
        # affect acceptance; only embed a final fallback for audit metadata.
        # MPNet runs in eval mode, so this consumes no sampling RNG and leaves
        # generated token IDs / acceptance decisions unchanged.
        if not finished and trial < max_trials:
            continue
        signature, margin = space.describe(text) if text.strip() else (previous_signature, 0.0)
        valid = signature in allowed
        accepted = bool(text.strip()) and finished and valid and margin >= space.parameters["margin"]
        last = {"text": text, "ids": ids, "signature": signature, "margin": margin,
                "trials": trial, "accepted": accepted, "valid_region": valid,
                "maxed_out": not accepted and trial == max_trials,
                "incomplete": not finished}
        # An incomplete sample can consume this candidate's token ceiling even
        # though a different sample would finish sooner. Reject and resample it
        # within the SAME remaining budget, bounded by the configured attempts.
        if accepted:
            break
    return last


def generate_continuation(*, model, tokenizer, prompt: str, generation: dict, parameters: dict,
                          visible_text_processor=None, progress: Callable[[int, int], None] | None = None) -> tuple[list[int], dict]:
    """Sentence rejection sampling with the experiment's decoding settings.

    The token budget is a ceiling. A final incomplete fragment is excluded from
    scoring; its acceptance is never described as a successful sentence mark.
    Unlike the CUDA reference's loop, exhaustion always terminates as Algorithm
    1 specifies. Every forced fallback is recorded for inspection.
    """
    from transformers import LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
    parameters = validate_parameters(parameters)
    space = SemanticSpace(parameters)
    sentence_splitter()  # Fail early before any expensive generation.
    context_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    prompt_length = context_ids.shape[1]
    budget = int(generation["max_new_tokens"])
    previous, _ = space.describe(prompt)
    evidence = []

    class SentenceBoundary(StoppingCriteria):
        def __init__(self, start):
            self.start = start

        def __call__(self, input_ids, scores, **kwargs):
            text = tokenizer.decode(input_ids[0, self.start:], skip_special_tokens=True)
            # English Punkt can only end sentences at these marks. Avoid a
            # full sentence-tokenizer pass on every unpunctuated token prefix.
            if not any(mark in text for mark in (".", "!", "?")):
                return False
            return len(sentences(text)) > 1

    while context_ids.shape[1] - prompt_length < budget:
        remaining = budget - (context_ids.shape[1] - prompt_length)
        start = context_ids.shape[1]

        def sample():
            kwargs = dict(max_new_tokens=remaining, min_new_tokens=remaining, do_sample=True,
                          temperature=generation["temperature"], top_p=generation["top_p"],
                          top_k=generation.get("top_k", 50), pad_token_id=tokenizer.pad_token_id,
                          attention_mask=torch.ones_like(context_ids),
                          stopping_criteria=StoppingCriteriaList([SentenceBoundary(start)]))
            if visible_text_processor is not None:
                kwargs["logits_processor"] = LogitsProcessorList([visible_text_processor])
            with torch.inference_mode():
                output = model.generate(input_ids=context_ids, **kwargs)
            ids = output[0, start:].tolist()
            text = tokenizer.decode(ids, skip_special_tokens=True)
            parts = sentences(text)
            if len(parts) > 1:
                # Token offsets are trimmed, never retokenized, preserving LM
                # context and the original experiment token accounting.
                first = parts[0]
                for end in range(1, len(ids) + 1):
                    prefix = tokenizer.decode(ids[:end], skip_special_tokens=True)
                    if prefix.strip() == first.strip():
                        return prefix, ids[:end]
                # Rare token crossing a sentence boundary: keep the observed
                # final token out, matching the reference's look-ahead policy.
                ids = ids[:-1]
                text = tokenizer.decode(ids, skip_special_tokens=True)
            return text, ids

        candidate = rejection_sample(
            space, previous, sample, parameters["max_trials"],
            on_trial=(lambda trial: progress(len(evidence) + 1, trial)) if progress else None,
        )
        if not candidate["ids"]:
            break
        context_ids = torch.cat([context_ids, torch.tensor([candidate["ids"]], dtype=torch.long)], dim=1)
        previous = candidate["signature"]
        finished = complete_sentence(candidate["text"])
        evidence.append({key: value for key, value in candidate.items() if key != "ids"} | {"complete_sentence": finished})
        if not finished:
            break
    output_ids = context_ids[0, prompt_length:].tolist()
    return output_ids, {
        "profile": SEMSTAMP_PROFILE, "encoder_id": ENCODER_ID, "encoder_revision": ENCODER_REVISION,
        "sampler_profile": "bounded-complete-sentence-rejection-v2",
        "runtime_profile": "skip-rejected-incomplete-embedding-v1",
        "total_trials": sum(item["trials"] for item in evidence),
        "accepted_sentences": sum(item["accepted"] and item["complete_sentence"] for item in evidence),
        "maxed_out_sentences": sum(item["maxed_out"] for item in evidence),
        "trailing_fragment_excluded": bool(evidence and not evidence[-1]["complete_sentence"]),
        "length_policy": "token_ceiling_sentence_rejection", "sentences": evidence,
    }

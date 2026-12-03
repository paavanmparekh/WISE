"""Local WISE server: product UI, experiments, watermark generation, and evaluation."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import sys
import threading
import time
import traceback
import uuid
import shutil
import tempfile
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import urlopen


APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from watermark_schemes.kgw import (
    build_kgw_processor,
    detect as detect_kgw,
    validate_parameters as validate_kgw_parameters,
)
from watermark_schemes.synthid_text import (
    build_watermarking_config as build_synthid_watermarking_config,
    detect as detect_synthid,
    validate_parameters as validate_synthid_parameters,
)
from watermark_schemes.semstamp import (
    SemStampDetector,
    generate_continuation as generate_semstamp,
    validate_parameters as validate_semstamp_parameters,
)
from evaluation.comparison import build_comparison
from evaluation.engine import (
    EVALUATION_PROFILE,
    evaluate_completeness,
    evaluate_quality,
    evaluate_robustness,
    evaluate_soundness,
)

DATA_DIR = APP_DIR / "data" / "experiments"
DATA_DIR.mkdir(parents=True, exist_ok=True)
EVALUATION_ARTIFACT_DIR = APP_DIR / "data" / "evaluation_artifacts"
EVALUATION_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
C4_CACHE_PATH = APP_DIR / "data" / "prompt_sets" / "c4_realnewslike_validation.json"

HOST = "127.0.0.1"
PORT = int(os.environ.get("WISE_PORT", "4173"))
MODEL_ID = os.environ.get("WISE_MODEL_ID", "distilgpt2")
MAX_BODY_BYTES = 8_500_000
MAX_PROMPTS = 499
MAX_PROMPT_CHARS = 4_000
MAX_DETECT_TEXT_CHARS = 50_000
GENERATION_PROFILE = "wise-continuation-visible-exact-v2"
SUPPORTED_ALGORITHMS = {"KGW", "SYNTHID_TEXT", "SEMSTAMP"}

BUILTIN_PROMPTS = [
    "Researchers studying coastal ecosystems recently discovered that",
    "The city council announced a new public transportation plan that",
    "A well-designed scientific experiment should begin by",
    "In the next decade, advances in renewable energy may",
    "The museum's newly restored collection reveals how",
    "When teams collaborate across different disciplines, they often",
    "The history of modern communication can be traced through",
    "A practical way to improve access to education is to",
]
C4_DATASET = {
    "dataset": "allenai/c4",
    "config": "realnewslike",
    "split": "validation",
    "source": "Hugging Face datasets-server",
    "preprocessing": "first-20-words-v1",
}

jobs: dict[str, dict[str, Any]] = {}
jobs_lock = threading.Lock()
generation_queue: queue.Queue[dict[str, Any]] = queue.Queue()
model_lock = threading.Lock()
model_state: dict[str, Any] = {"status": "idle", "error": None}
tokenizer = None
model = None


def write_json_atomically(path: Path, value: Any) -> None:
    """Persist JSON safely even when OneDrive briefly locks the destination.

    Each writer gets its own same-directory temporary file. A failed replace
    leaves the previous JSON intact and retains the pending file for recovery.
    """
    encoded = json.dumps(value, indent=2, ensure_ascii=False).encode("utf-8")
    with tempfile.NamedTemporaryFile(
        mode="wb", prefix=f".{path.stem}-", suffix=".pending", dir=path.parent, delete=False
    ) as output:
        temporary = Path(output.name)
        output.write(encoded)
        output.flush()
        os.fsync(output.fileno())
    for attempt in range(12):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(min(0.05 * (attempt + 1), 0.5))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def experiment_path(experiment_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f-]{36}", experiment_id):
        raise ValueError("Invalid experiment identifier")
    return DATA_DIR / f"{experiment_id}.json"


def evaluation_artifact_path(evaluation_id: str, property_name: str) -> Path:
    if not re.fullmatch(r"[0-9a-f-]{36}", evaluation_id):
        raise ValueError("Invalid evaluation identifier")
    if property_name not in {"completeness", "soundness", "quality", "robustness"}:
        raise ValueError("Unknown evaluation property")
    return EVALUATION_ARTIFACT_DIR / evaluation_id / f"{property_name}.json"


def save_evaluation_artifact(evaluation_id: str, property_name: str, result: dict[str, Any]) -> None:
    path = evaluation_artifact_path(evaluation_id, property_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomically(path, result)


def property_status_from_results(evaluation: dict[str, Any]) -> dict[str, str]:
    results = evaluation.get("results", {})
    mapping = {"completeness": "detection", "soundness": "soundness", "quality": "quality", "robustness": "robustness"}
    existing = evaluation.get("property_status", {})
    return {
        property_name: existing.get(property_name, "completed" if result_name in results else "not_started")
        for property_name, result_name in mapping.items()
    }


def read_experiment(experiment_id: str) -> dict[str, Any]:
    path = experiment_path(experiment_id)
    if not path.exists():
        raise FileNotFoundError(experiment_id)
    experiment = json.loads(path.read_text(encoding="utf-8"))
    setup = experiment.get("setup", {})
    migrated = False
    if experiment.get("baseline", {}).get("status") == "completed" and not experiment["baseline"].get("id"):
        experiment["baseline"]["id"] = str(uuid.uuid4())
        migrated = True
    if "evaluations" not in experiment:
        experiment["evaluations"] = []
        migrated = True
    for evaluation in experiment.get("evaluations", []):
        if "property_status" not in evaluation:
            evaluation["property_status"] = property_status_from_results(evaluation)
            migrated = True
    if setup.get("generation_profile") != GENERATION_PROFILE:
        setup["generation_profile"] = GENERATION_PROFILE
        setup["fingerprint"] = fingerprint({key: value for key, value in setup.items() if key != "name" and key != "fingerprint"})
        if experiment.get("baseline", {}).get("status") == "completed":
            experiment["baseline"]["status"] = "stale"
        for run in experiment.get("runs", []):
            if run.get("status") == "completed":
                run["status"] = "stale"
        experiment["status"] = "draft"
        experiment.get("workflow", {})["generate"] = "not_started"
        save_experiment(experiment)
    elif migrated:
        save_experiment(experiment)
    return experiment


def save_experiment(experiment: dict[str, Any]) -> None:
    experiment["updated_at"] = now_iso()
    path = experiment_path(experiment["id"])
    write_json_atomically(path, experiment)


def fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def quantized(value: Any, minimum: float, maximum: float, step: float) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    if not minimum <= number <= maximum:
        return False
    steps = round((number - minimum) / step)
    return abs(number - (minimum + steps * step)) < 1e-8


def strict_integer(value: Any, label: str) -> int:
    """Parse an integer without silently truncating floats or booleans."""
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a whole number.")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"{label} must be a whole number.")
        return int(value)
    text = str(value).strip()
    if not re.fullmatch(r"-?[0-9]+", text):
        raise ValueError(f"{label} must be a whole number.")
    return int(text)


def load_c4_prompts() -> list[str]:
    """Materialize a fixed, locally cached C4 RealNewsLike prompt snapshot."""
    if C4_CACHE_PATH.exists():
        cached = json.loads(C4_CACHE_PATH.read_text(encoding="utf-8"))
        prompts = cached.get("prompts", [])
        if len(prompts) >= MAX_PROMPTS:
            return prompts[:MAX_PROMPTS]

    prompts: list[str] = []
    for offset in range(0, 2_000, 100):
        query = urlencode({
            "dataset": C4_DATASET["dataset"],
            "config": C4_DATASET["config"],
            "split": C4_DATASET["split"],
            "offset": offset,
            "length": 100,
        })
        try:
            with urlopen(f"https://datasets-server.huggingface.co/rows?{query}", timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise ValueError(
                "C4 prompts are not cached and could not be downloaded. Check the connection or use a custom prompt file."
            ) from exc
        for item in payload.get("rows", []):
            text = re.sub(r"\s+", " ", str(item.get("row", {}).get("text", ""))).strip()
            words = text.split()
            if len(words) >= 20:
                prompts.append(" ".join(words[:20]))
        if len(prompts) >= MAX_PROMPTS:
            break
    if len(prompts) < MAX_PROMPTS:
        raise ValueError("The C4 source returned fewer than 499 usable passages.")
    C4_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomically(C4_CACHE_PATH, {"metadata": C4_DATASET, "prompts": prompts[:MAX_PROMPTS]})
    return prompts[:MAX_PROMPTS]


def validate_setup(payload: dict[str, Any]) -> dict[str, Any]:
    name = str(payload.get("name", "")).strip()
    if not name or len(name) > 80:
        raise ValueError("Experiment name must contain 1–80 characters.")

    task = payload.get("task", "open_ended_continuation")
    if task != "open_ended_continuation":
        raise ValueError("Choose open-ended text continuation as the task.")

    source = payload.get("prompt_source", "wise_starter")
    if source not in {"c4_realnewslike", "wise_starter", "custom"}:
        raise ValueError("Unknown prompt source.")

    count = strict_integer(payload.get("prompt_count", 3), "Prompt count")
    custom_prompts = payload.get("custom_prompts") or []
    if source == "custom":
        if not isinstance(custom_prompts, list) or not custom_prompts:
            raise ValueError("Add at least one custom prompt.")
        if len(custom_prompts) > MAX_PROMPTS:
            raise ValueError(f"Custom prompt files can contain at most {MAX_PROMPTS} prompts.")
        cleaned = [str(item).strip() for item in custom_prompts if str(item).strip()]
        if not cleaned:
            raise ValueError("The custom prompt file does not contain usable prompts.")
        if any(len(item) > MAX_PROMPT_CHARS for item in cleaned):
            raise ValueError(f"Each prompt can contain at most {MAX_PROMPT_CHARS:,} characters.")
        prompts = cleaned
        count = len(prompts)
    elif source == "c4_realnewslike":
        if not 1 <= count <= MAX_PROMPTS:
            raise ValueError(f"Prompt count must be between 1 and {MAX_PROMPTS}.")
        prompts = load_c4_prompts()[:count]
    else:
        if not 1 <= count <= len(BUILTIN_PROMPTS):
            raise ValueError(f"Prompt count must be between 1 and {len(BUILTIN_PROMPTS)}.")
        prompts = BUILTIN_PROMPTS[:count]

    generation = payload.get("generation") or {}
    max_new_tokens = strict_integer(generation.get("max_new_tokens", 100), "Response tokens")
    temperature = float(generation.get("temperature", 0.8))
    top_p = float(generation.get("top_p", 0.95))
    top_k = strict_integer(generation.get("top_k", 50), "Top-k")
    seed = strict_integer(generation.get("seed", 42), "Seed")
    if not 1 <= max_new_tokens <= 512:
        raise ValueError("Response tokens must be an integer between 1 and 512.")
    if not quantized(temperature, 0.1, 2.0, 0.1):
        raise ValueError("Temperature must be 0.1–2.0 in increments of 0.1.")
    if not quantized(top_p, 0.1, 1.0, 0.05):
        raise ValueError("Top-p must be 0.1–1.0 in increments of 0.05.")
    if not 1 <= top_k <= 500:
        raise ValueError("Top-k must be an integer between 1 and 500.")
    if not 0 <= seed <= 2_147_483_647:
        raise ValueError("Seed must be between 0 and 2,147,483,647.")

    prompt_snapshot = [
        {"id": f"prompt-{index + 1}", "text": text}
        for index, text in enumerate(prompts)
    ]
    normalized = {
        "name": name,
        "model_id": MODEL_ID,
        "task": task,
        "prompt_source": source,
        "prompt_source_metadata": C4_DATASET if source == "c4_realnewslike" else {"source": "custom upload" if source == "custom" else "WISE legacy curated set"},
        "prompts": prompt_snapshot,
        "generation_profile": GENERATION_PROFILE,
        "generation": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "seed": seed,
        },
    }
    normalized["fingerprint"] = fingerprint({key: value for key, value in normalized.items() if key != "name"})
    return normalized


def validate_kgw(payload: dict[str, Any]) -> dict[str, Any]:
    return validate_kgw_parameters(payload)


def normalize_algorithm(value: Any) -> str:
    algorithm = str(value or "KGW").strip().upper().replace("-", "_").replace(" ", "_")
    if algorithm == "SYNTHID":
        algorithm = "SYNTHID_TEXT"
    if algorithm not in SUPPORTED_ALGORITHMS:
        raise ValueError("Choose a supported watermarking scheme.")
    return algorithm


def validate_configuration(algorithm: Any, parameters: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    normalized = normalize_algorithm(algorithm)
    if normalized == "KGW":
        return normalized, validate_kgw_parameters(parameters)
    if normalized == "SEMSTAMP":
        return normalized, validate_semstamp_parameters(parameters)
    return normalized, validate_synthid_parameters(parameters)


def redacted_summary(experiment: dict[str, Any]) -> dict[str, Any]:
    configurations = experiment.get("configurations", [])
    return {
        "id": experiment["id"],
        "name": experiment["name"],
        "status": experiment["status"],
        "created_at": experiment["created_at"],
        "updated_at": experiment["updated_at"],
        "model_id": experiment["setup"]["model_id"],
        "prompt_count": len(experiment["setup"]["prompts"]),
        "configuration_count": len(configurations),
        "schemes": sorted({item["algorithm"] for item in configurations}),
        "current_stage": experiment.get("current_stage", "setup"),
    }


def safe_experiment(experiment: dict[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(experiment))
    for configuration in result.get("configurations", []):
        parameters = configuration.get("parameters", {})
        if "hash_key" in parameters:
            parameters["hash_key"] = str(parameters["hash_key"])
    return result


def load_model() -> tuple[Any, Any]:
    global tokenizer, model
    with model_lock:
        if tokenizer is not None and model is not None:
            return tokenizer, model
        model_state.update({"status": "loading", "error": None})
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            torch.set_grad_enabled(False)
            tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
            model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
            model.eval()
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
            model_state["status"] = "ready"
            return tokenizer, model
        except Exception as exc:
            model_state.update({"status": "error", "error": str(exc)})
            raise


def build_visible_text_processor(current_tokenizer):
    """Suppress whitespace-only tokens so the configured budget is visible text."""
    import torch
    from transformers import LogitsProcessor

    special_ids = set(current_tokenizer.all_special_ids)
    suppressed = [
        token_id
        for token_id in range(len(current_tokenizer))
        if token_id not in special_ids
        and (lambda value: value == "" or value.isspace())(
            current_tokenizer.decode([token_id], skip_special_tokens=False)
        )
    ]

    class VisibleTextLogitsProcessor(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if suppressed:
                scores[:, torch.tensor(suppressed, device=scores.device)] = -float("inf")
            return scores

    return VisibleTextLogitsProcessor()


def update_job(job_id: str, **values: Any) -> None:
    with jobs_lock:
        jobs[job_id].update(values)
        jobs[job_id]["updated_at"] = now_iso()


def has_live_job(experiment: dict[str, Any]) -> bool:
    job_id = experiment.get("active_job_id")
    with jobs_lock:
        active = jobs.get(job_id) if job_id else None
        if active and active.get("status") in {"queued", "loading_model", "running"}:
            return True
        return any(
            job.get("experiment_id") == experiment.get("id")
            and job.get("status") in {"queued", "loading_model", "running"}
            for job in jobs.values()
        )


def activate_configuration(experiment: dict[str, Any], configuration_id: str) -> dict[str, Any]:
    """Select one scheme workspace and restore its own workflow progress."""
    if has_live_job(experiment):
        raise ValueError("Wait for the active job before switching watermark schemes.")
    configuration = next(
        (item for item in experiment.get("configurations", []) if item.get("id") == configuration_id),
        None,
    )
    if configuration is None:
        raise ValueError("Choose a saved watermark configuration.")

    setup_fingerprint = experiment["setup"]["fingerprint"]
    baseline = experiment.get("baseline", {})
    baseline_ready = (
        baseline.get("status") == "completed"
        and baseline.get("setup_fingerprint") == setup_fingerprint
    )
    run = next(
        (
            item for item in reversed(experiment.get("runs", []))
            if item.get("configuration_id") == configuration_id
            and item.get("status") == "completed"
            and item.get("setup_fingerprint") == setup_fingerprint
            and item.get("configuration_fingerprint") == configuration.get("fingerprint")
        ),
        None,
    )
    evaluation = next(
        (
            item for item in reversed(experiment.get("evaluations", []))
            if item.get("configuration_id") == configuration_id
            and item.get("status") != "stale"
            and item.get("setup_fingerprint") == setup_fingerprint
            and item.get("configuration_fingerprint") == configuration.get("fingerprint")
            and run is not None
            and item.get("watermarked_run_id") == run.get("id")
            and item.get("baseline_run_id") == baseline.get("id")
        ),
        None,
    )
    statuses = property_status_from_results(evaluation) if evaluation else {}
    completed_tests = sum(status == "completed" for status in statuses.values())
    evaluation_status = (
        "complete" if completed_tests == 4
        else "partial" if completed_tests
        else "not_started"
    )

    experiment["active_configuration_id"] = configuration_id
    if evaluation:
        experiment["active_evaluation_id"] = evaluation["id"]
    else:
        experiment.pop("active_evaluation_id", None)
    experiment["current_stage"] = "evaluate" if baseline_ready and run else "generate"
    experiment.setdefault("workflow", {}).update({
        "setup": "complete",
        "configure": "complete",
        "generate": "complete" if baseline_ready and run else "not_started",
        "evaluate": evaluation_status,
        "compare": experiment.get("workflow", {}).get("compare", "not_started"),
    })
    save_experiment(experiment)
    return experiment


def show_comparison(experiment: dict[str, Any], configuration_ids: list[str] | None) -> dict[str, Any]:
    """Record the Compare step only after a comparison builds successfully."""
    if has_live_job(experiment):
        raise ValueError("Wait for the active run before showing comparison results.")
    result = build_comparison(experiment, configuration_ids)
    experiment.setdefault("workflow", {})["compare"] = "complete"
    experiment["current_stage"] = "compare"
    save_experiment(experiment)
    result["workflow"] = dict(experiment["workflow"])
    return result


def complete_experiment(experiment: dict[str, Any]) -> dict[str, Any]:
    """Save and close a study at its current progress, without requiring tests.

    `complete` is the existing record status for a user-saved study. Workflow
    fields describe the actual work completed, including unfinished schemes.
    Saving must never silently change the active scheme or discard other runs.
    """
    if has_live_job(experiment):
        raise ValueError("A run is still in progress. Save when it finishes.")
    active_id = experiment.get("active_configuration_id")
    current_fingerprint = experiment["setup"]["fingerprint"]
    configurations = experiment.get("configurations", [])
    baseline_ready = (
        experiment.get("baseline", {}).get("status") == "completed"
        and experiment.get("baseline", {}).get("setup_fingerprint") == current_fingerprint
    )
    ready_runs = {}
    completed_tests = {}
    for configuration in configurations:
        configuration_id = configuration["id"]
        run = next((
            item for item in reversed(experiment.get("runs", []))
            if item.get("configuration_id") == configuration_id
            and item.get("status") == "completed"
            and item.get("setup_fingerprint") == current_fingerprint
            and item.get("configuration_fingerprint") == configuration.get("fingerprint")
        ), None)
        if not baseline_ready or not run:
            completed_tests[configuration_id] = 0
            continue
        ready_runs[configuration_id] = run
        evaluation = next((
            item for item in reversed(experiment.get("evaluations", []))
            if item.get("status") != "stale"
            and item.get("configuration_id") == configuration_id
            and item.get("setup_fingerprint") == current_fingerprint
            and item.get("configuration_fingerprint") == configuration.get("fingerprint")
            and item.get("watermarked_run_id") == run.get("id")
            and item.get("baseline_run_id") == experiment["baseline"].get("id")
        ), None)
        completed_tests[configuration_id] = sum(
            status == "completed" for status in property_status_from_results(evaluation).values()
        ) if evaluation else 0
    generation_complete = bool(configurations) and len(ready_runs) == len(configurations)
    evaluation_complete = bool(configurations) and all(count == 4 for count in completed_tests.values())
    evaluation_started = any(completed_tests.values())
    experiment["status"] = "complete"
    experiment["current_stage"] = "evaluate" if completed_tests.get(active_id, 0) else "generate" if configurations else "configure"
    experiment["saved_at"] = now_iso()
    if generation_complete:
        experiment["completed_at"] = experiment["saved_at"]
    else:
        experiment.pop("completed_at", None)
    experiment.pop("active_job_id", None)
    experiment["workflow"].update(
        {
            "generate": "complete" if generation_complete else "partial" if baseline_ready or ready_runs else "not_started",
            "evaluate": "complete" if evaluation_complete else "partial" if evaluation_started else "skipped",
            "compare": "complete" if experiment["workflow"].get("compare") == "complete" else "skipped",
        }
    )
    save_experiment(experiment)
    return experiment


def delete_experiment(experiment_id: str) -> dict[str, Any]:
    """Delete an experiment record first, then clean derived artifacts best-effort.

    Removing the authoritative JSON before derived artifacts prevents a locked or
    externally-synced artifact directory from making an experiment impossible to
    delete from the product.
    """
    path = experiment_path(experiment_id)
    if not path.exists():
        return {"deleted": experiment_id, "already_deleted": True, "artifacts_pending": False}
    experiment = read_experiment(experiment_id)
    if has_live_job(experiment):
        raise RuntimeError("experiment_busy")

    path.unlink()
    with jobs_lock:
        for job_id in [job_id for job_id, job in jobs.items() if job.get("experiment_id") == experiment_id]:
            jobs.pop(job_id, None)

    artifacts_pending = False
    for evaluation in experiment.get("evaluations", []):
        try:
            artifact_directory = evaluation_artifact_path(evaluation["id"], "completeness").parent
            if artifact_directory.exists():
                shutil.rmtree(artifact_directory)
        except (KeyError, ValueError, OSError):
            # The experiment itself is gone; an orphaned derived artifact must
            # not resurrect it or turn a successful delete into a UI failure.
            artifacts_pending = True
    return {
        "deleted": experiment_id,
        "already_deleted": False,
        "artifacts_pending": artifacts_pending,
    }


def generate_one_response(
    *,
    current_tokenizer: Any,
    current_model: Any,
    visible_text_processor: Any,
    prompt_id: str,
    prompt_text: str,
    generation: dict[str, Any],
    sampling_seed: int,
    configuration: dict[str, Any] | None = None,
    progress=None,
) -> dict[str, Any]:
    """Generate one continuation through the scheme's official generation path."""
    import torch
    from transformers import LogitsProcessorList

    encoded = current_tokenizer(prompt_text, return_tensors="pt")
    prompt_length = encoded["input_ids"].shape[1]
    torch.manual_seed(sampling_seed)
    started = time.perf_counter()
    requested_tokens = generation["max_new_tokens"]
    if configuration and normalize_algorithm(configuration.get("algorithm")) == "SEMSTAMP":
        continuation_ids, metadata = generate_semstamp(
            model=current_model, tokenizer=current_tokenizer, prompt=prompt_text,
            generation=generation, parameters=configuration["parameters"],
            visible_text_processor=visible_text_processor,
            progress=progress,
        )
        if not continuation_ids:
            raise RuntimeError("SemStamp produced no continuation. Try a longer response budget.")
        return {
            "prompt_id": prompt_id, "prompt": prompt_text,
            "continuation": current_tokenizer.decode(continuation_ids, skip_special_tokens=True).strip(),
            "prompt_token_ids": encoded["input_ids"][0].tolist(),
            "continuation_token_ids": continuation_ids, "sampling_seed": sampling_seed,
            "requested_token_count": requested_tokens, "token_count": len(continuation_ids),
            "latency_seconds": round(time.perf_counter() - started, 3),
            "watermark_metadata": metadata,
        }
    processors = [visible_text_processor]
    kwargs: dict[str, Any] = {
        "max_new_tokens": requested_tokens,
        "min_new_tokens": requested_tokens,
        "do_sample": True,
        "temperature": generation["temperature"],
        "top_p": generation["top_p"],
        "top_k": generation.get("top_k", 50),
        "pad_token_id": current_tokenizer.pad_token_id,
    }
    if configuration is not None:
        algorithm = normalize_algorithm(configuration.get("algorithm"))
        if algorithm == "KGW":
            processors.append(build_kgw_processor(len(current_tokenizer), configuration["parameters"]))
        else:
            # The official Transformers configuration constructs fresh internal
            # SynthID state for every generate call. Reusing a logits processor
            # would leak context-history state between independent responses.
            kwargs["watermarking_config"] = build_synthid_watermarking_config(configuration["parameters"])
    kwargs["logits_processor"] = LogitsProcessorList(processors)
    with torch.inference_mode():
        output = current_model.generate(**encoded, **kwargs)
    continuation_ids = output[0, prompt_length:].tolist()
    if len(continuation_ids) != requested_tokens:
        raise RuntimeError(
            f"Model returned {len(continuation_ids)} tokens; expected exactly {requested_tokens}."
        )
    return {
        "prompt_id": prompt_id,
        "prompt": prompt_text,
        "continuation": current_tokenizer.decode(continuation_ids, skip_special_tokens=True).strip(),
        "prompt_token_ids": encoded["input_ids"][0].tolist(),
        "continuation_token_ids": continuation_ids,
        "sampling_seed": sampling_seed,
        "requested_token_count": requested_tokens,
        "token_count": len(continuation_ids),
        "latency_seconds": round(time.perf_counter() - started, 3),
    }


def run_generation(job: dict[str, Any]) -> None:
    experiment = read_experiment(job["experiment_id"])
    setup = experiment["setup"]
    prompts = setup["prompts"]
    update_job(job["id"], status="loading_model", message=f"Loading {MODEL_ID}")
    current_tokenizer, current_model = load_model()

    configuration = None
    if job["kind"] == "watermarked":
        configuration = next(
            (item for item in experiment["configurations"] if item["id"] == job["configuration_id"]),
            None,
        )
        if configuration is None:
            raise ValueError("The selected configuration no longer exists.")
        baseline = experiment.get("baseline", {})
        if baseline.get("status") != "completed" or baseline.get("setup_fingerprint") != setup["fingerprint"]:
            raise ValueError("The shared baseline does not match the current setup. Regenerate it first.")

    visible_text_processor = build_visible_text_processor(current_tokenizer)

    responses = []
    for index, prompt in enumerate(prompts):
        update_job(
            job["id"],
            status="running",
            completed_items=index,
            total_items=len(prompts),
            message=f"Generating response {index + 1} of {len(prompts)}",
        )
        prompt_seed = setup["generation"]["seed"] + index
        responses.append(
            generate_one_response(
                current_tokenizer=current_tokenizer,
                current_model=current_model,
                visible_text_processor=visible_text_processor,
                prompt_id=prompt["id"],
                prompt_text=prompt["text"],
                generation=setup["generation"],
                sampling_seed=prompt_seed,
                configuration=configuration,
                progress=(lambda sentence, attempt: update_job(
                    job["id"], message=f"Response {index + 1} of {len(prompts)} · sentence {sentence} · attempt {attempt}/{configuration['parameters']['max_trials']}",
                )) if configuration and configuration.get("algorithm") == "SEMSTAMP" else None,
            )
        )

    experiment = read_experiment(job["experiment_id"])
    if experiment["setup"]["fingerprint"] != setup["fingerprint"]:
        raise ValueError("Setup changed during generation; these responses were not saved.")
    run_payload = {
        "id": str(uuid.uuid4()),
        "status": "completed",
        "setup_fingerprint": setup["fingerprint"],
        "model_id": MODEL_ID,
        "generation_profile": GENERATION_PROFILE,
        "generation_parameters": setup["generation"],
        "vocab_size": len(current_tokenizer),
        "completed_at": now_iso(),
        "responses": responses,
    }
    if job["kind"] == "baseline":
        for evaluation in experiment.get("evaluations", []):
            if evaluation.get("status") != "stale":
                evaluation["status"] = "stale"
        experiment["baseline"] = run_payload
    else:
        for item in experiment.get("configurations", []):
            if item.get("id") == configuration["id"]:
                item.pop("generation_error", None)
        run_payload.update(
            {
                "configuration_id": job["configuration_id"],
                "algorithm": configuration["algorithm"],
                "configuration_fingerprint": configuration["fingerprint"],
            }
        )
        experiment["runs"] = [
            item for item in experiment.get("runs", [])
            if item["configuration_id"] != job["configuration_id"]
        ] + [run_payload]
        for evaluation in experiment.get("evaluations", []):
            if evaluation.get("configuration_id") == job["configuration_id"] and evaluation.get("status") != "stale":
                evaluation["status"] = "stale"
    experiment["status"] = "ready"
    experiment.pop("active_job_id", None)
    active_id = experiment.get("active_configuration_id")
    active_configuration = next((item for item in experiment.get("configurations", []) if item["id"] == active_id), None)
    matched_run_ready = any(
        item.get("status") == "completed"
        and item.get("configuration_id") == active_id
        and item.get("setup_fingerprint") == setup["fingerprint"]
        and active_configuration is not None
        and item.get("configuration_fingerprint") == active_configuration.get("fingerprint")
        for item in experiment.get("runs", [])
    )
    generation_complete = experiment.get("baseline", {}).get("status") == "completed" and matched_run_ready
    experiment["workflow"]["generate"] = "complete" if generation_complete else "in_progress"
    experiment["current_stage"] = "evaluate" if generation_complete else "generate"
    save_experiment(experiment)
    update_job(
        job["id"],
        status="completed",
        completed_items=len(prompts),
        total_items=len(prompts),
        message="Generation complete",
    )


def detect_token_ids(
    configuration: dict[str, Any],
    current_tokenizer: Any,
    prompt_token_ids: list[int],
    continuation_token_ids: list[int],
) -> dict[str, Any]:
    """Run the detector paired with a saved configuration."""
    algorithm = normalize_algorithm(configuration.get("algorithm"))
    if algorithm == "SEMSTAMP":
        return SemStampDetector(current_tokenizer, configuration["parameters"]).score(
            prompt_token_ids, continuation_token_ids
        )
    if algorithm == "KGW":
        return detect_kgw(
            prompt_token_ids,
            continuation_token_ids,
            len(current_tokenizer),
            configuration["parameters"],
        )
    return detect_synthid(
        prompt_token_ids,
        continuation_token_ids,
        configuration["parameters"],
        eos_token_id=current_tokenizer.eos_token_id,
    )


def detect_test_bench_text(
    experiment: dict[str, Any],
    configuration_id: Any,
    text: Any,
    prompt: Any = "",
) -> dict[str, Any]:
    configuration = next(
        (item for item in experiment.get("configurations", []) if item.get("id") == configuration_id),
        None,
    )
    if configuration is None:
        raise ValueError("Select a saved watermark configuration.")
    text_value = str(text or "").strip()
    prompt_value = str(prompt or "").strip()
    if not text_value:
        raise ValueError("Text to detect cannot be empty.")
    if len(text_value) > MAX_DETECT_TEXT_CHARS:
        raise ValueError(f"Text to detect can contain at most {MAX_DETECT_TEXT_CHARS:,} characters.")
    if len(prompt_value) > MAX_PROMPT_CHARS:
        raise ValueError(f"Detector context can contain at most {MAX_PROMPT_CHARS:,} characters.")

    current_tokenizer, _ = load_model()
    target_ids = current_tokenizer(text_value, add_special_tokens=False)["input_ids"]
    if prompt_value:
        prompt_ids = current_tokenizer(prompt_value, add_special_tokens=False)["input_ids"]
        continuation_ids = target_ids
        detection_mode = "prompt_and_continuation"
    elif normalize_algorithm(configuration.get("algorithm")) == "KGW" and target_ids:
        # KGW's left-context partition needs one preceding token. When the user
        # supplies standalone text, use its first token only as detector context.
        prompt_ids = target_ids[:1]
        continuation_ids = target_ids[1:]
        detection_mode = "standalone_text"
    else:
        prompt_ids = []
        continuation_ids = target_ids
        detection_mode = "standalone_text"
    detection = detect_token_ids(configuration, current_tokenizer, prompt_ids, continuation_ids)
    return {
        "algorithm": normalize_algorithm(configuration.get("algorithm")),
        "configuration_id": configuration["id"],
        "detection_mode": detection_mode,
        "input_token_count": len(target_ids),
        "detection": detection,
    }


def run_test_bench_generation(job: dict[str, Any]) -> None:
    """Generate an ephemeral matched pair without changing benchmark data."""
    experiment = read_experiment(job["experiment_id"])
    configuration = next(
        (item for item in experiment.get("configurations", []) if item.get("id") == job["configuration_id"]),
        None,
    )
    if configuration is None or configuration.get("fingerprint") != job.get("configuration_fingerprint"):
        raise ValueError("The selected watermark configuration changed. Start the test again.")
    if experiment["setup"].get("fingerprint") != job.get("setup_fingerprint"):
        raise ValueError("The experiment setup changed. Start the test again.")

    update_job(job["id"], status="loading_model", message=f"Loading {MODEL_ID}")
    current_tokenizer, current_model = load_model()
    visible_text_processor = build_visible_text_processor(current_tokenizer)
    generation = experiment["setup"]["generation"]
    seed = generation["seed"]
    update_job(job["id"], status="running", completed_items=0, total_items=2, message="Generating unwatermarked text")
    baseline = generate_one_response(
        current_tokenizer=current_tokenizer,
        current_model=current_model,
        visible_text_processor=visible_text_processor,
        prompt_id="test-bench-prompt",
        prompt_text=job["prompt"],
        generation=generation,
        sampling_seed=seed,
    )
    update_job(job["id"], status="running", completed_items=1, total_items=2, message="Generating watermarked text")
    watermarked = generate_one_response(
        current_tokenizer=current_tokenizer,
        current_model=current_model,
        visible_text_processor=visible_text_processor,
        prompt_id="test-bench-prompt",
        prompt_text=job["prompt"],
        generation=generation,
        sampling_seed=seed,
        configuration=configuration,
    )
    result = {
        "prompt": job["prompt"],
        "algorithm": normalize_algorithm(configuration.get("algorithm")),
        "configuration_id": configuration["id"],
        "generation_parameters": generation,
        "baseline": {
            **baseline,
            "detection": detect_token_ids(
                configuration,
                current_tokenizer,
                baseline["prompt_token_ids"],
                baseline["continuation_token_ids"],
            ),
        },
        "watermarked": {
            **watermarked,
            "detection": detect_token_ids(
                configuration,
                current_tokenizer,
                watermarked["prompt_token_ids"],
                watermarked["continuation_token_ids"],
            ),
        },
        "saved_to_experiment": False,
    }
    update_job(
        job["id"],
        status="completed",
        completed_items=2,
        total_items=2,
        message="Test bench generation complete",
        result=result,
    )


def run_evaluation(job: dict[str, Any]) -> None:
    experiment = read_experiment(job["experiment_id"])
    setup = experiment["setup"]
    configuration = next(
        (item for item in experiment.get("configurations", []) if item["id"] == job["configuration_id"]),
        None,
    )
    if configuration is None:
        raise ValueError("The selected configuration no longer exists.")
    baseline = experiment.get("baseline", {})
    watermarked = next(
        (item for item in experiment.get("runs", []) if item.get("configuration_id") == configuration["id"]),
        None,
    )
    if (
        baseline.get("status") != "completed"
        or baseline.get("setup_fingerprint") != setup["fingerprint"]
        or watermarked is None
        or watermarked.get("status") != "completed"
        or watermarked.get("setup_fingerprint") != setup["fingerprint"]
        or watermarked.get("configuration_fingerprint") != configuration["fingerprint"]
    ):
        raise ValueError("Generate matching baseline and watermarked responses before evaluation.")

    update_job(job["id"], status="loading_model", message=f"Loading {MODEL_ID}")
    current_tokenizer, current_model = load_model()
    if baseline.get("vocab_size", len(current_tokenizer)) != len(current_tokenizer) or watermarked.get("vocab_size", len(current_tokenizer)) != len(current_tokenizer):
        raise ValueError("The tokenizer vocabulary differs from the generation run.")

    def report(completed: int, total: int, message: str) -> None:
        update_job(job["id"], status="running", completed_items=completed, total_items=total, message=message)

    property_name = job["property"]
    if property_name == "completeness":
        result = evaluate_completeness(
            watermarked_responses=watermarked["responses"],
            algorithm=configuration["algorithm"],
            parameters=configuration["parameters"],
            tokenizer=current_tokenizer,
            progress=report,
        )
    elif property_name == "soundness":
        result = evaluate_soundness(
            baseline_responses=baseline["responses"],
            algorithm=configuration["algorithm"],
            parameters=configuration["parameters"],
            tokenizer=current_tokenizer,
            progress=report,
        )
    elif property_name == "quality":
        result = evaluate_quality(
            baseline_responses=baseline["responses"],
            watermarked_responses=watermarked["responses"],
            algorithm=configuration["algorithm"],
            model=current_model,
            progress=report,
        )
    elif property_name == "robustness":
        result = evaluate_robustness(
            watermarked_responses=watermarked["responses"],
            algorithm=configuration["algorithm"],
            parameters=configuration["parameters"],
            tokenizer=current_tokenizer,
            attacks=job["options"]["attacks"],
            rates=job["options"]["rates"],
            attack_seed=job["options"]["attack_seed"],
            progress=report,
        )
    else:
        raise ValueError("Unknown evaluation property.")

    experiment = read_experiment(job["experiment_id"])
    current_configuration = next(
        (item for item in experiment.get("configurations", []) if item["id"] == configuration["id"]),
        None,
    )
    if (
        experiment["setup"]["fingerprint"] != setup["fingerprint"]
        or current_configuration is None
        or current_configuration["fingerprint"] != configuration["fingerprint"]
        or experiment.get("baseline", {}).get("id") != baseline.get("id")
        or next((item for item in experiment.get("runs", []) if item.get("configuration_id") == configuration["id"]), {}).get("id") != watermarked.get("id")
    ):
        raise ValueError("The experiment changed during evaluation; results were not saved.")
    evaluation = next((item for item in experiment.get("evaluations", []) if item["id"] == job["evaluation_id"]), None)
    if evaluation is None or evaluation.get("status") == "stale":
        raise ValueError("The evaluation snapshot is no longer current.")
    evaluation["profile"] = EVALUATION_PROFILE
    evaluation["algorithm"] = configuration["algorithm"]
    save_evaluation_artifact(evaluation["id"], property_name, result)
    result_key = "detection" if property_name == "completeness" else property_name
    if property_name == "robustness":
        compact_result = {
            "conditions": [
                {"attack": condition["attack"], "rate": condition["rate"], "summary": condition["summary"]}
                for condition in result["conditions"]
            ]
        }
    else:
        compact_result = {"summary": result["summary"]}
    evaluation.setdefault("results", {})[result_key] = compact_result
    evaluation.setdefault("property_status", {})[property_name] = "completed"
    evaluation.setdefault("property_options", {})[property_name] = job["options"]
    evaluation["updated_at"] = now_iso()
    all_complete = all(value == "completed" for value in evaluation["property_status"].values())
    evaluation["status"] = "completed" if all_complete else "partial"
    if all_complete:
        evaluation["completed_at"] = now_iso()
    experiment["active_evaluation_id"] = evaluation["id"]
    experiment["status"] = "ready"
    experiment["current_stage"] = "evaluate"
    experiment["workflow"]["evaluate"] = "complete" if all_complete else "in_progress"
    experiment.pop("active_job_id", None)
    save_experiment(experiment)
    update_job(job["id"], status="completed", message=f"{property_name.title()} complete")


def generation_worker() -> None:
    while True:
        job = generation_queue.get()
        try:
            if job["kind"] == "evaluation":
                run_evaluation(job)
            elif job["kind"] == "test_bench_generation":
                run_test_bench_generation(job)
            else:
                run_generation(job)
        except Exception as exc:
            traceback.print_exc()
            update_job(job["id"], status="failed", message=str(exc))
            if job["kind"] == "test_bench_generation":
                continue
            try:
                experiment = read_experiment(job["experiment_id"])
                experiment["status"] = "draft"
                experiment.pop("active_job_id", None)
                if job["kind"] == "baseline":
                    experiment["baseline"] = {"status": "not_started", "responses": [], "generation_error": str(exc)}
                if job["kind"] == "watermarked":
                    for configuration in experiment.get("configurations", []):
                        if configuration.get("id") == job.get("configuration_id"):
                            configuration["generation_error"] = str(exc)
                if job["kind"] in {"baseline", "watermarked"}:
                    experiment["current_stage"] = "generate"
                if job["kind"] == "evaluation":
                    evaluation = next(
                        (item for item in experiment.get("evaluations", []) if item.get("id") == job.get("evaluation_id")),
                        None,
                    )
                    if evaluation is not None:
                        evaluation.setdefault("property_status", {})[job.get("property", "completeness")] = "failed"
                        evaluation["last_error"] = str(exc)
                        completed = any(value == "completed" for value in evaluation["property_status"].values())
                        evaluation["status"] = "partial" if completed else "failed"
                    experiment["workflow"]["evaluate"] = "in_progress"
                save_experiment(experiment)
            except Exception:
                pass
        finally:
            generation_queue.task_done()


threading.Thread(target=generation_worker, name="wise-generation-worker", daemon=True).start()


class WISEHandler(SimpleHTTPRequestHandler):
    server_version = "WISE/0.1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(APP_DIR), **kwargs)

    def log_message(self, format_string: str, *args: Any) -> None:
        print(f"[{self.log_date_time_string()}] {format_string % args}")

    def end_headers(self) -> None:
        # WISE is a local development product; always serve the current UI build.
        # This prevents long-open experiment tabs from reusing obsolete HTML/JS.
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValueError("Invalid request size.")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def route_parts(self) -> list[str]:
        return [part for part in urlparse(self.path).path.split("/") if part]

    def do_GET(self) -> None:
        parts = self.route_parts()
        if not parts or parts[0] != "api":
            return super().do_GET()
        try:
            if parts == ["api", "health"]:
                self.send_json(
                    {
                        "status": "ok",
                        "model": {"id": MODEL_ID, **model_state},
                        "device": "cpu",
                        "queued_jobs": generation_queue.qsize(),
                    }
                )
                return
            if parts == ["api", "experiments"]:
                experiments = []
                for path in DATA_DIR.glob("*.json"):
                    try:
                        experiments.append(redacted_summary(read_experiment(path.stem)))
                    except (json.JSONDecodeError, KeyError):
                        continue
                experiments.sort(key=lambda item: item["updated_at"], reverse=True)
                self.send_json({"experiments": experiments})
                return
            if len(parts) == 3 and parts[:2] == ["api", "experiments"]:
                self.send_json(safe_experiment(read_experiment(parts[2])))
                return
            if len(parts) == 3 and parts[:2] == ["api", "jobs"]:
                with jobs_lock:
                    job = jobs.get(parts[2])
                    if job is None:
                        raise FileNotFoundError(parts[2])
                    self.send_json(job)
                return
            if (
                len(parts) == 8
                and parts[:2] == ["api", "experiments"]
                and parts[3] == "evaluations"
                and parts[5] == "sections"
                and parts[7] == "samples"
            ):
                experiment = read_experiment(parts[2])
                evaluation = next((item for item in experiment.get("evaluations", []) if item.get("id") == parts[4]), None)
                if evaluation is None:
                    raise FileNotFoundError(parts[4])
                property_name = parts[6]
                path = evaluation_artifact_path(evaluation["id"], property_name)
                if path.exists():
                    result = json.loads(path.read_text(encoding="utf-8"))
                else:
                    legacy_key = "detection" if property_name == "completeness" else property_name
                    result = evaluation.get("results", {}).get(legacy_key)
                    if result is None:
                        raise FileNotFoundError(property_name)
                query = parse_qs(urlparse(self.path).query)
                if property_name == "robustness":
                    attack = query.get("attack", [""])[0]
                    rate_text = query.get("rate", [""])[0]
                    condition = next(
                        (
                            item for item in result.get("conditions", [])
                            if (not attack or item.get("attack") == attack)
                            and (not rate_text or abs(float(item.get("rate", 0)) - float(rate_text)) < 1e-9)
                        ),
                        None,
                    )
                    samples = list(condition.get("samples", [])) if condition else []
                    samples.sort(key=lambda item: (bool(item.get("is_watermarked")), item.get("z_score", 0)))
                else:
                    samples = list(result.get("samples", []))
                    if property_name == "completeness":
                        samples.sort(key=lambda item: (bool(item.get("is_watermarked")), item.get("z_score", 0)))
                    elif property_name == "soundness":
                        samples.sort(key=lambda item: (not bool(item.get("is_watermarked")), -item.get("z_score", 0)))
                    elif property_name == "quality":
                        samples.sort(
                            key=lambda item: item.get("watermarked_perplexity", 0) / max(item.get("baseline_perplexity", 1e-12), 1e-12),
                            reverse=True,
                        )
                evidence_filter = query.get("filter", ["all"])[0]
                if evidence_filter == "detected":
                    samples = [item for item in samples if item.get("is_watermarked")]
                elif evidence_filter in {"missed", "flagged"}:
                    expected = evidence_filter == "flagged"
                    samples = [item for item in samples if bool(item.get("is_watermarked")) == expected]
                offset = max(0, strict_integer(query.get("offset", [0])[0], "Offset"))
                limit = min(25, max(1, strict_integer(query.get("limit", [25])[0], "Limit")))
                self.send_json({"samples": samples[offset:offset + limit], "offset": offset, "limit": limit, "total": len(samples)})
                return
            self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except FileNotFoundError:
            self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def do_POST(self) -> None:
        parts = self.route_parts()
        try:
            payload = self.read_json()
            if len(parts) == 4 and parts[:2] == ["api", "experiments"] and parts[3] == "comparison":
                experiment = read_experiment(parts[2])
                self.send_json(show_comparison(experiment, payload.get("configuration_ids")))
                return
            if parts == ["api", "experiments"]:
                setup = validate_setup(payload.get("setup") or {})
                timestamp = now_iso()
                experiment = {
                    "id": str(uuid.uuid4()),
                    "name": setup["name"],
                    "status": "draft",
                    "created_at": timestamp,
                    "updated_at": timestamp,
                    "current_stage": "configure",
                    "setup": setup,
                    "configurations": [],
                    "active_configuration_id": None,
                    "baseline": {"status": "not_started", "responses": []},
                    "runs": [],
                    "evaluations": [],
                    "workflow": {
                        "setup": "complete",
                        "configure": "not_started",
                        "generate": "not_started",
                        "evaluate": "not_started",
                        "compare": "not_started",
                    },
                }
                save_experiment(experiment)
                self.send_json(safe_experiment(experiment), HTTPStatus.CREATED)
                return
            if len(parts) == 4 and parts[:2] == ["api", "experiments"] and parts[3] == "configurations":
                experiment = read_experiment(parts[2])
                algorithm, parameters = validate_configuration(
                    payload.get("algorithm", "KGW"), payload.get("parameters") or {}
                )
                if any(item.get("algorithm") == algorithm for item in experiment.get("configurations", [])):
                    raise ValueError(
                        f"{algorithm.replace('_TEXT', '-Text')} is already configured in this experiment. "
                        "Select its existing configuration."
                    )
                configuration = {
                    "id": str(uuid.uuid4()),
                    "algorithm": algorithm,
                    "created_at": now_iso(),
                    "parameters": parameters,
                    "fingerprint": fingerprint({"algorithm": algorithm, "parameters": parameters}),
                }
                experiment["configurations"].append(configuration)
                experiment["active_configuration_id"] = configuration["id"]
                experiment["current_stage"] = "generate"
                experiment["status"] = "draft"
                experiment["workflow"]["configure"] = "complete"
                experiment["workflow"]["generate"] = "not_started"
                experiment["workflow"]["evaluate"] = "not_started"
                experiment["workflow"]["compare"] = "not_started"
                save_experiment(experiment)
                self.send_json(safe_experiment(experiment), HTTPStatus.CREATED)
                return
            if len(parts) == 4 and parts[:2] == ["api", "experiments"] and parts[3] == "runs":
                experiment = read_experiment(parts[2])
                if has_live_job(experiment):
                    raise ValueError("Another experiment job is already running.")
                kind = payload.get("kind")
                if kind not in {"baseline", "watermarked"}:
                    raise ValueError("Unknown run type.")
                configuration_id = payload.get("configuration_id")
                if kind == "watermarked":
                    baseline = experiment.get("baseline", {})
                    if baseline.get("status") != "completed":
                        raise ValueError("Generate the shared baseline first.")
                    if baseline.get("setup_fingerprint") != experiment["setup"]["fingerprint"]:
                        raise ValueError("The shared baseline was generated with different setup parameters.")
                    if not any(item["id"] == configuration_id for item in experiment["configurations"]):
                        raise ValueError("Select a saved watermark configuration.")
                job_id = str(uuid.uuid4())
                job = {
                    "id": job_id,
                    "experiment_id": experiment["id"],
                    "configuration_id": configuration_id,
                    "kind": kind,
                    "status": "queued",
                    "message": "Queued",
                    "completed_items": 0,
                    "total_items": len(experiment["setup"]["prompts"]),
                    "created_at": now_iso(),
                    "updated_at": now_iso(),
                }
                with jobs_lock:
                    jobs[job_id] = job
                experiment["status"] = "generating"
                experiment["current_stage"] = "generate"
                experiment["active_job_id"] = job_id
                experiment["workflow"]["generate"] = "in_progress"
                experiment["workflow"]["compare"] = "not_started"
                if kind == "baseline":
                    experiment["baseline"] = {"status": "running", "responses": []}
                save_experiment(experiment)
                generation_queue.put(job)
                self.send_json(job, HTTPStatus.ACCEPTED)
                return
            if (
                len(parts) == 5
                and parts[:2] == ["api", "experiments"]
                and parts[3:] == ["test-bench", "generations"]
            ):
                experiment = read_experiment(parts[2])
                if has_live_job(experiment):
                    raise ValueError("Another experiment job is already running.")
                configuration_id = payload.get("configuration_id")
                configuration = next(
                    (item for item in experiment.get("configurations", []) if item.get("id") == configuration_id),
                    None,
                )
                if configuration is None:
                    raise ValueError("Select a saved watermark configuration.")
                prompt = str(payload.get("prompt") or "").strip()
                if not prompt:
                    raise ValueError("Test prompt cannot be empty.")
                if len(prompt) > MAX_PROMPT_CHARS:
                    raise ValueError(f"Test prompt can contain at most {MAX_PROMPT_CHARS:,} characters.")
                job_id = str(uuid.uuid4())
                job = {
                    "id": job_id,
                    "experiment_id": experiment["id"],
                    "configuration_id": configuration["id"],
                    "configuration_fingerprint": configuration["fingerprint"],
                    "setup_fingerprint": experiment["setup"]["fingerprint"],
                    "kind": "test_bench_generation",
                    "prompt": prompt,
                    "status": "queued",
                    "message": "Queued",
                    "completed_items": 0,
                    "total_items": 2,
                    "created_at": now_iso(),
                    "updated_at": now_iso(),
                }
                with jobs_lock:
                    jobs[job_id] = job
                generation_queue.put(job)
                self.send_json(job, HTTPStatus.ACCEPTED)
                return
            if (
                len(parts) == 5
                and parts[:2] == ["api", "experiments"]
                and parts[3:] == ["test-bench", "detections"]
            ):
                experiment = read_experiment(parts[2])
                result = detect_test_bench_text(
                    experiment,
                    payload.get("configuration_id"),
                    payload.get("text"),
                    payload.get("prompt", ""),
                )
                self.send_json(result)
                return
            if len(parts) == 4 and parts[:2] == ["api", "experiments"] and parts[3] == "evaluations":
                experiment = read_experiment(parts[2])
                if has_live_job(experiment):
                    raise ValueError("Another experiment job is already running.")
                configuration_id = payload.get("configuration_id")
                configuration = next(
                    (item for item in experiment.get("configurations", []) if item["id"] == configuration_id),
                    None,
                )
                if configuration is None:
                    raise ValueError("Select a saved watermark configuration.")
                baseline = experiment.get("baseline", {})
                run = next(
                    (item for item in experiment.get("runs", []) if item.get("configuration_id") == configuration_id),
                    None,
                )
                current_fingerprint = experiment["setup"]["fingerprint"]
                if (
                    baseline.get("status") != "completed"
                    or baseline.get("setup_fingerprint") != current_fingerprint
                    or run is None
                    or run.get("status") != "completed"
                    or run.get("setup_fingerprint") != current_fingerprint
                    or run.get("configuration_fingerprint") != configuration["fingerprint"]
                ):
                    raise ValueError("Generate matching baseline and watermarked responses before evaluation.")
                property_name = str(payload.get("property", "completeness"))
                if property_name not in {"completeness", "soundness", "quality", "robustness"}:
                    raise ValueError("Unknown evaluation property.")
                attacks: list[str] = []
                rates: list[float] = []
                if property_name == "robustness":
                    allowed_attacks = {"random_token_substitution", "random_token_deletion", "random_synonym_substitution"}
                    requested_attacks = payload.get("attacks", ["random_token_substitution", "random_token_deletion"])
                    attacks = list(dict.fromkeys(str(item) for item in requested_attacks))
                    if not attacks or any(item not in allowed_attacks for item in attacks):
                        raise ValueError("Choose at least one supported robustness attack.")
                    rates = sorted(set(float(rate) for rate in payload.get("rates", [0.1, 0.2, 0.3])))
                    if not rates or any(rate not in {0.1, 0.2, 0.3} for rate in rates):
                        raise ValueError("Attack strengths must be 10%, 20%, or 30%.")
                evaluation = next(
                    (
                        item for item in reversed(experiment.get("evaluations", []))
                        if item.get("status") != "stale"
                        and item.get("configuration_id") == configuration_id
                        and item.get("setup_fingerprint") == current_fingerprint
                        and item.get("configuration_fingerprint") == configuration["fingerprint"]
                        and item.get("baseline_run_id") == baseline.get("id")
                        and item.get("watermarked_run_id") == run.get("id")
                    ),
                    None,
                )
                if evaluation is None:
                    evaluation = {
                        "id": str(uuid.uuid4()),
                        "schema_version": 2,
                        "status": "running",
                        "profile": EVALUATION_PROFILE,
                        "algorithm": configuration["algorithm"],
                        "configuration_id": configuration_id,
                        "configuration_fingerprint": configuration["fingerprint"],
                        "setup_fingerprint": current_fingerprint,
                        "baseline_run_id": baseline["id"],
                        "watermarked_run_id": run["id"],
                        "property_status": {name: "not_started" for name in ("completeness", "soundness", "quality", "robustness")},
                        "property_options": {},
                        "results": {},
                        "created_at": now_iso(),
                        "updated_at": now_iso(),
                    }
                    experiment.setdefault("evaluations", []).append(evaluation)
                evaluation_id = evaluation["id"]
                job_id = str(uuid.uuid4())
                options = {
                    "attacks": attacks,
                    "rates": rates,
                    "attack_seed": strict_integer(payload.get("attack_seed", experiment["setup"]["generation"]["seed"]), "Attack seed"),
                    "ignore_repeated_ngrams": True,
                    "quality_metric": "base_model_conditional_perplexity",
                }
                prompt_count = len(experiment["setup"]["prompts"])
                total_items = prompt_count * (2 if property_name == "quality" else len(attacks) * len(rates) if property_name == "robustness" else 1)
                job = {
                    "id": job_id,
                    "evaluation_id": evaluation_id,
                    "experiment_id": experiment["id"],
                    "configuration_id": configuration_id,
                    "kind": "evaluation",
                    "property": property_name,
                    "status": "queued",
                    "message": "Queued",
                    "completed_items": 0,
                    "total_items": total_items,
                    "options": options,
                    "created_at": now_iso(),
                    "updated_at": now_iso(),
                }
                with jobs_lock:
                    jobs[job_id] = job
                experiment["status"] = "evaluating"
                experiment["current_stage"] = "evaluate"
                experiment["active_job_id"] = job_id
                experiment["active_evaluation_id"] = evaluation_id
                evaluation["status"] = "running"
                evaluation["property_status"] = property_status_from_results(evaluation)
                evaluation["property_status"][property_name] = "running"
                evaluation["updated_at"] = now_iso()
                experiment["workflow"]["evaluate"] = "in_progress"
                experiment["workflow"]["compare"] = "not_started"
                save_experiment(experiment)
                generation_queue.put(job)
                self.send_json(job, HTTPStatus.ACCEPTED)
                return
            if len(parts) == 4 and parts[:2] == ["api", "experiments"] and parts[3] == "complete":
                experiment = read_experiment(parts[2])
                complete_experiment(experiment)
                self.send_json(safe_experiment(experiment))
                return
            self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except FileNotFoundError:
            self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            traceback.print_exc()
            self.send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_PUT(self) -> None:
        parts = self.route_parts()
        try:
            payload = self.read_json()
            if len(parts) == 4 and parts[:2] == ["api", "experiments"] and parts[3] == "setup":
                experiment = read_experiment(parts[2])
                updated_setup = validate_setup(payload.get("setup") or {})
                changed = updated_setup["fingerprint"] != experiment["setup"]["fingerprint"]
                if changed and experiment.get("baseline", {}).get("status") == "completed" and not payload.get("invalidate"):
                    self.send_json({"error": "Setup changes require regenerating all responses.", "requires_invalidation": True}, HTTPStatus.CONFLICT)
                    return
                experiment["setup"] = updated_setup
                experiment["name"] = updated_setup["name"]
                experiment["current_stage"] = "configure"
                experiment["status"] = "draft"
                if changed:
                    experiment["baseline"] = {"status": "not_started", "responses": []}
                    experiment["runs"] = []
                    for evaluation in experiment.get("evaluations", []):
                        evaluation["status"] = "stale"
                    experiment.pop("active_evaluation_id", None)
                    experiment["workflow"].update({"generate": "not_started", "evaluate": "not_started", "compare": "not_started"})
                save_experiment(experiment)
                self.send_json(safe_experiment(experiment))
                return
            if len(parts) == 4 and parts[:2] == ["api", "experiments"] and parts[3] == "active-configuration":
                experiment = read_experiment(parts[2])
                activate_configuration(experiment, str(payload.get("configuration_id", "")))
                self.send_json(safe_experiment(experiment))
                return
            if len(parts) == 5 and parts[:2] == ["api", "experiments"] and parts[3] == "configurations":
                experiment = read_experiment(parts[2])
                if has_live_job(experiment):
                    raise ValueError("Wait for the active job before editing a watermark configuration.")
                configuration = next((item for item in experiment["configurations"] if item["id"] == parts[4]), None)
                if configuration is None:
                    raise FileNotFoundError(parts[4])
                if any(run["configuration_id"] == configuration["id"] for run in experiment.get("runs", [])):
                    raise ValueError("Generated configurations are immutable; create a new configuration instead.")
                requested_algorithm = normalize_algorithm(payload.get("algorithm", configuration.get("algorithm")))
                current_algorithm = normalize_algorithm(configuration.get("algorithm"))
                if requested_algorithm != current_algorithm:
                    raise ValueError("A saved configuration cannot change watermarking schemes.")
                _, parameters = validate_configuration(current_algorithm, payload.get("parameters") or {})
                configuration["algorithm"] = current_algorithm
                configuration["parameters"] = parameters
                configuration["fingerprint"] = fingerprint({"algorithm": current_algorithm, "parameters": parameters})
                experiment["active_configuration_id"] = configuration["id"]
                experiment["current_stage"] = "generate"
                save_experiment(experiment)
                self.send_json(safe_experiment(experiment))
                return
            self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except FileNotFoundError:
            self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            traceback.print_exc()
            self.send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_DELETE(self) -> None:
        parts = self.route_parts()
        try:
            if len(parts) != 3 or parts[:2] != ["api", "experiments"]:
                self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            self.send_json(delete_experiment(parts[2]))
        except RuntimeError as exc:
            if str(exc) == "experiment_busy":
                self.send_json({"error": "Wait for the active job before deleting this experiment.", "code": "experiment_busy"}, HTTPStatus.CONFLICT)
                return
            raise
        except ValueError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            traceback.print_exc()
            self.send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


if __name__ == "__main__":
    print(f"WISE is running at http://{HOST}:{PORT}")
    print(f"Model: {MODEL_ID} (loads on first generation)")
    ThreadingHTTPServer((HOST, PORT), WISEHandler).serve_forever()

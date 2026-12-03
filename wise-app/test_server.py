import unittest
import json
import tempfile
import uuid
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

import server


class PersistenceTests(unittest.TestCase):
    def test_atomic_write_retries_transient_windows_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "experiment.json"
            target.write_text('{"version": 1}', encoding="utf-8")
            actual_replace = server.os.replace
            attempts = []

            def intermittently_locked(source, destination):
                attempts.append(1)
                if len(attempts) < 3:
                    raise PermissionError("OneDrive briefly locked the destination")
                actual_replace(source, destination)

            with patch.object(server.os, "replace", side_effect=intermittently_locked), patch.object(server.time, "sleep"):
                server.write_json_atomically(target, {"version": 2})
            self.assertEqual(len(attempts), 3)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"version": 2})
            self.assertEqual(list(Path(temporary).glob("*.pending")), [])

    def test_failed_atomic_write_preserves_previous_json_and_recovery_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "experiment.json"
            target.write_text('{"version": 1}', encoding="utf-8")
            with patch.object(server.os, "replace", side_effect=PermissionError("locked")), patch.object(server.time, "sleep"):
                with self.assertRaises(PermissionError):
                    server.write_json_atomically(target, {"version": 2})
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"version": 1})
            pending = list(Path(temporary).glob("*.pending"))
            self.assertEqual(len(pending), 1)
            self.assertEqual(json.loads(pending[0].read_text(encoding="utf-8")), {"version": 2})


class ValidationTests(unittest.TestCase):
    def test_setup_materializes_a_fixed_prompt_snapshot(self):
        setup = server.validate_setup(
            {
                "name": "KGW study",
                "task": "open_ended_continuation",
                "prompt_source": "wise_starter",
                "prompt_count": 3,
                "generation": {
                    "max_new_tokens": 48,
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "seed": 42,
                },
            }
        )
        self.assertEqual(len(setup["prompts"]), 3)
        self.assertEqual(setup["prompts"][0]["id"], "prompt-1")
        self.assertEqual(setup["generation"]["top_k"], 50)
        self.assertEqual(len(setup["fingerprint"]), 64)

    def test_kgw_rejects_off_step_gamma(self):
        with self.assertRaisesRegex(ValueError, "Gamma"):
            server.validate_kgw(
                {"gamma": 0.33, "delta": 2.0, "z_threshold": 4.0, "hash_key": 15485863}
            )

    def test_kgw_accepts_published_demo_ranges(self):
        config = server.validate_kgw(
            {"gamma": 0.25, "delta": 2.0, "z_threshold": 4.0, "hash_key": 15485863}
        )
        self.assertEqual(config["compatibility_profile"], "markllm-kgw-left-time-h1-v1")

    def test_setup_accepts_any_integer_token_budget_in_range(self):
        setup = server.validate_setup(
            {
                "name": "100 token study",
                "task": "open_ended_continuation",
                "prompt_source": "wise_starter",
                "prompt_count": 1,
                "generation": {
                    "max_new_tokens": 100,
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "seed": 42,
                },
            }
        )
        self.assertEqual(setup["generation"]["max_new_tokens"], 100)
        self.assertEqual(setup["generation_profile"], server.GENERATION_PROFILE)

    def test_custom_setup_preserves_499_prompts(self):
        prompts = [f"Prompt {index}" for index in range(499)]
        setup = server.validate_setup(
            {
                "name": "Large prompt study",
                "task": "open_ended_continuation",
                "prompt_source": "custom",
                "prompt_count": 499,
                "custom_prompts": prompts,
                "generation": {"max_new_tokens": 10, "temperature": 0.8, "top_p": 0.95, "seed": 42},
            }
        )
        self.assertEqual(len(setup["prompts"]), 499)

    def test_custom_setup_rejects_more_than_499_prompts(self):
        with self.assertRaisesRegex(ValueError, "at most 499"):
            server.validate_setup(
                {
                    "name": "Too many prompts",
                    "task": "open_ended_continuation",
                    "prompt_source": "custom",
                    "prompt_count": 500,
                    "custom_prompts": [f"Prompt {index}" for index in range(500)],
                    "generation": {"max_new_tokens": 10, "temperature": 0.8, "top_p": 0.95, "seed": 42},
                }
            )

    def test_setup_rejects_fractional_integer_fields(self):
        with self.assertRaisesRegex(ValueError, "whole number"):
            server.validate_setup(
                {
                    "name": "Fractional prompt count",
                    "task": "open_ended_continuation",
                    "prompt_source": "wise_starter",
                    "prompt_count": 3.5,
                    "generation": {"max_new_tokens": 10, "temperature": 0.8, "top_p": 0.95, "seed": 42},
                }
            )

    def test_c4_source_supports_499_with_provenance(self):
        with patch.object(server, "load_c4_prompts", return_value=[f"C4 passage {index}" for index in range(499)]):
            setup = server.validate_setup(
                {
                    "name": "C4 study",
                    "task": "open_ended_continuation",
                    "prompt_source": "c4_realnewslike",
                    "prompt_count": 499,
                    "generation": {"max_new_tokens": 10, "temperature": 0.8, "top_p": 0.95, "seed": 42},
                }
            )
        self.assertEqual(len(setup["prompts"]), 499)
        self.assertEqual(setup["prompt_source_metadata"]["dataset"], "allenai/c4")

    def test_configuration_dispatches_synthid(self):
        algorithm, parameters = server.validate_configuration("SynthID-Text", {})
        self.assertEqual(algorithm, "SYNTHID_TEXT")
        self.assertEqual(parameters["ngram_len"], 5)
        self.assertEqual(len(parameters["keys"]), 30)

    def test_configuration_rejects_unknown_scheme(self):
        with self.assertRaisesRegex(ValueError, "supported watermarking scheme"):
            server.validate_configuration("unknown", {})


class KGWProcessorTests(unittest.TestCase):
    def test_processor_is_deterministic_and_only_biases_green_tokens(self):
        config = server.validate_kgw(
            {"gamma": 0.25, "delta": 2.0, "z_threshold": 4.0, "hash_key": 15485863}
        )
        first = server.build_kgw_processor(100, config)
        second = server.build_kgw_processor(100, config)
        context = torch.tensor([[7, 19]], dtype=torch.long)
        green_first = first.greenlist(context[0])
        green_second = second.greenlist(context[0])
        self.assertEqual(len(green_first), 25)
        self.assertTrue(torch.equal(green_first, green_second))

        scores = torch.zeros((1, 100))
        changed = first(context, scores.clone())[0]
        self.assertEqual(int((changed == 2.0).sum()), 25)
        self.assertEqual(int((changed == 0.0).sum()), 75)

    def test_zero_delta_leaves_logits_unchanged(self):
        config = server.validate_kgw(
            {"gamma": 0.25, "delta": 0.0, "z_threshold": 4.0, "hash_key": 15485863}
        )
        processor = server.build_kgw_processor(50, config)
        context = torch.tensor([[2]], dtype=torch.long)
        scores = torch.randn((1, 50))
        self.assertTrue(torch.equal(processor(context, scores.clone()), scores))

    def test_detector_uses_the_same_partition_profile(self):
        from watermark_schemes.kgw import detect

        config = server.validate_kgw(
            {"gamma": 0.25, "delta": 2.0, "z_threshold": 4.0, "hash_key": 15485863}
        )
        result = detect([7], [19, 23, 41], 100, config)
        self.assertEqual(result["profile"], "markllm-kgw-left-time-h1-v1")
        self.assertEqual(result["token_count"], 3)


class ExperimentLifecycleTests(unittest.TestCase):
    def make_experiment(self, experiment_id: str) -> dict:
        setup_fingerprint = "setup-current"
        configuration_fingerprint = "configuration-current"
        configuration_id = str(uuid.uuid4())
        return {
            "id": experiment_id,
            "name": "Lifecycle study",
            "status": "ready",
            "created_at": server.now_iso(),
            "updated_at": server.now_iso(),
            "current_stage": "evaluate",
            "setup": {"fingerprint": setup_fingerprint},
            "configurations": [
                {"id": configuration_id, "fingerprint": configuration_fingerprint}
            ],
            "active_configuration_id": configuration_id,
            "baseline": {
                "id": "baseline-current",
                "status": "completed",
                "setup_fingerprint": setup_fingerprint,
            },
            "runs": [
                {
                    "id": "run-current",
                    "configuration_id": configuration_id,
                    "status": "completed",
                    "setup_fingerprint": setup_fingerprint,
                    "configuration_fingerprint": configuration_fingerprint,
                }
            ],
            "evaluations": [],
            "workflow": {
                "setup": "complete",
                "configure": "complete",
                "generate": "complete",
                "evaluate": "not_started",
                "compare": "not_started",
            },
        }

    def test_finish_succeeds_when_evaluation_is_skipped(self):
        with tempfile.TemporaryDirectory() as temporary:
            experiment_id = str(uuid.uuid4())
            experiment = self.make_experiment(experiment_id)
            with patch.object(server, "DATA_DIR", Path(temporary)):
                completed = server.complete_experiment(experiment)
                saved = json.loads((Path(temporary) / f"{experiment_id}.json").read_text(encoding="utf-8"))
        self.assertEqual(completed["status"], "complete")
        self.assertEqual(saved["workflow"]["evaluate"], "skipped")

    def test_show_results_persists_compare_completion(self):
        experiment = self.make_experiment(str(uuid.uuid4()))
        with tempfile.TemporaryDirectory() as temporary, patch.object(server, "DATA_DIR", Path(temporary)), patch.object(server, "build_comparison", return_value={"schemes": []}):
            result = server.show_comparison(experiment, ["first", "second"])
            saved = json.loads((Path(temporary) / f"{experiment['id']}.json").read_text(encoding="utf-8"))
        self.assertEqual(result["workflow"]["compare"], "complete")
        self.assertEqual(saved["workflow"]["compare"], "complete")
        self.assertEqual(saved["current_stage"], "compare")

    def test_failed_comparison_does_not_mark_complete(self):
        experiment = self.make_experiment(str(uuid.uuid4()))
        with patch.object(server, "build_comparison", side_effect=ValueError("Select two schemes")), patch.object(server, "save_experiment") as save:
            with self.assertRaises(ValueError):
                server.show_comparison(experiment, [])
        self.assertEqual(experiment["workflow"]["compare"], "not_started")
        save.assert_not_called()

    def test_compare_completion_survives_switching_and_finishing(self):
        experiment = self.make_experiment(str(uuid.uuid4()))
        experiment["workflow"]["compare"] = "complete"
        with tempfile.TemporaryDirectory() as temporary, patch.object(server, "DATA_DIR", Path(temporary)):
            server.activate_configuration(experiment, experiment["active_configuration_id"])
            self.assertEqual(experiment["workflow"]["compare"], "complete")
            server.complete_experiment(experiment)
            self.assertEqual(experiment["workflow"]["compare"], "complete")

    def test_save_preserves_progress_when_active_scheme_has_no_responses(self):
        with tempfile.TemporaryDirectory() as temporary:
            experiment = self.make_experiment(str(uuid.uuid4()))
            original_baseline = deepcopy(experiment["baseline"])
            original_runs = deepcopy(experiment["runs"])
            added = {"id": str(uuid.uuid4()), "fingerprint": "second-scheme"}
            experiment["configurations"].append(added)
            experiment["active_configuration_id"] = added["id"]
            with patch.object(server, "DATA_DIR", Path(temporary)):
                saved = server.complete_experiment(experiment)
            self.assertEqual(saved["status"], "complete")
            self.assertEqual(saved["active_configuration_id"], added["id"])
            self.assertEqual(saved["baseline"], original_baseline)
            self.assertEqual(saved["runs"], original_runs)
            self.assertEqual(saved["workflow"]["generate"], "partial")
            self.assertIn("saved_at", saved)

    def test_save_does_not_require_generation_or_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            experiment = self.make_experiment(str(uuid.uuid4()))
            experiment["baseline"] = {"status": "not_started", "responses": []}
            experiment["runs"] = []
            with patch.object(server, "DATA_DIR", Path(temporary)):
                saved = server.complete_experiment(experiment)
            self.assertEqual(saved["status"], "complete")
            self.assertEqual(saved["workflow"]["generate"], "not_started")
            self.assertEqual(saved["workflow"]["evaluate"], "skipped")
            self.assertNotIn("completed_at", saved)

    def test_save_rejects_an_in_progress_run(self):
        experiment = self.make_experiment(str(uuid.uuid4()))
        with patch.object(server, "has_live_job", return_value=True):
            with self.assertRaisesRegex(ValueError, "still in progress"):
                server.complete_experiment(experiment)

    def test_finish_records_partial_evaluation_without_blocking_save(self):
        with tempfile.TemporaryDirectory() as temporary:
            experiment_id = str(uuid.uuid4())
            experiment = self.make_experiment(experiment_id)
            configuration = experiment["configurations"][0]
            experiment["evaluations"] = [
                {
                    "id": str(uuid.uuid4()),
                    "status": "partial",
                    "configuration_id": configuration["id"],
                    "configuration_fingerprint": configuration["fingerprint"],
                    "setup_fingerprint": experiment["setup"]["fingerprint"],
                    "baseline_run_id": experiment["baseline"]["id"],
                    "watermarked_run_id": experiment["runs"][0]["id"],
                    "property_status": {
                        "completeness": "completed",
                        "soundness": "not_started",
                        "quality": "not_started",
                        "robustness": "not_started",
                    },
                    "results": {"detection": {}},
                }
            ]
            with patch.object(server, "DATA_DIR", Path(temporary)):
                completed = server.complete_experiment(experiment)
        self.assertEqual(completed["status"], "complete")
        self.assertEqual(completed["workflow"]["evaluate"], "partial")

    def test_switching_scheme_restores_its_progress_and_keeps_shared_baseline(self):
        with tempfile.TemporaryDirectory() as temporary:
            experiment_id = str(uuid.uuid4())
            experiment = self.make_experiment(experiment_id)
            first = experiment["configurations"][0]
            first["algorithm"] = "KGW"
            first_run = experiment["runs"][0]
            first_run["id"] = str(uuid.uuid4())
            second = {
                "id": str(uuid.uuid4()),
                "algorithm": "SYNTHID_TEXT",
                "fingerprint": "synthid-current",
            }
            experiment["configurations"].append(second)
            baseline_snapshot = deepcopy(experiment["baseline"])
            with patch.object(server, "DATA_DIR", Path(temporary)):
                server.activate_configuration(experiment, second["id"])
                self.assertEqual(experiment["workflow"]["generate"], "not_started")
                self.assertEqual(experiment["current_stage"], "generate")
                self.assertEqual(experiment["baseline"], baseline_snapshot)

                second_run_id = str(uuid.uuid4())
                experiment["runs"].append({
                    "id": second_run_id,
                    "configuration_id": second["id"],
                    "status": "completed",
                    "setup_fingerprint": experiment["setup"]["fingerprint"],
                    "configuration_fingerprint": second["fingerprint"],
                })
                experiment["evaluations"].append({
                    "id": str(uuid.uuid4()),
                    "status": "partial",
                    "configuration_id": second["id"],
                    "configuration_fingerprint": second["fingerprint"],
                    "setup_fingerprint": experiment["setup"]["fingerprint"],
                    "watermarked_run_id": second_run_id,
                    "baseline_run_id": experiment["baseline"]["id"],
                    "property_status": {
                        "completeness": "completed",
                        "soundness": "not_started",
                        "quality": "not_started",
                        "robustness": "not_started",
                    },
                    "results": {"detection": {}},
                })
                server.activate_configuration(experiment, second["id"])
                self.assertEqual(experiment["workflow"]["generate"], "complete")
                self.assertEqual(experiment["workflow"]["evaluate"], "partial")
                self.assertEqual(experiment["current_stage"], "evaluate")

                server.activate_configuration(experiment, first["id"])
                self.assertEqual(experiment["workflow"]["generate"], "complete")
                self.assertEqual(experiment["workflow"]["evaluate"], "not_started")
                self.assertEqual(experiment["baseline"], baseline_snapshot)

    def test_switching_rejects_unknown_configuration(self):
        with tempfile.TemporaryDirectory() as temporary:
            experiment = self.make_experiment(str(uuid.uuid4()))
            with (
                patch.object(server, "DATA_DIR", Path(temporary)),
                self.assertRaisesRegex(ValueError, "saved watermark configuration"),
            ):
                server.activate_configuration(experiment, str(uuid.uuid4()))

    def test_delete_is_idempotent_and_artifact_cleanup_cannot_block_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary) / "experiments"
            artifact_dir = Path(temporary) / "artifacts"
            data_dir.mkdir()
            artifact_dir.mkdir()
            experiment_id = str(uuid.uuid4())
            evaluation_id = str(uuid.uuid4())
            experiment = self.make_experiment(experiment_id)
            experiment["evaluations"] = [{"id": evaluation_id, "results": {}}]
            (data_dir / f"{experiment_id}.json").write_text(json.dumps(experiment), encoding="utf-8")
            (artifact_dir / evaluation_id).mkdir()
            with (
                patch.object(server, "DATA_DIR", data_dir),
                patch.object(server, "EVALUATION_ARTIFACT_DIR", artifact_dir),
                patch.object(server.shutil, "rmtree", side_effect=PermissionError("locked")),
            ):
                result = server.delete_experiment(experiment_id)
                record_removed = not (data_dir / f"{experiment_id}.json").exists()
                repeated = server.delete_experiment(experiment_id)
        self.assertTrue(record_removed)
        self.assertTrue(result["artifacts_pending"])
        self.assertTrue(repeated["already_deleted"])


class TestBenchTests(unittest.TestCase):
    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 99

        def __len__(self):
            return 100

        def __call__(self, value, return_tensors=None, add_special_tokens=True):
            token_ids = [max(1, len(word) % 20) for word in str(value).split()]
            if return_tensors == "pt":
                return {"input_ids": torch.tensor([token_ids], dtype=torch.long)}
            return {"input_ids": token_ids}

        def decode(self, token_ids, skip_special_tokens=True):
            return " ".join(f"token-{token}" for token in token_ids)

    class FakeModel:
        def __init__(self):
            self.calls = []

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            input_ids = kwargs["input_ids"]
            requested = kwargs["max_new_tokens"]
            continuation = torch.arange(1, requested + 1, dtype=torch.long).unsqueeze(0)
            return torch.cat([input_ids, continuation], dim=1)

    def test_synthid_generation_uses_fresh_official_config_and_top_k(self):
        tokenizer = self.FakeTokenizer()
        model = self.FakeModel()
        configuration = {
            "id": str(uuid.uuid4()),
            "algorithm": "SYNTHID_TEXT",
            "parameters": server.validate_synthid_parameters({}),
        }
        with patch.object(server, "build_synthid_watermarking_config", side_effect=[object(), object()]) as builder:
            for prompt_id in ("one", "two"):
                server.generate_one_response(
                    current_tokenizer=tokenizer,
                    current_model=model,
                    visible_text_processor=object(),
                    prompt_id=prompt_id,
                    prompt_text="A test prompt",
                    generation={"max_new_tokens": 2, "temperature": 0.8, "top_p": 0.95, "top_k": 50},
                    sampling_seed=42,
                    configuration=configuration,
                )
        self.assertEqual(builder.call_count, 2)
        self.assertEqual(model.calls[0]["top_k"], 50)
        self.assertIsNot(model.calls[0]["watermarking_config"], model.calls[1]["watermarking_config"])
        self.assertEqual(len(model.calls[0]["logits_processor"]), 1)

    def test_arbitrary_text_detector_dispatches_and_enforces_limits(self):
        tokenizer = self.FakeTokenizer()
        configuration = {
            "id": "synth-config",
            "algorithm": "SYNTHID_TEXT",
            "parameters": server.validate_synthid_parameters({}),
        }
        experiment = {"configurations": [configuration]}
        with (
            patch.object(server, "load_model", return_value=(tokenizer, object())),
            patch.object(server, "detect_synthid", return_value={"is_watermarked": True, "z_score": 7.0}) as detector,
        ):
            result = server.detect_test_bench_text(experiment, "synth-config", "generated sample")
        self.assertEqual(result["algorithm"], "SYNTHID_TEXT")
        self.assertTrue(result["detection"]["is_watermarked"])
        detector.assert_called_once()
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            server.detect_test_bench_text(experiment, "synth-config", "")

    def test_test_bench_generation_does_not_save_experiment_data(self):
        tokenizer = self.FakeTokenizer()
        configuration = {
            "id": "kgw-config",
            "algorithm": "KGW",
            "parameters": server.validate_kgw(
                {"gamma": 0.25, "delta": 2.0, "z_threshold": 4.0, "hash_key": 15485863}
            ),
            "fingerprint": "config-fingerprint",
        }
        experiment = {
            "id": "experiment-id",
            "setup": {
                "fingerprint": "setup-fingerprint",
                "generation": {"max_new_tokens": 2, "temperature": 0.8, "top_p": 0.95, "top_k": 50, "seed": 42},
            },
            "configurations": [configuration],
            "baseline": {"status": "completed", "responses": [{"kept": True}]},
            "runs": [{"kept": True}],
        }
        snapshot = deepcopy(experiment)
        job = {
            "id": "job-id",
            "kind": "test_bench_generation",
            "experiment_id": "experiment-id",
            "configuration_id": "kgw-config",
            "configuration_fingerprint": "config-fingerprint",
            "setup_fingerprint": "setup-fingerprint",
            "prompt": "A test prompt",
            "status": "queued",
        }
        response = {
            "prompt_id": "test-bench-prompt",
            "prompt": "A test prompt",
            "continuation": "sample",
            "prompt_token_ids": [1],
            "continuation_token_ids": [2, 3],
            "sampling_seed": 42,
            "requested_token_count": 2,
            "token_count": 2,
            "latency_seconds": 0.1,
        }
        with (
            patch.object(server, "jobs", {"job-id": job}),
            patch.object(server, "read_experiment", return_value=experiment),
            patch.object(server, "load_model", return_value=(tokenizer, object())),
            patch.object(server, "build_visible_text_processor", return_value=object()),
            patch.object(server, "generate_one_response", return_value=response),
            patch.object(server, "detect_token_ids", return_value={"is_watermarked": False}),
            patch.object(server, "save_experiment") as save,
        ):
            server.run_test_bench_generation(job)
            result = server.jobs["job-id"]["result"]
        self.assertEqual(experiment, snapshot)
        save.assert_not_called()
        self.assertFalse(result["saved_to_experiment"])


if __name__ == "__main__":
    unittest.main()

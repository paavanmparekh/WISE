import copy
import json
import unittest

from evaluation.comparison import build_comparison


def experiment_fixture():
    responses = [{"prompt_id": "p1"}, {"prompt_id": "p2"}]
    experiment = {
        "id": "experiment", "setup": {"fingerprint": "setup", "model_id": "test-model", "prompts": [{"id": "p1"}, {"id": "p2"}]},
        "baseline": {"id": "baseline", "status": "completed", "setup_fingerprint": "setup", "responses": copy.deepcopy(responses)},
        "configurations": [], "runs": [], "evaluations": [],
    }
    for index, algorithm in enumerate(("KGW", "SYNTHID_TEXT")):
        config_id = f"config-{index}"
        fingerprint = f"fingerprint-{index}"
        run_id = f"run-{index}"
        experiment["configurations"].append({"id": config_id, "algorithm": algorithm, "fingerprint": fingerprint, "parameters": {"z_threshold": 4, "hash_key": 12345}})
        experiment["runs"].append({"id": run_id, "configuration_id": config_id, "status": "completed", "setup_fingerprint": "setup", "configuration_fingerprint": fingerprint, "responses": copy.deepcopy(responses)})
        experiment["evaluations"].append({
            "id": f"eval-{index}", "configuration_id": config_id, "status": "completed", "setup_fingerprint": "setup", "configuration_fingerprint": fingerprint,
            "baseline_run_id": "baseline", "watermarked_run_id": run_id, "profile": "eval-v1",
            "property_status": {name: "completed" for name in ("completeness", "soundness", "quality", "robustness")},
            "property_options": {"robustness": {"attack_seed": 42}},
            "results": {
                "detection": {"summary": {"sample_count": 2, "detected_count": 2, "detection_rate": 1.0, "wilson_95": [0.34, 1.0], "z_histogram": {"counts": [2]}}},
                "soundness": {"summary": {"sample_count": 2, "false_positive_count": 0, "false_positive_rate": 0.0, "wilson_95": [0, 0.66]}},
                "quality": {"summary": {"sample_count": 2, "evaluator_model": "test-model", "baseline_perplexity": 10, "watermarked_perplexity": 12, "perplexity_change_percent": 20}},
                "robustness": {"conditions": [{"attack": "random_token_deletion", "rate": 0.1, "summary": {"sample_count": 2, "detection_rate": 0.5, "detected_count": 1, "wilson_95": [0.1, 0.9]}}]},
            },
        })
    return experiment


class ComparisonTests(unittest.TestCase):
    def test_attack_profile_mismatch_or_zero_edits_is_not_comparable(self):
        experiment = experiment_fixture()
        summaries = [item['results']['robustness']['conditions'][0]['summary'] for item in experiment['evaluations']]
        summaries[0]['attack_profile'] = 'synonym-a'
        summaries[1]['attack_profile'] = 'synonym-b'
        result = build_comparison(experiment, ['config-0', 'config-1'])
        self.assertFalse(result['robustness_conditions'][0]['comparable'])
        summaries[1]['attack_profile'] = 'synonym-a'
        summaries[1]['unchanged_response_count'] = 1
        self.assertFalse(build_comparison(experiment, ['config-0', 'config-1'])['robustness_conditions'][0]['comparable'])

    def test_current_cross_scheme_comparison_is_read_only_and_keeps_uncertainty(self):
        experiment = experiment_fixture()
        snapshot = copy.deepcopy(experiment)
        result = build_comparison(experiment, ["config-1", "config-0"])
        self.assertEqual(experiment, snapshot)
        self.assertEqual([item["algorithm"] for item in result["schemes"]], ["SYNTHID_TEXT", "KGW"])
        self.assertTrue(result["quality_comparable"])
        self.assertTrue(result["robustness_conditions"][0]["comparable"])
        self.assertEqual(result["schemes"][0]["properties"]["soundness"]["summary"]["false_positive_rate"], 0)
        self.assertEqual(result["schemes"][0]["properties"]["completeness"]["summary"]["wilson_95"], [0.34, 1.0])
        self.assertNotIn("hash_key", json.dumps(result))
        self.assertNotIn("z_histogram", json.dumps(result))

    def test_quality_length_difference_is_visible_as_caution(self):
        experiment = experiment_fixture()
        experiment["evaluations"][0]["results"]["quality"]["summary"].update(
            baseline_mean_tokens=100, watermarked_mean_tokens=72,
        )
        result = build_comparison(experiment, ["config-0", "config-1"])
        self.assertTrue(result["quality_comparable"])
        self.assertEqual(result["schemes"][0]["properties"]["quality"]["summary"]["watermarked_mean_tokens"], 72)
        self.assertTrue(any("different realized length" in warning for warning in result["cautions"]))

    def test_rejects_single_duplicate_foreign_or_same_algorithm_selection(self):
        for selection in (["config-0"], ["config-0", "config-0"], ["config-0", "foreign"]):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                build_comparison(experiment_fixture(), selection)
        experiment = experiment_fixture()
        experiment["configurations"][1]["algorithm"] = "KGW"
        with self.assertRaisesRegex(ValueError, "different watermark schemes"):
            build_comparison(experiment, ["config-0", "config-1"])

    def test_regenerated_baseline_never_reuses_old_scores(self):
        experiment = experiment_fixture()
        experiment["baseline"]["id"] = "baseline-new"
        result = build_comparison(experiment, ["config-0", "config-1"])
        self.assertEqual(result["schemes"][0]["completed_tests"], 0)
        self.assertIsNone(result["schemes"][0]["properties"]["completeness"]["summary"])

    def test_replaced_run_and_changed_configuration_never_reuse_old_scores(self):
        for mutate in (
            lambda experiment: experiment["runs"][0].update(id="new-run"),
            lambda experiment: experiment["configurations"][0].update(fingerprint="new-config"),
        ):
            experiment = experiment_fixture()
            mutate(experiment)
            result = build_comparison(experiment, ["config-0", "config-1"])
            self.assertEqual(result["schemes"][0]["completed_tests"], 0)
            self.assertEqual(result["schemes"][1]["completed_tests"], 4)

    def test_misaligned_baseline_is_rejected_and_misaligned_watermark_is_missing(self):
        experiment = experiment_fixture()
        experiment["baseline"]["responses"].reverse()
        with self.assertRaisesRegex(ValueError, "current shared baseline"):
            build_comparison(experiment, ["config-0", "config-1"])
        experiment = experiment_fixture()
        experiment["runs"][0]["responses"].reverse()
        result = build_comparison(experiment, ["config-0", "config-1"])
        self.assertEqual(result["schemes"][0]["status"], "needs_generation")

    def test_failed_rerun_hides_preexisting_property_result(self):
        experiment = experiment_fixture()
        experiment["evaluations"][0]["property_status"]["quality"] = "failed"
        result = build_comparison(experiment, ["config-0", "config-1"])
        self.assertEqual(result["schemes"][0]["properties"]["quality"], {"status": "failed", "summary": None})
        self.assertFalse(result["quality_comparable"])

    def test_different_attack_seeds_or_profiles_mark_conditions_unmatched(self):
        experiment = experiment_fixture()
        experiment["evaluations"][0]["property_options"]["robustness"]["attack_seed"] = 99
        result = build_comparison(experiment, ["config-0", "config-1"])
        self.assertFalse(result["robustness_conditions"][0]["comparable"])
        self.assertTrue(result["robustness_conditions"][0]["results"][0]["summary"])
        experiment = experiment_fixture()
        experiment["evaluations"][0]["profile"] = "eval-v2"
        self.assertFalse(build_comparison(experiment, ["config-0", "config-1"])["robustness_conditions"][0]["comparable"])

    def test_missing_attack_is_a_gap_not_zero_and_different_evaluators_are_flagged(self):
        experiment = experiment_fixture()
        experiment["evaluations"][0]["results"]["robustness"]["conditions"] = []
        experiment["evaluations"][0]["results"]["quality"]["summary"]["evaluator_model"] = "another-model"
        result = build_comparison(experiment, ["config-0", "config-1"])
        self.assertIsNone(result["robustness_conditions"][0]["results"][0]["summary"])
        self.assertFalse(result["quality_comparable"])

    def test_nonfinite_metric_becomes_missing_json_value(self):
        experiment = experiment_fixture()
        experiment["evaluations"][0]["results"]["quality"]["summary"]["watermarked_perplexity"] = float("inf")
        result = build_comparison(experiment, ["config-0", "config-1"])
        self.assertIsNone(result["schemes"][0]["properties"]["quality"]["summary"]["watermarked_perplexity"])
        self.assertFalse(result["quality_comparable"])
        json.dumps(result, allow_nan=False)

    def test_partial_quality_coverage_is_not_comparable(self):
        experiment = experiment_fixture()
        experiment["evaluations"][0]["results"]["quality"]["summary"]["sample_count"] = 1
        result = build_comparison(experiment, ["config-0", "config-1"])
        self.assertFalse(result["quality_comparable"])
        self.assertEqual(result["schemes"][0]["properties"]["quality"]["summary"]["sample_count"], 1)

    def test_insufficient_detection_evidence_is_not_misrepresented_as_full_coverage(self):
        experiment = experiment_fixture()
        detection = experiment["evaluations"][1]["results"]["detection"]["summary"]
        detection.update(scorable_count=1, insufficient_evidence_count=1, rate_denominator="scorable responses")
        attack = experiment["evaluations"][1]["results"]["robustness"]["conditions"][0]["summary"]
        attack.update(scorable_count=1, insufficient_evidence_count=1)
        result = build_comparison(experiment, ["config-0", "config-1"])
        self.assertEqual(result["schemes"][1]["properties"]["completeness"]["summary"]["scorable_count"], 1)
        self.assertFalse(result["robustness_conditions"][0]["comparable"])
        self.assertTrue(any("lacked enough evidence" in caution for caution in result["cautions"]))


if __name__ == "__main__":
    unittest.main()

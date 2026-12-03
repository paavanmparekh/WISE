import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evaluation.engine import (
    _build_detector,
    evaluate_completeness,
    evaluate_quality,
    evaluate_robustness,
)


class TinyTokenizer:
    all_special_ids = []
    eos_token_id = 0

    def __len__(self):
        return 32

    def decode(self, token_ids, skip_special_tokens=False):
        del skip_special_tokens
        return "".join(f" t{token_id}" for token_id in token_ids)


class ConstantDetector:
    def score(self, prompt_token_ids, continuation_token_ids):
        del prompt_token_ids
        return {
            "z_score": 4.5,
            "z_threshold": 4.0,
            "is_watermarked": True,
            "scored_token_count": len(continuation_token_ids),
        }


def response(index, continuation=None):
    return {
        "prompt_id": f"prompt-{index}",
        "prompt_token_ids": [9],
        "continuation_token_ids": list(continuation or [1, 2, 3, 4]),
    }


class SchemeDispatchTests(unittest.TestCase):
    def test_detector_factory_dispatches_and_normalizes_scheme_names(self):
        tokenizer = TinyTokenizer()
        with (
            patch("evaluation.engine.KGWDetector") as kgw,
            patch("evaluation.engine.SynthIDWeightedMeanDetector") as synthid,
        ):
            _build_detector("KGW", tokenizer, {"key": "value"})
            kgw.assert_called_once_with(32, {"key": "value"}, ignore_repeated_ngrams=True)

            _build_detector("SynthID Text", tokenizer, {"key": "value"})
            synthid.assert_called_once_with({"key": "value"}, eos_token_id=0)

    def test_unknown_scheme_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported watermarking algorithm"):
            _build_detector("not-a-scheme", TinyTokenizer(), {})

    def test_evaluation_defaults_to_kgw_for_existing_callers(self):
        tokenizer = TinyTokenizer()
        with patch("evaluation.engine._build_detector", return_value=ConstantDetector()) as factory:
            result = evaluate_completeness(
                watermarked_responses=[response(0)], parameters={}, tokenizer=tokenizer
            )
        factory.assert_called_once_with("KGW", tokenizer, {})
        self.assertEqual(result["summary"]["algorithm"], "KGW")


class QualitySummaryTests(unittest.TestCase):
    def test_paired_perplexity_outcomes_use_ten_percent_band(self):
        baseline = [response(index) for index in range(3)]
        watermarked = [response(index) for index in range(3)]
        perplexities = iter([10.0, 8.0, 10.0, 10.5, 10.0, 12.0])

        def fake_nll(model, prompt_ids, continuation_ids):
            del model, prompt_ids, continuation_ids
            perplexity = next(perplexities)
            return {"nll_sum": math.log(perplexity), "token_count": 1, "perplexity": perplexity}

        model = SimpleNamespace(config=SimpleNamespace(_name_or_path="quality-test"))
        with patch("evaluation.engine.continuation_nll", side_effect=fake_nll):
            result = evaluate_quality(
                baseline_responses=baseline,
                watermarked_responses=watermarked,
                model=model,
                algorithm="SYNTHID_TEXT",
            )

        self.assertEqual(result["summary"]["algorithm"], "SYNTHID_TEXT")
        self.assertEqual(
            result["summary"]["quality_outcome_counts"],
            {"improved": 1, "similar": 1, "degraded": 1},
        )
        self.assertEqual(
            [sample["quality_outcome"] for sample in result["samples"]],
            ["improved", "similar", "degraded"],
        )
        self.assertEqual(result["summary"]["similarity_band_percent"], 10.0)
        self.assertEqual(result["summary"]["baseline_mean_tokens"], 1)
        self.assertEqual(result["summary"]["watermarked_mean_tokens"], 1)


class RobustnessEvidenceTests(unittest.TestCase):
    def test_synonyms_are_retokenized_and_word_diffs_can_change_length(self):
        class WordTokenizer(TinyTokenizer):
            def decode(self, ids, **kwargs):
                return 'A car.'
            def encode(self, text, **kwargs):
                self.encoded_text = text
                return [8, 9, 10, 11, 12]
        tokenizer = WordTokenizer()
        edited = {'token_ids': [], 'changed_positions': [1], 'actual_rate': .5,
                  'attacked_text': 'A automobile.', 'word_count': 2, 'eligible_word_count': 1,
                  'requested_word_count': 1, 'changed_word_count': 1, 'edit_unit': 'words',
                  'attack_profile': 'test-profile', 'edits': [{'original': 'car', 'replacement': 'automobile'}],
                  'segments': [{'status': 'substituted', 'original_text': 'car', 'attacked_text': 'automobile'}]}
        with patch('evaluation.engine._build_detector', return_value=ConstantDetector()), patch('evaluation.engine.random_synonym_substitution', return_value=edited):
            result = evaluate_robustness(watermarked_responses=[response(0)], parameters={}, tokenizer=tokenizer,
                                        attacks=['random_synonym_substitution'], rates=[.5], attack_seed=42)
        sample = result['conditions'][0]['samples'][0]
        self.assertEqual(tokenizer.encoded_text, 'A automobile.')
        self.assertEqual(sample['scored_token_count'], 5)
        self.assertEqual(sample['attack_view']['edit_unit'], 'words')
        self.assertEqual(result['conditions'][0]['summary']['actual_edit_rate'], .5)

    def test_attack_view_contains_token_diff_detector_result_and_is_bounded(self):
        responses = [response(index) for index in range(26)]
        with patch("evaluation.engine._build_detector", return_value=ConstantDetector()) as factory:
            result = evaluate_robustness(
                watermarked_responses=responses,
                parameters={},
                tokenizer=TinyTokenizer(),
                attacks=["random_token_substitution", "random_token_deletion"],
                rates=[0.25],
                attack_seed=17,
                algorithm="synthid",
            )

        factory.assert_called_once()
        self.assertEqual(result["algorithm"], "SYNTHID_TEXT")
        for condition in result["conditions"]:
            samples = condition["samples"]
            self.assertIn("attack_view", samples[24])
            self.assertNotIn("attack_view", samples[25])
            view = samples[0]["attack_view"]
            self.assertEqual(view["detector_result"]["z_score"], 4.5)
            self.assertEqual(len(view["tokens"]), 4)
            changed = [token for token in view["tokens"] if token["status"] != "unchanged"]
            self.assertEqual(len(changed), 1)
            expected_status = "substituted" if condition["attack"].endswith("substitution") else "deleted"
            self.assertEqual(changed[0]["status"], expected_status)
            if expected_status == "deleted":
                self.assertIsNone(changed[0]["attacked_token_id"])
                self.assertIsNone(changed[0]["attacked_text"])
            else:
                self.assertNotEqual(changed[0]["original_token_id"], changed[0]["attacked_token_id"])


if __name__ == "__main__":
    unittest.main()

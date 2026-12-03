import math
import unittest

import torch

from watermark_schemes.synthid_text import (
    DEFAULT_KEYS,
    SynthIDWeightedMeanDetector,
    build_logits_processor,
    build_watermarking_config,
    default_parameters,
    validate_parameters,
)


class SynthIDTextTests(unittest.TestCase):
    def test_public_reference_defaults(self):
        parameters = validate_parameters(default_parameters())
        self.assertEqual(parameters["ngram_len"], 5)
        self.assertEqual(parameters["keys"], DEFAULT_KEYS)
        self.assertEqual(len(parameters["keys"]), 30)
        self.assertEqual(parameters["sampling_table_size"], 65_536)
        config = build_watermarking_config(parameters)
        self.assertEqual(config.ngram_len, 5)

    def test_keys_must_be_unique_whole_numbers(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_parameters({**default_parameters(), "keys": "1,2,2"})
        with self.assertRaisesRegex(ValueError, "whole number"):
            validate_parameters({**default_parameters(), "keys": "1,2.5,3"})

    def test_processor_features_are_deterministic(self):
        processor_a = build_logits_processor(default_parameters())
        processor_b = build_logits_processor(default_parameters())
        tokens = torch.tensor([[7, 11, 13, 17, 19, 23, 29, 31]], dtype=torch.long)
        self.assertTrue(torch.equal(processor_a.compute_g_values(tokens), processor_b.compute_g_values(tokens)))
        self.assertTrue(
            torch.equal(
                processor_a.compute_context_repetition_mask(tokens),
                processor_b.compute_context_repetition_mask(tokens),
            )
        )

    def test_detector_scores_continuation_only(self):
        detector = SynthIDWeightedMeanDetector(default_parameters(), eos_token_id=50_256)
        continuation = [7, 11, 13, 17, 19, 23, 29, 31, 37]
        first = detector.score([1, 2, 3], continuation)
        second = detector.score([99, 98, 97, 96], continuation)
        self.assertEqual(first["weighted_mean"], second["weighted_mean"])
        self.assertTrue(math.isfinite(first["z_score"]))
        self.assertEqual(first["scored_token_count"], len(continuation) - 4)

    def test_short_text_reports_insufficient_evidence(self):
        result = SynthIDWeightedMeanDetector(default_parameters()).score([], [1, 2, 3, 4])
        self.assertTrue(result["insufficient_evidence"])
        self.assertFalse(result["is_watermarked"])

    def test_repeated_contexts_are_masked(self):
        parameters = {**default_parameters(), "ngram_len": 3}
        detector = SynthIDWeightedMeanDetector(parameters)
        result = detector.score([], [5, 6, 7, 5, 6, 8, 5, 6, 9])
        self.assertLess(result["scored_token_count"], 7)


if __name__ == "__main__":
    unittest.main()

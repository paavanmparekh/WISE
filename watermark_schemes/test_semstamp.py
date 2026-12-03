import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from watermark_schemes.semstamp import (
    SemanticSpace, SemStampDetector, validate_parameters, rejection_sample,
    generate_continuation,
)


class FakeEncoder:
    def get_sentence_embedding_dimension(self):
        return 4

    def encode(self, texts, **kwargs):
        return np.asarray([[len(text), 2, 3, 4] for text in texts])


class SemStampProtocolTests(unittest.TestCase):
    def test_defaults_are_paper_lsh_profile_with_official_encoder(self):
        p = validate_parameters({})
        self.assertEqual((p["lsh_dim"], p["gamma"], p["margin"]), (3, .25, .02))
        self.assertEqual(p["encoder_id"], "AbeHou/SemStamp-c4-sbert")
        self.assertEqual(p["projection_seed"], 1234)
        self.assertEqual(p["max_trials"], 100)
        self.assertEqual(p["z_threshold"], 2.3)

    def test_nonintegral_region_count_and_nonfinite_values_rejected(self):
        for p in ({"lsh_dim": 2, "gamma": .125}, {"margin": float("nan")}, {"max_trials": 1.5}):
            with self.assertRaises(ValueError):
                validate_parameters(p)

    def test_projection_matches_nearpy_randomstate_and_mask_is_local(self):
        p = validate_parameters({})
        space = SemanticSpace(p, FakeEncoder())
        np.testing.assert_array_equal(space.normals, np.random.RandomState(1234).randn(3, 4))
        rng_before = torch.random.get_rng_state().clone()
        expected = torch.randperm(8, generator=torch.Generator().manual_seed(15485863 * 5))[:2].tolist()
        self.assertEqual(space.valid_regions(5), set(expected))
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
        signature, margin = space.describe("A sentence.")
        self.assertIn(signature, range(8))
        self.assertGreaterEqual(margin, 0)

    def test_maxout_is_bounded_and_never_marked_accepted(self):
        class Space:
            parameters = {"margin": .02}
            def valid_regions(self, previous): return {1}
            def describe(self, text): return (0, .5)
        calls = []
        def sample():
            calls.append(1)
            return "Sentence.", [1]
        result = rejection_sample(Space(), 7, sample, 3)
        self.assertEqual(len(calls), 3)
        self.assertTrue(result["maxed_out"])
        self.assertFalse(result["accepted"])
        self.assertFalse(result["valid_region"])

    def test_margin_rejection_then_acceptance(self):
        class Space:
            parameters = {"margin": .02}
            def valid_regions(self, previous): return {1}
            def describe(self, text): return (1, .001 if text == "Near." else .03)
        samples = iter([("Near.", [1]), ("Far.", [2])])
        result = rejection_sample(Space(), 0, lambda: next(samples), 5)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["trials"], 2)

    def test_incomplete_budget_fragment_is_retried_but_bounded(self):
        class Space:
            parameters = {"margin": .02}
            def valid_regions(self, previous): return {1}
            def describe(self, text):
                encoded.append(text)
                return (1, .1)
        encoded = []
        calls = []
        def sample():
            calls.append(1)
            return "unfinished fragment", [1, 2]
        result = rejection_sample(Space(), 0, sample, 3)
        self.assertEqual(len(calls), 3)
        self.assertTrue(result["incomplete"])
        self.assertFalse(result["accepted"])
        self.assertTrue(result["maxed_out"])
        self.assertEqual(len(encoded), 1, 'Only the final incomplete fallback needs an embedding')

    def test_attempt_progress_does_not_change_sampling_results(self):
        class Space:
            parameters = {"margin": .02}
            def valid_regions(self, previous): return {1}
            def describe(self, text): return (1, .1)
        def sampler():
            samples = iter([('incomplete', [1]), ('A sentence.', [2, 3])])
            return lambda: next(samples)
        attempts = []
        before = rejection_sample(Space(), 0, sampler(), 3)
        after = rejection_sample(Space(), 0, sampler(), 3, on_trial=attempts.append)
        self.assertEqual(before, after)
        self.assertEqual(attempts, [1, 2])

    def test_incomplete_first_candidate_does_not_prevent_a_valid_sentence(self):
        class Space:
            parameters = {"margin": .02}
            def valid_regions(self, previous): return {1}
            def describe(self, text): return (1, .1)
        samples = iter([('incomplete', [1]), ('A complete sentence.', [2, 3])])
        result = rejection_sample(Space(), 0, lambda: next(samples), 3)
        self.assertTrue(result['accepted'])
        self.assertEqual(result['trials'], 2)

    def test_detector_counts_sentences_and_excludes_incomplete_tail(self):
        class Space:
            def describe(self, text): return ({"Prompt.": 0, "One.": 1, "Two.": 2}[text], .1)
            def valid_regions(self, previous): return {previous + 1}
        detector = SemStampDetector(None, {}, space=Space())
        with patch("watermark_schemes.semstamp.sentences", return_value=["One.", "Two.", "unfinished"]):
            result = detector.score_text("Prompt.", "One. Two. unfinished", 6)
        self.assertEqual(result["sentence_count"], 2)
        self.assertEqual(result["valid_sentence_count"], 2)
        self.assertAlmostEqual(result["z_score"], math.sqrt(6))
        self.assertTrue(result["trailing_fragment_excluded"])
        self.assertEqual(result["score_unit"], "sentence transitions")

    def test_standalone_text_uses_first_sentence_as_context(self):
        class Space:
            def describe(self, text): return (1, .1)
            def valid_regions(self, previous): return {1}
        detector = SemStampDetector(None, {}, space=Space())
        with patch("watermark_schemes.semstamp.sentences", return_value=["Only one sentence."]):
            result = detector.score_text("", "Only one sentence.")
        self.assertTrue(result["insufficient_evidence"])
        self.assertFalse(result["is_watermarked"])
        self.assertEqual(result["sentence_count"], 0)


if __name__ == "__main__":
    unittest.main()

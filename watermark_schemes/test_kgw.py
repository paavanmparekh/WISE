import unittest

import torch

from watermark_schemes.kgw import KGW_PROFILE, KGWDetector, build_kgw_processor, detect, validate_parameters


class KGWTests(unittest.TestCase):
    def setUp(self):
        self.parameters = validate_parameters(
            {"gamma": 0.25, "delta": 2.0, "z_threshold": 4.0, "hash_key": 15485863}
        )

    def test_greenlist_is_deterministic(self):
        first = build_kgw_processor(100, self.parameters)
        second = build_kgw_processor(100, self.parameters)
        context = torch.tensor([19])
        self.assertTrue(torch.equal(first.greenlist(context), second.greenlist(context)))
        self.assertEqual(len(first.greenlist(context)), 25)

    def test_delta_changes_only_green_tokens(self):
        processor = build_kgw_processor(100, self.parameters)
        context = torch.tensor([[19]])
        changed = processor(context, torch.zeros((1, 100)))[0]
        self.assertEqual(int((changed == 2.0).sum()), 25)
        self.assertEqual(int((changed == 0.0).sum()), 75)

    def test_detector_uses_generation_profile(self):
        result = detect([7], [19, 23, 41], 100, self.parameters)
        self.assertEqual(result["profile"], KGW_PROFILE)
        self.assertEqual(result["token_count"], 3)

    def test_detector_reports_p_value_and_excludes_repeated_events(self):
        detector = KGWDetector(100, self.parameters, ignore_repeated_ngrams=True)
        first_green = next(iter(detector._green(7)))
        result = detector.score([7], [first_green, 7, first_green])
        self.assertEqual(result["input_token_count"], 3)
        self.assertEqual(result["scored_token_count"], 2)
        self.assertEqual(result["repeated_events_excluded"], 1)
        self.assertGreaterEqual(result["p_value"], 0.0)
        self.assertLessEqual(result["p_value"], 1.0)

    def test_threshold_is_inclusive(self):
        parameters = validate_parameters(
            {"gamma": 0.25, "delta": 2.0, "z_threshold": 0.0, "hash_key": 15485863}
        )
        detector = KGWDetector(20, parameters, ignore_repeated_ngrams=False)
        previous = 3
        tokens = []
        green = next(iter(detector._green(previous)))
        tokens.append(green)
        previous = green
        for _ in range(3):
            red = next(token for token in range(20) if token not in detector._green(previous))
            tokens.append(red)
            previous = red
        inclusive = detector.score([3], tokens)
        self.assertAlmostEqual(inclusive["z_score"], 0.0)
        self.assertTrue(inclusive["is_watermarked"])

    def test_fractional_watermark_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "whole positive integer"):
            validate_parameters({"gamma": 0.25, "delta": 2.0, "z_threshold": 4.0, "hash_key": 12.5})


if __name__ == "__main__":
    unittest.main()

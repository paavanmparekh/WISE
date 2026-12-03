import math
import unittest
from types import SimpleNamespace

import torch

from evaluation.quality import continuation_nll, distinct_n


class UniformModel:
    config = SimpleNamespace(max_position_embeddings=32, _name_or_path="uniform-test")

    def __call__(self, input_ids):
        batch, length = input_ids.shape
        return SimpleNamespace(logits=torch.zeros((batch, length, 4)))


class QualityTests(unittest.TestCase):
    def test_continuation_masking_scores_only_response_tokens(self):
        score = continuation_nll(UniformModel(), [0, 1, 2], [3, 0])
        self.assertEqual(score["token_count"], 2)
        self.assertAlmostEqual(score["mean_nll"], math.log(4), places=5)
        self.assertAlmostEqual(score["perplexity"], 4, places=5)

    def test_distinct_bigram(self):
        self.assertEqual(distinct_n([1, 2, 1, 2], 2), 2 / 3)


if __name__ == "__main__":
    unittest.main()

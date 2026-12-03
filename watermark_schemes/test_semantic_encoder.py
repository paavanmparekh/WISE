import unittest
import torch
from watermark_schemes.semantic_encoder import masked_mean_pool


class PoolingTests(unittest.TestCase):
    def test_padding_is_excluded_from_mean(self):
        values = torch.tensor([[[1., 2.], [3., 6.], [99., 99.]]])
        mask = torch.tensor([[1, 1, 0]])
        self.assertTrue(torch.equal(masked_mean_pool(values, mask), torch.tensor([[2., 4.]])))

    def test_empty_mask_is_finite(self):
        result = masked_mean_pool(torch.ones(1, 2, 3), torch.zeros(1, 2, dtype=torch.long))
        self.assertTrue(torch.equal(result, torch.zeros(1, 3)))

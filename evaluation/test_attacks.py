import unittest

from evaluation.attacks import random_token_deletion, random_token_substitution


class AttackTests(unittest.TestCase):
    def test_substitution_is_deterministic_and_exact(self):
        first = random_token_substitution(range(10), 0.3, 17, range(20, 30))
        second = random_token_substitution(range(10), 0.3, 17, range(20, 30))
        self.assertEqual(first, second)
        self.assertEqual(len(first["changed_positions"]), 3)
        self.assertTrue(all(first["token_ids"][index] != index for index in first["changed_positions"]))

    def test_deletion_removes_distinct_positions(self):
        result = random_token_deletion(range(10), 0.2, 8)
        self.assertEqual(len(result["changed_positions"]), 2)
        self.assertEqual(len(result["token_ids"]), 8)

    def test_zero_rate_is_identity(self):
        result = random_token_substitution([1, 2, 3], 0, 1, [4, 5])
        self.assertEqual(result["token_ids"], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()

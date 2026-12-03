import unittest
from unittest.mock import patch, Mock
from evaluation.synonyms import random_synonym_substitution, candidates


def tagger(tokens):
    return [(token, 'NN') for token in tokens]


def lookup(word, tag):
    return {'idea': (('thought', 'idea.n.01'),), 'car': (('automobile', 'car.n.01'),),
            'quick': (('speedy', 'quick.a.01'),)}.get(word, ())


class SynonymTests(unittest.TestCase):
    def test_inflected_verb_is_not_replaced_by_bare_lemma(self):
        wordnet = Mock()
        wordnet.morphy.return_value = 'be'
        candidates.cache_clear()
        with patch('evaluation.synonyms.resources', return_value=(None, wordnet)):
            self.assertEqual(candidates('are', 'VBP'), ())
        wordnet.synsets.assert_not_called()
        candidates.cache_clear()

    def attack(self, text, rate, seed=17):
        return random_synonym_substitution(text, rate, seed, tagger=tagger, lookup=lookup)

    def test_deterministic_case_punctuation_and_whitespace(self):
        text = 'Quick car,\n  an IDEA!'
        first = self.attack(text, 1)
        self.assertEqual(first, self.attack(text, 1))
        self.assertEqual(first['attacked_text'], 'Speedy automobile,\n  an THOUGHT!')
        self.assertEqual(''.join(item['original_text'] for item in first['segments']), text)
        self.assertEqual(first['edit_unit'], 'words')
        self.assertEqual(first['word_count'], 4)
        self.assertEqual(first['changed_word_count'], 3)
        self.assertEqual(first['actual_rate'], .75)

    def test_rate_targets_all_words_not_eligible_subset(self):
        result = self.attack('one two car four idea', .4)
        self.assertEqual(result['requested_word_count'], 2)
        self.assertEqual(result['changed_word_count'], 2)
        self.assertEqual(result['actual_rate'], .4)

    def test_no_candidates_and_zero_rate_are_identity_not_fake_edits(self):
        for text, rate in [('one two three', .3), ('car idea', 0), ('', .3)]:
            result = self.attack(text, rate)
            self.assertEqual(result['attacked_text'], text)
            self.assertEqual(result['changed_word_count'], 0)
            self.assertEqual(result['actual_rate'], 0)

    def test_invalid_rates_rejected(self):
        for rate in [-.1, 1.1, float('nan')]:
            with self.assertRaises(ValueError):
                self.attack('car idea', rate)

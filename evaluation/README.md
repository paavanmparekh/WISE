# Robustness attacks

The same registered attack is available to KGW, SynthID-Text, and SemStamp. Attack seeds depend on the experiment seed, attack, requested rate, and response index, not on detector outcomes. WISE never searches replacements for a preferred scheme or detector result.

- Token substitution/deletion: requested fraction of continuation token positions.
- Synonym substitution (`random_synonym_substitution`): requested fraction of English word positions, using WordNet 3.0 and NLTK English POS tags. Only uninflected content-word tags are eligible; proper nouns, inflected forms, multiword lemmas, punctuation, and unknown words are left alone. Single-word synonyms come from the first WordNet sense for the word's part of speech. Positions and replacements are randomly selected with a saved seed.

The synonym attack preserves case, punctuation, and whitespace but does **not** guarantee contextual meaning or grammar. It is a lexical substitution stress test, not a validated paraphrase attack. Actual rates may be below the requested rate when too few words have candidates. Rates count all English words, not just eligible words; outputs are retokenized before running the selected scheme's detector, so tokenizer length can change.

For each response WISE saves requested/actual word counts, actual rate, attack profile, seed, and detector result. Detailed original/replacement word spans are retained for the first 25 responses per condition; aggregate measurements cover all responses. Compare flags different attack profiles, insufficient detection evidence, or unchanged outputs instead of treating them as aligned attack evidence. Word-based rates must not be read as token-based rates.

Prepare public lexical assets once (from the repository root):

```powershell
python -m evaluation.prepare_attacks
```

Data is stored in the app's ignored `data/evaluation_assets/nltk_data/` folder. Runtime attack execution is offline.

Reference: [NLTK WordNet interface](https://www.nltk.org/howto/wordnet.html).

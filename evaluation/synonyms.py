"""Seeded English WordNet substitution, independent of watermark detectors."""
from functools import lru_cache
from pathlib import Path
import random
import re

ASSET_DIR = Path(__file__).resolve().parent.parent / 'wise-app' / 'data' / 'evaluation_assets' / 'nltk_data'
SYNONYM_PROFILE = 'wordnet-3.0-first-sense-base-pos-v1'


@lru_cache(maxsize=1)
def resources():
    import nltk
    from nltk.corpus import wordnet
    location = str(ASSET_DIR)
    if location not in nltk.data.path:
        nltk.data.path.insert(0, location)
    try:
        wordnet.ensure_loaded()
        if wordnet.get_version() != '3.0':
            raise RuntimeError('The synonym attack requires the WordNet 3.0 dictionary.')
        nltk.pos_tag(['example'])
    except LookupError as exc:
        raise RuntimeError('Synonym attack data is missing. Run python -m evaluation.prepare_attacks from Project.') from exc
    return nltk.pos_tag, wordnet


@lru_cache(maxsize=8192)
def candidates(word, tag):
    _, wordnet = resources()
    # Restrict to uninflected content words; do not guess plural/tense forms.
    pos = {'NN': 'n', 'JJ': 'a', 'VB': 'v', 'VBP': 'v', 'RB': 'r'}.get(tag)
    if not pos or not re.fullmatch('[a-z]+', word):
        return ()
    if word in {'be', 'have', 'do'} or wordnet.morphy(word, pos) != word:
        return ()
    synsets = wordnet.synsets(word, pos=pos)
    if not synsets:
        return ()
    # First (most common) sense is a transparent lexical heuristic, not a
    # guarantee of contextual equivalence. Never query a watermark/encoder.
    synset = synsets[0]
    return tuple((lemma, synset.name()) for lemma in sorted(set(synset.lemma_names()))
                 if lemma.lower() != word and re.fullmatch('[a-z]+', lemma))


def random_synonym_substitution(text, rate, seed, *, tagger=None, lookup=None):
    if not 0 <= rate <= 1:
        raise ValueError('Attack rate must be between 0 and 1.')
    if tagger is None:
        tagger, _ = resources()
    if lookup is None:
        lookup = candidates
    from nltk.tokenize import TreebankWordTokenizer
    spans = list(TreebankWordTokenizer().span_tokenize(text))
    tokens = [text[start:end] for start, end in spans]
    tagged = tagger(tokens)
    words = [(index, spans[index], token, tag) for index, (token, tag) in enumerate(tagged)
             if re.fullmatch(r"[A-Za-z]+(?:'[A-Za-z]+)?", token)]
    eligible = []
    for word_index, (_, span, word, tag) in enumerate(words):
        options = lookup(word.lower(), tag)
        if options:
            eligible.append((word_index, span, word, options))
    requested = round(len(words) * rate)
    rng = random.Random(seed)
    chosen = sorted(rng.sample(eligible, min(requested, len(eligible))), key=lambda item: item[1][0])
    edits = []
    chunks = []
    cursor = 0
    for word_index, (start, end), original, options in chosen:
        replacement, synset = options[rng.randrange(len(options))]
        replacement = replacement.upper() if original.isupper() else replacement.capitalize() if original.istitle() else replacement
        if start > cursor:
            chunks.append({'status': 'unchanged', 'original_text': text[cursor:start], 'attacked_text': text[cursor:start]})
        chunks.append({'status': 'substituted', 'original_text': original, 'attacked_text': replacement})
        edits.append({'word_index': word_index, 'start': start, 'end': end, 'original': original, 'replacement': replacement, 'synset': synset})
        cursor = end
    if cursor < len(text):
        chunks.append({'status': 'unchanged', 'original_text': text[cursor:], 'attacked_text': text[cursor:]})
    return {
        'attacked_text': ''.join(chunk['attacked_text'] for chunk in chunks),
        'changed_positions': [edit['word_index'] for edit in edits], 'edits': edits, 'segments': chunks,
        'word_count': len(words), 'eligible_word_count': len(eligible), 'requested_word_count': requested,
        'changed_word_count': len(edits), 'requested_rate': rate,
        'actual_rate': len(edits) / len(words) if words else 0.0,
        'seed': seed, 'edit_unit': 'words', 'attack_profile': SYNONYM_PROFILE,
    }

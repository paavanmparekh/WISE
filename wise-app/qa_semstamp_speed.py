"""Warm-CPU SemStamp check: compare inference calls and identical seeded output.

No experiments are created or modified. Timings are one fixture, not a speedup
guarantee. The reference only restores the old eager embedding of candidates.
"""
import argparse
import json
import time
from unittest.mock import patch
import torch
import server
from watermark_schemes import semstamp


def reference_rejection(space, previous_signature, sample, max_trials, on_trial=None):
    allowed = space.valid_regions(previous_signature)
    for trial in range(1, max_trials + 1):
        if on_trial:
            on_trial(trial)
        text, ids = sample()
        signature, margin = space.describe(text) if text.strip() else (previous_signature, 0.)
        finished = semstamp.complete_sentence(text)
        valid = signature in allowed
        accepted = bool(text.strip()) and finished and valid and margin >= space.parameters['margin']
        last = {'text': text, 'ids': ids, 'signature': signature, 'margin': margin,
                'trials': trial, 'accepted': accepted, 'valid_region': valid,
                'maxed_out': not accepted and trial == max_trials, 'incomplete': not finished}
        if accepted:
            break
    return last


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens', type=int, default=64)
    parser.add_argument('--trials', type=int, default=8)
    args = parser.parse_args()
    tokenizer, model = server.load_model()
    processor = server.build_visible_text_processor(tokenizer)
    semstamp.load_encoder().encode(['Warm-up sentence.'])
    semstamp.sentence_splitter()
    with torch.inference_mode():
        model(**tokenizer('Warm-up.', return_tensors='pt'))
    parameters = semstamp.validate_parameters({'max_trials': args.trials})
    generation = {'max_new_tokens': args.tokens, 'temperature': .8, 'top_p': .95, 'top_k': 50}
    original_describe = semstamp.SemanticSpace.describe
    optimized = semstamp.rejection_sample
    results = []
    for label, sampler in [('reference', reference_rejection), ('optimized', optimized)]:
        calls = []
        def describe(space, text):
            calls.append(text)
            return original_describe(space, text)
        torch.manual_seed(42)
        started = time.perf_counter()
        with patch.object(semstamp, 'rejection_sample', sampler), patch.object(semstamp.SemanticSpace, 'describe', describe):
            ids, metadata = semstamp.generate_continuation(
                model=model, tokenizer=tokenizer,
                prompt='The researchers shared their findings with the local community.',
                generation=generation, parameters=parameters, visible_text_processor=processor,
            )
        results.append({'path': label, 'seconds': round(time.perf_counter() - started, 3),
                        'encoder_calls': len(calls), 'ids': ids, 'sentences': metadata['sentences']})
    assert results[0]['ids'] == results[1]['ids'], 'Sampling output changed'
    assert results[0]['sentences'] == results[1]['sentences'], 'Acceptance or fallback metadata changed'
    assert results[1]['encoder_calls'] <= results[0]['encoder_calls']
    print(json.dumps({'identical_output': True, 'tokens': len(results[0]['ids']),
                      'results': [{key: item[key] for key in ('path', 'seconds', 'encoder_calls')} for item in results]}, indent=2), flush=True)


if __name__ == '__main__':
    main()

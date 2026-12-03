"""Live, opt-in pipeline smoke test. Creates its own experiment, never edits studies."""

import argparse
import json
import time
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:4173')
    parser.add_argument('--schemes', nargs='+', default=['KGW', 'SYNTHID_TEXT', 'SEMSTAMP'])
    parser.add_argument('--tokens', type=int, default=100)
    parser.add_argument('--keep', action='store_true', help='Keep successful test data for visual inspection.')
    parser.add_argument('--synonyms', action='store_true', help='Include the English WordNet synonym attack.')
    args = parser.parse_args()

    def api(path, body=None, method=None):
        request = Request(args.url + path, data=json.dumps(body).encode() if body is not None else None,
                          headers={'Content-Type': 'application/json'}, method=method)
        with urlopen(request, timeout=120) as response:
            return json.load(response)

    def wait(job):
        deadline = time.monotonic() + 900
        last = None
        while time.monotonic() < deadline:
            result = api('/api/jobs/' + job['id'])
            status = (result['status'], result.get('message'))
            if status != last:
                print(json.dumps({'job': job['kind'], 'status': status}), flush=True)
                last = status
            if result['status'] == 'failed':
                raise AssertionError(result.get('message'))
            if result['status'] == 'completed':
                return result
            time.sleep(1)
        raise TimeoutError('Test job exceeded 15 minutes; inspect it before removing its experiment.')

    experiment = api('/api/experiments', {'setup': {
        'name': 'QA - three-scheme workflow', 'task': 'open_ended_continuation',
        'prompt_source': 'custom', 'prompt_count': 1,
        'custom_prompts': ['The researchers shared their findings with the local community.'],
        'generation': {'max_new_tokens': args.tokens, 'temperature': 0.8, 'top_p': 0.95, 'top_k': 50, 'seed': 42},
    }})
    path = '/api/experiments/' + experiment['id']
    print(json.dumps({'experiment_id': experiment['id']}), flush=True)
    succeeded = False
    try:
        configurations = []
        for algorithm in args.schemes:
            parameters = {'gamma': .25, 'delta': 2, 'z_threshold': 4, 'hash_key': 15485863} if algorithm == 'KGW' else {}
            experiment = api(path + '/configurations', {'algorithm': algorithm, 'parameters': parameters})
            configurations.append(experiment['active_configuration_id'])
        wait(api(path + '/runs', {'kind': 'baseline'}))
        baseline = api(path)['baseline']
        assert len(baseline['responses']) == 1
        assert baseline['responses'][0]['token_count'] == args.tokens
        evaluation_ids = []
        for algorithm, configuration_id in zip(args.schemes, configurations):
            api(path + '/active-configuration', {'configuration_id': configuration_id}, 'PUT')
            wait(api(path + '/runs', {'kind': 'watermarked', 'configuration_id': configuration_id}))
            current = api(path)
            assert current['baseline'] == baseline, 'Shared baseline changed'
            run = next(r for r in current['runs'] if r['configuration_id'] == configuration_id)
            assert run['responses'][0]['sampling_seed'] == baseline['responses'][0]['sampling_seed']
            if algorithm != 'SEMSTAMP':
                assert run['responses'][0]['token_count'] == args.tokens
            for property_name in ('completeness', 'soundness', 'quality', 'robustness'):
                body = {'configuration_id': configuration_id, 'property': property_name}
                if property_name == 'robustness':
                    attacks = ['random_token_substitution', 'random_token_deletion']
                    if args.synonyms:
                        attacks.append('random_synonym_substitution')
                    body.update(attacks=attacks, rates=[.1, .2, .3])
                wait(api(path + '/evaluations', body))
            current = api(path)
            evaluation_ids.append(current['active_evaluation_id'])
            assert current['workflow']['evaluate'] == 'complete'
            detection = api(path + '/test-bench/detections', {
                'configuration_id': configuration_id, 'prompt': baseline['responses'][0]['prompt'],
                'text': run['responses'][0]['continuation'],
            })
            assert detection['algorithm'] == algorithm
            print(json.dumps({'scheme': algorithm, 'tokens': run['responses'][0]['token_count'], 'evaluation': 'complete'}), flush=True)
        for configuration_id, evaluation_id in zip(configurations, evaluation_ids):
            current = api(path + '/active-configuration', {'configuration_id': configuration_id}, 'PUT')
            assert current['baseline'] == baseline
            assert current['active_evaluation_id'] == evaluation_id
            assert current['workflow']['evaluate'] == 'complete'
        if len(configurations) >= 2:
            comparison = api(path + '/comparison', {'configuration_ids': configurations})
            assert len(comparison['schemes']) == len(configurations)
            assert all(s['completed_tests'] == 4 for s in comparison['schemes'])
            assert comparison['quality_comparable']
            assert comparison['robustness_conditions']
            assert all(c['comparable'] or c['reason'] for c in comparison['robustness_conditions'])
            print(json.dumps({'comparison': {
                'quality_comparable': comparison['quality_comparable'],
                'robustness_comparable': sum(c['comparable'] for c in comparison['robustness_conditions']),
                'robustness_total': len(comparison['robustness_conditions']),
                'cautions': comparison['cautions'],
            }}), flush=True)
        api(path + '/complete', {})
        succeeded = True
        print(json.dumps({'passed': True, 'experiment_id': experiment['id'], 'kept': args.keep}), flush=True)
    finally:
        if not (args.keep and succeeded):
            try:
                api(path, method='DELETE')
            except Exception as error:
                print('Cleanup pending: ' + str(error), flush=True)


if __name__ == '__main__':
    main()

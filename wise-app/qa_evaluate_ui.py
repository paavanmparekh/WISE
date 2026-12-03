"""Browser checks on a disposable, generated QA experiment; never deletes studies."""
import argparse
import copy
import json
from pathlib import Path
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '.qa-deps'))
from playwright.sync_api import sync_playwright

BASE = 'http://127.0.0.1:4173'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment_id')
    args = parser.parse_args()
    endpoint = f'{BASE}/api/experiments/{args.experiment_id}'
    with urlopen(endpoint) as response:
        experiment = json.load(response)
    assert experiment['name'].startswith('QA -'), 'Use a disposable QA experiment only'
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', headless=True)
        page = browser.new_page(viewport={'width': 1440, 'height': 900})
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(BASE, wait_until='networkidle')
        page.locator(f'[data-open-experiment="{args.experiment_id}"]').click()
        page.locator('[data-stage="evaluate"]').click()
        tabs = page.locator('[data-evaluation-property]')
        assert tabs.count() == 5
        assert page.locator('[data-evaluation-property="completeness"]').get_attribute('aria-pressed') == 'true'
        page.locator('[data-evaluation-property="completeness"]').focus()
        page.keyboard.press('ArrowRight')
        assert page.locator('[data-evaluation-property="soundness"]').evaluate('el => el === document.activeElement')
        page.keyboard.press('Enter')
        assert page.locator('#evaluationChapterHeading').inner_text() == 'False alarms'
        other = page.locator('#evaluatePage .evaluation-watermarks [data-activate-configuration][aria-pressed="false"]').first
        other_id = other.get_attribute('data-activate-configuration')
        other.click()
        page.locator(f'#evaluatePage .evaluation-watermarks [data-activate-configuration="{other_id}"][aria-pressed="true"]').wait_for()
        page.wait_for_function('document.querySelector("#evaluatePage .evaluation-watermarks button[aria-pressed=true]") === document.activeElement')

        page.locator('[data-evaluation-property="robustness"]').click()
        for checkbox in page.locator('input[name="notebookAttack"]').all():
            checkbox.uncheck()
        assert page.locator('#runPropertyEvaluation').is_disabled()
        assert 'Select at least one attack' in page.locator('#notebookWorkSummary').inner_text()
        page.locator('[data-evaluation-property="completeness"]').click()
        page.route(endpoint + '/evaluations', lambda route: route.fulfill(status=503, content_type='application/json', body=json.dumps({'error': 'Generation service unavailable.'})))
        page.locator('#runPropertyEvaluation').click()
        page.locator('#evaluationError').wait_for(state='visible')
        assert 'try again' in page.locator('#evaluationError').inner_text()
        assert page.locator('#runPropertyEvaluation').is_enabled()
        page.unroute(endpoint + '/evaluations')

        artifacts = ROOT / 'qa-artifacts'
        artifacts.mkdir(exist_ok=True)
        page.locator('[data-evaluation-property="soundness"]').click()
        page.locator('#notebookHistogram .single-score-summary').wait_for(state='visible')
        page.screenshot(path=str(artifacts / 'evaluate-desktop.png'), full_page=True)
        page.locator('[data-evaluation-property="sandbox"]').click()
        assert page.locator('#continueToComparison').is_enabled()
        assert page.locator('#runSandboxDetector').is_disabled()
        assert page.locator('#sandboxDetectorSource option[value="baseline"]').get_attribute('disabled') is not None, errors
        detector = endpoint + '/test-bench/detections'
        pending = []
        page.route(detector, lambda route: pending.append(route))
        page.locator('#sandboxPrompt').fill('This generation prompt must not silently seed detection.')
        page.locator('#sandboxDetectorPrompt').fill('Explicit original prompt.')
        page.locator('#sandboxDetectorInput').fill('Text before request.')
        page.locator('#runSandboxDetector').click()
        page.wait_for_function('document.querySelector("#runSandboxDetector").textContent.includes("Checking")')
        assert pending[0].request.post_data_json['prompt'] == 'Explicit original prompt.'
        page.locator('#sandboxDetectorInput').fill('Edited while checking.')
        pending[0].fulfill(status=200, content_type='application/json', body=json.dumps({'detection': {'is_watermarked': True, 'z_score': 5, 'scored_token_count': 4}}))
        page.wait_for_function('document.querySelector("#runSandboxDetector").textContent === "Run detector"')
        assert page.locator('#sandboxDetectorResult').is_hidden(), 'Stale text decision displayed'
        page.unroute(detector)
        page.route(detector, lambda route: route.fulfill(status=503, content_type='application/json', body=json.dumps({'error': 'Temporary detector error.'})))
        page.locator('#runSandboxDetector').click()
        page.locator('#sandboxError').wait_for(state='visible')
        assert page.locator('#sandboxDetectorInput').input_value() == 'Edited while checking.'
        page.unroute(detector)
        page.set_viewport_size({'width': 390, 'height': 844})
        page.wait_for_timeout(350)  # Let the existing sidebar width transition settle.
        assert page.locator('.sidebar').bounding_box()['width'] <= 77
        assert page.locator('#evaluatePage').bounding_box()['width'] >= 280
        page.screenshot(path=str(artifacts / 'evaluate-mobile.png'), full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1')
        assert page.locator('[data-evaluation-property="sandbox"]').is_visible()
        page.locator('#continueToComparison').click()
        assert page.locator('#comparePage').is_visible()

        # Serve an incomplete, one-scheme snapshot without changing saved data.
        fixture = copy.deepcopy(experiment)
        active = fixture['active_configuration_id']
        fixture['configurations'] = [item for item in fixture['configurations'] if item['id'] == active]
        for evaluation in fixture['evaluations']:
            evaluation['property_status'] = {}
            evaluation['results'] = {}
        page.route(endpoint, lambda route: route.fulfill(status=200, content_type='application/json', body=json.dumps(fixture)))
        page.reload(wait_until='networkidle')
        page.locator(f'[data-open-experiment="{args.experiment_id}"]').click()
        page.locator('[data-stage="evaluate"]').click()
        assert page.locator('#continueToComparison').is_disabled()
        assert page.locator('#evaluationAddWatermark').is_visible()
        assert 'second watermark' in page.locator('#evaluationContinueHint').inner_text()
        assert page.locator('#nextEvaluationProperty').is_enabled()
        page.locator('#nextEvaluationProperty').click()
        assert page.locator('#evaluationChapterHeading').inner_text() == 'False alarms'
        # Saving remains available even when tests in the visible snapshot are unfinished.
        page.locator('#evaluationSaveExperiment').click()
        page.locator('#homePage').wait_for(state='visible')
        # A second configured scheme enables Compare without pretending its
        # unfinished properties have results.
        fixture['configurations'] = experiment['configurations']
        page.locator(f'[data-open-experiment="{args.experiment_id}"]').click()
        page.locator('[data-stage="evaluate"]').click()
        assert page.locator('#continueToComparison').is_enabled()
        assert 'not been run' in page.locator('#evaluationContinueHint').inner_text()
        assert not errors, errors
        print(json.dumps({'result': 'passed', 'page_errors': errors, 'checks': ['segmented selectors', 'keyboard navigation', 'scheme focus', 'empty attack prevention', 'inline retry', 'stale detector rejection', 'single-scheme guidance', 'bottom compare flow', 'mobile overflow']}))
        browser.close()


if __name__ == '__main__':
    main()

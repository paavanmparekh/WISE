"""Disposable live checks for the product theme, copy, and save-progress flow."""
import json
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '.qa-deps'))
from playwright.sync_api import sync_playwright

BASE = 'http://127.0.0.1:4173'


def api(path, body=None, method=None):
    request = Request(BASE + path, data=json.dumps(body).encode() if body is not None else None,
                      headers={'Content-Type': 'application/json'}, method=method)
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def wait(job):
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        current = api('/api/jobs/' + job['id'])
        if current['status'] == 'completed':
            return
        if current['status'] == 'failed':
            raise AssertionError(current.get('message'))
        time.sleep(.5)
    raise TimeoutError('A QA generation job is still running; inspect it before cleanup.')


def main():
    experiment = api('/api/experiments', {'setup': {
        'name': 'QA - product UI ' + uuid.uuid4().hex[:6],
        'task': 'open_ended_continuation', 'prompt_source': 'custom', 'prompt_count': 1,
        'custom_prompts': ['The researchers shared their findings with the local community.'],
        'generation': {'max_new_tokens': 32, 'temperature': .8, 'top_p': .95, 'top_k': 50, 'seed': 42},
    }})
    path = '/api/experiments/' + experiment['id']
    errors = []
    artifacts = ROOT / 'qa-artifacts'
    artifacts.mkdir(exist_ok=True)
    try:
        experiment = api(path + '/configurations', {'algorithm': 'KGW', 'parameters': {'gamma': .25, 'delta': 2, 'z_threshold': 4, 'hash_key': 15485863}})
        kgw_id = experiment['active_configuration_id']
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel='chrome', headless=True)
            page = browser.new_page(viewport={'width': 1440, 'height': 900})
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto(BASE, wait_until='networkidle')
            assert page.locator('.home-heading p').count() == 0
            assert page.evaluate('getComputedStyle(document.documentElement).getPropertyValue("--primary").trim()') == '#245c9f'
            page.screenshot(path=str(artifacts / 'product-home.png'), full_page=True)
            page.locator(f'[data-open-experiment="{experiment["id"]}"]').click()
            page.locator('[data-stage="setup"]').click()
            page.screenshot(path=str(artifacts / 'product-setup.png'), full_page=True)
            page.locator('[data-stage="configure"]').click()
            assert page.locator('.scheme-card').count() == 3
            assert page.locator('.scheme-card b').count() == 0
            assert 'Not added' not in page.locator('#configurePage').inner_text()
            assert 'Selected' not in page.locator('#configurePage').inner_text()
            page.screenshot(path=str(artifacts / 'product-configure.png'), full_page=True)
            page.locator('[data-stage="generate"]').click()
            assert 'locked' not in page.locator('#generatePage').inner_text().lower()
            assert page.locator('#completeExperiment').is_enabled()
            assert page.locator('#goToEvaluate').is_disabled()
            # A failed save is visible, retryable, and does not imply success.
            page.route(BASE + path + '/complete', lambda route: route.fulfill(status=503, content_type='application/json', body=json.dumps({'error': 'Temporary storage error.'})))
            page.locator('#completeExperiment').click()
            page.locator('#generatePage [data-save-error]').wait_for(state='visible')
            assert page.locator('#completeExperiment').is_enabled()
            assert page.locator('#completeExperiment').inner_text() == 'Save experiment'
            page.unroute(BASE + path + '/complete')
            page.locator('#completeExperiment').click()
            page.locator('#homePage').wait_for(state='visible')
            saved = api(path)
            assert saved['saved_at']
            assert saved['workflow']['generate'] == 'not_started'
            assert saved['workflow']['evaluate'] == 'skipped'
            print('Saved before generation', flush=True)

            wait(api(path + '/runs', {'kind': 'baseline'}))
            wait(api(path + '/runs', {'kind': 'watermarked', 'configuration_id': kgw_id}))
            generated = api(path)
            baseline = generated['baseline']
            kgw_run = generated['runs'][0]
            # Save matched responses without ever starting evaluation.
            api(path + '/complete', {})
            assert api(path)['workflow']['evaluate'] == 'skipped'
            # A newly selected scheme with no output must not block saving the
            # baseline or the first scheme's results.
            added = api(path + '/configurations', {'algorithm': 'SYNTHID_TEXT', 'parameters': {}})
            synthid_id = added['active_configuration_id']
            page.reload(wait_until='networkidle')
            page.locator(f'[data-open-experiment="{experiment["id"]}"]').click()
            page.locator('#generatePage').wait_for(state='visible')
            assert page.locator('#completeExperiment').is_enabled()
            assert page.locator('#goToEvaluate').is_disabled()
            page.screenshot(path=str(artifacts / 'product-generate.png'), full_page=True)
            page.locator('#completeExperiment').click()
            page.locator('#homePage').wait_for(state='visible')
            saved = api(path)
            assert saved['active_configuration_id'] == synthid_id
            assert saved['baseline'] == baseline
            assert saved['runs'][0] == kgw_run
            assert saved['workflow']['generate'] == 'partial'
            assert saved['workflow']['evaluate'] == 'skipped'
            print('Saved generated results with an ungenerated active scheme', flush=True)

            page.locator(f'[data-open-experiment="{experiment["id"]}"]').click()
            page.locator(f'[data-workspace-stage="generate"] [data-activate-configuration="{kgw_id}"]').click()
            page.locator('#goToEvaluate').wait_for(state='visible')
            page.wait_for_function('!document.querySelector("#goToEvaluate").disabled')
            page.locator('#goToEvaluate').click()
            page.locator('#runPropertyEvaluation').click()
            page.wait_for_function('document.querySelector("#evaluationPropertyStatus").textContent === "Complete"', timeout=120000)
            page.screenshot(path=str(artifacts / 'product-evaluate.png'), full_page=True)
            page.locator('#continueToComparison').click()
            page.locator('#buildComparison').click()
            page.locator('#comparisonResults').wait_for(state='visible')
            page.screenshot(path=str(artifacts / 'product-compare.png'), full_page=True)
            assert 'Not run' in page.locator('#comparisonOverviewBody').inner_text()
            page.set_viewport_size({'width': 390, 'height': 844})
            page.wait_for_timeout(350)
            page.screenshot(path=str(artifacts / 'product-mobile.png'), full_page=True)
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1')
            page.locator('#compareFinishExperiment').click()
            page.locator('#homePage').wait_for(state='visible')
            assert not errors, errors
            print(json.dumps({'passed': True, 'browser_errors': errors, 'saved_states': ['not_generated', 'generated_without_evaluation', 'ungenerated_active_scheme', 'partial_evaluation']}), flush=True)
            browser.close()
    finally:
        # Only this script's unique record is ever removed.
        api(path, method='DELETE')


if __name__ == '__main__':
    main()

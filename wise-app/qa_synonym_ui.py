"""Read-only browser checks against a completed disposable three-scheme run."""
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
    endpoint = BASE + '/api/experiments/' + args.experiment_id
    with urlopen(endpoint) as response:
        experiment = json.load(response)
    assert experiment['name'].startswith('QA -'), 'Use a disposable QA study only.'
    semstamp = next(item for item in experiment['configurations'] if item['algorithm'] == 'SEMSTAMP')
    assert experiment['active_configuration_id'] == semstamp['id']
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', headless=True)
        page = browser.new_page(viewport={'width': 1440, 'height': 900})
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(BASE, wait_until='networkidle')
        page.locator(f'[data-open-experiment="{args.experiment_id}"]').click()
        page.locator('#homePage').wait_for(state='hidden')
        page.locator('[data-stage="generate"]').click()
        assert page.locator('#watermarkStatus').text_content() == 'Generated'
        assert 'No SemStamp response' not in page.locator('#watermarkResponse').inner_text()
        page.locator('#goToEvaluate').click()
        page.locator('[data-evaluation-property="robustness"]').click()
        assert page.locator('input[name="notebookAttack"][value="random_synonym_substitution"]').is_visible()
        assert page.locator('#notebookAttackCount').inner_text() == '3 selected'
        condition = '[data-notebook-attack="random_synonym_substitution"][data-notebook-rate="0.1"]'
        page.locator(condition).click()
        page.locator('#notebookEvidenceBody [data-evidence-prompt]').first.wait_for()
        page.wait_for_function('document.querySelector("#notebookEvidenceBody").innerText.includes("words")')
        page.locator('#notebookEvidenceBody [data-evidence-prompt]').first.click()
        page.locator('#notebookEvidenceDetail .diff-token.substituted').first.wait_for()
        assert 'Changed-word view' in page.locator('#notebookEvidenceDetail').inner_text()
        assert 'Detector result' in page.locator('#notebookEvidenceDetail').inner_text()
        artifacts = ROOT / 'qa-artifacts'
        artifacts.mkdir(exist_ok=True)
        page.evaluate('window.scrollTo(0, 0)')
        page.wait_for_timeout(350)
        page.screenshot(path=str(artifacts / 'synonym-evidence.png'), full_page=True)
        page.locator('#continueToComparison').click()
        page.locator('#buildComparison').click()
        page.locator('#comparisonResults').wait_for(state='visible')
        page.locator('[data-compare-property="robustness"]').click()
        synonym_rows = page.locator('#comparisonTableBody tr').filter(has_text='Synonym substitution')
        assert synonym_rows.count() == 3
        assert 'words changed' in synonym_rows.first.inner_text()
        page.set_viewport_size({'width': 390, 'height': 844})
        page.wait_for_timeout(350)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1')
        page.screenshot(path=str(artifacts / 'synonym-compare-mobile.png'), full_page=True)

        # Simulate an unsuccessful generation without changing any saved data.
        fixture = copy.deepcopy(experiment)
        fixture['runs'] = [run for run in fixture['runs'] if run['configuration_id'] != semstamp['id']]
        next(item for item in fixture['configurations'] if item['id'] == semstamp['id'])['generation_error'] = 'Simulated encoder error.'
        fixture['current_stage'] = 'generate'
        page.route(endpoint, lambda route: route.fulfill(status=200, content_type='application/json', body=json.dumps(fixture)))
        page.route(endpoint + '/runs', lambda route: route.fulfill(status=202, content_type='application/json', body=json.dumps({'id': 'qa-failed-job', 'kind': 'watermarked', 'status': 'queued'})))
        page.route(BASE + '/api/jobs/qa-failed-job', lambda route: route.fulfill(status=200, content_type='application/json', body=json.dumps({'id': 'qa-failed-job', 'kind': 'watermarked', 'status': 'failed', 'message': 'Simulated encoder error.'})))
        page.reload(wait_until='networkidle')
        page.locator(f'[data-open-experiment="{args.experiment_id}"]').click()
        page.locator('#generatePage').wait_for(state='visible')
        assert page.locator('#generationError').is_visible()
        page.locator('#runWatermarked').click()
        page.wait_for_function('document.querySelector("#generationError").textContent.includes("Simulated encoder error") && !document.querySelector("#generationError").hidden')
        page.wait_for_function('!document.querySelector("#runWatermarked").disabled && state.activeJob === null')
        assert page.locator('#generatePage').is_visible()
        assert page.locator('#evaluatePage').is_hidden()
        assert page.locator('#runWatermarked').is_enabled()
        assert not errors, errors
        print(json.dumps({'passed': True, 'checks': ['SemStamp generation', 'synonym selection', 'word highlights', 'actual edit rates', 'three-scheme comparison', 'mobile layout', 'generation failure recovery'], 'page_errors': errors}))
        browser.close()


if __name__ == '__main__':
    main()

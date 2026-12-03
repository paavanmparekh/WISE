"""Small, disposable browser smoke test for WISE navigation and scheme setup."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".qa-deps"))
from playwright.sync_api import sync_playwright  # noqa: E402


BASE = "http://127.0.0.1:4173"


def main() -> None:
    experiment_id = None
    errors = []
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(BASE, wait_until="networkidle")
            page.get_by_role("button", name="New experiment").click()
            assert page.locator('.workflow-nav .step-copy small').count() == 0
            assert page.locator('#taskType option:disabled').count() == 4
            assert page.locator('#taskType').input_value() == 'open_ended_continuation'
            assert page.locator('#setupPage .page-heading > span').count() == 0
            page.locator("#experimentName").fill("WISE UI smoke test")
            page.locator("#promptSource").select_option("wise_starter")
            page.locator("#promptCount").fill("1")
            page.get_by_role("button", name="Save setup").click()
            page.locator("#configurePage.active").wait_for()
            assert page.locator('#configurePage .page-heading > span').count() == 0
            assert page.locator('#stageContext').is_hidden()
            artifacts = ROOT / 'qa-artifacts'
            artifacts.mkdir(exist_ok=True)
            page.screenshot(path=str(artifacts / 'reading-configure.png'), full_page=True)
            with urllib.request.urlopen(f"{BASE}/api/experiments") as response:
                listing = json.load(response)
            matches = [item["id"] for item in listing["experiments"] if item["name"] == "WISE UI smoke test"]
            assert len(matches) == 1, "Temporary experiment could not be uniquely identified"
            experiment_id = matches[0]
            page.locator(".scheme-card[data-scheme=SEMSTAMP]").click()
            assert page.locator("#semstampForm").is_visible()
            assert page.locator("#semThreshold").input_value() == "2.3"
            assert page.locator("#saveSemstampConfiguration").is_enabled()
            page.locator("#previousStage").click()
            assert page.locator("#setupPage").is_visible()
            page.locator("#nextStage").click()
            assert page.locator("#configurePage").is_visible()
            page.locator(".scheme-card[data-scheme=KGW]").click()
            page.locator("#saveConfiguration").click()
            page.locator("#generatePage.active").wait_for()
            assert page.locator('#generatePage .page-heading > span').count() == 0
            page.screenshot(path=str(artifacts / 'reading-generate.png'), full_page=True)
            page.locator("#collapseButton").click()
            assert page.locator("body").evaluate("el => el.classList.contains('sidebar-collapsed')")
            for stage in ("setup", "configure"):
                marker = page.locator(f'[data-stage="{stage}"] .complete-mark')
                assert marker.is_visible(), f"{stage} completion marker hidden when collapsed"
            page.locator("[data-add-watermark]").first.click()
            page.locator(".scheme-card[data-scheme=SEMSTAMP]").click()
            assert page.locator("#semstampForm").is_visible()
            page.locator("#saveSemstampConfiguration").click()
            page.locator("#generatePage.active").wait_for()
            assert page.locator('[data-stage="compare"]').is_enabled()
            page.locator('[data-stage="compare"]').click()
            assert page.locator("#comparePage").is_visible()
            assert page.locator('#comparePage .page-heading > span').count() == 0
            assert page.locator('#buildComparison').inner_text() == 'Show results'
            assert page.locator('[data-compare-scheme]').count() == 2
            assert page.locator('[data-compare-scheme]:checked').count() == 2
            assert page.locator("#buildComparison").is_disabled(), "No baseline should disable comparison"
            page.set_viewport_size({"width": 390, "height": 844})
            page.locator("#comparisonResults").evaluate("el => { el.hidden = false; }")
            assert page.locator('[data-compare-property="robustness"]').is_visible()
            assert page.locator(".comparison-scroll-hint").first.is_visible()
            assert page.locator(".compare-properties").evaluate("el => getComputedStyle(el).display") == "grid"
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
            print(json.dumps({"result": "passed", "experiment_id": experiment_id, "page_errors": errors}))
            browser.close()
    finally:
        # Delete only the test record created above. If the page did not expose
        # an id, resolve it by its unique test name without touching user data.
        if experiment_id is None:
            try:
                with urllib.request.urlopen(f"{BASE}/api/experiments") as response:
                    listing = json.load(response)
                matches = [item["id"] for item in listing["experiments"] if item["name"] == "WISE UI smoke test"]
                if len(matches) == 1:
                    experiment_id = matches[0]
            except Exception:
                pass
        if experiment_id:
            request = urllib.request.Request(f"{BASE}/api/experiments/{experiment_id}", method="DELETE")
            urllib.request.urlopen(request).close()
    if errors:
        raise AssertionError("Browser errors: " + "; ".join(errors))


if __name__ == "__main__":
    main()

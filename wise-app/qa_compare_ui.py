"""Read-only browser check of the completed multi-scheme comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".qa-deps"))
from playwright.sync_api import sync_playwright  # noqa: E402


BASE = "http://127.0.0.1:4173"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_id", help="ID of an existing experiment with at least two configured schemes")
    args = parser.parse_args()
    browser_errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("pageerror", lambda error: browser_errors.append(str(error)))
        page.goto(BASE, wait_until="networkidle")
        page.locator(f'[data-open-experiment="{args.experiment_id}"]').click()
        page.locator('[data-stage="compare"]').click()
        assert page.locator("#comparePage").is_visible()
        scheme_count = page.locator('[data-compare-scheme]:checked').count()
        assert scheme_count >= 2
        page.locator("#buildComparison").click()
        page.locator("#comparisonResults").wait_for(state="visible")
        assert page.locator("#comparisonTableHead th").count() == scheme_count + 1
        assert page.locator("#comparisonOverviewBody tr").count() == 4
        page.locator('[data-overview-property="quality"]').click()
        assert page.locator('[data-compare-property="quality"]').get_attribute("aria-pressed") == "true"
        assert "matched prompts and evaluator" in page.locator("#comparisonMetricNote").inner_text()
        artifact_dir = ROOT / "qa-artifacts"
        artifact_dir.mkdir(exist_ok=True)
        page.screenshot(path=str(artifact_dir / "compare-quality-desktop.png"), full_page=True)
        page.locator('[data-compare-property="robustness"]').click()
        attack_rows = page.locator("#comparisonTableBody tr").count()
        assert attack_rows >= 1
        assert "attack conditions match" in page.locator("#comparisonPropertyDescription").inner_text()
        page.screenshot(path=str(artifact_dir / "compare-robustness-desktop.png"), full_page=True)
        desktop_width = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
        assert desktop_width <= 1, f"Desktop horizontal overflow: {desktop_width}px"
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(200)
        assert page.locator('[data-compare-property="robustness"]').is_visible()
        assert page.locator(".comparison-scroll-hint").first.is_visible()
        mobile_width = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
        assert mobile_width <= 1, f"Mobile horizontal overflow: {mobile_width}px"
        page.screenshot(path=str(artifact_dir / "compare-robustness-mobile.png"), full_page=True)
        print(json.dumps({
            "result": "passed",
            "schemes": scheme_count,
            "overview_rows": page.locator("#comparisonOverviewBody tr").count(),
            "robustness_rows": attack_rows,
            "desktop_overflow_px": desktop_width,
            "mobile_overflow_px": mobile_width,
            "page_errors": browser_errors,
        }))
        browser.close()
    if browser_errors:
        raise AssertionError("Browser errors: " + "; ".join(browser_errors))


if __name__ == "__main__":
    main()

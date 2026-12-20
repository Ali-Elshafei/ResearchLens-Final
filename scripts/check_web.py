"""Actual Edge smoke checks and screenshots; no mocked application code."""
import json
import os
import re
from pathlib import Path
from src.config import ROOT, OUTPUTS
from src.data_loader import load_split


def main():
    from playwright.sync_api import sync_playwright
    browser_path = Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
    if not browser_path.exists():
        raise FileNotFoundError('Edge was not found. Set the browser path for this machine.')
    checks = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=str(browser_path), headless=True)
        context = browser.new_context(viewport={'width':1440,'height':1000})
        page = context.new_page()
        page.goto(os.getenv('RESEARCHLENS_URL','http://127.0.0.1:8501'), wait_until='domcontentloaded')
        page.get_by_role('heading', name='ResearchLens', exact=True).wait_for(timeout=90000)
        page.get_by_role('button', name=re.compile('Explore evidence')).wait_for()
        assert page.get_by_role('tab', name='Explore papers').is_visible()
        assert not page.get_by_test_id('stException').count()
        checks.append('Desktop renders research workspace, paper selection and question form without exceptions.')
        page.get_by_text('Ask a question', exact=True).wait_for()
        page.wait_for_timeout(700)
        page.screenshot(path=str(OUTPUTS/'figures/app_desktop.png'), full_page=True)
        page.get_by_role('tab', name='How it works').click()
        page.get_by_role('heading', name='Evidence first, from input to answer').wait_for()
        checks.append('How-it-works tab is accessible.')
        page.get_by_role('tab', name='Measured results').click()
        page.get_by_role('heading', name='Measured performance').wait_for()
        checks.append('Measured-results tab is accessible.')
        page.get_by_role('tab', name='Explore papers').click()
        page.get_by_text('Summarize a section', exact=True).click()
        page.get_by_role('combobox', name='Section to summarize').wait_for()
        checks.append('Section-summary mode exposes the real section selector.')
        selector = page.get_by_role('combobox', name='Selected papers (up to 3)')
        selector.click()
        page.get_by_role('option', name=load_split('train')[1]['title'], exact=True).click()
        page.keyboard.press('Escape')
        page.get_by_text('Compare papers', exact=True).click()
        checks.append('A second real paper can be selected and comparison mode is available.')
        page.locator('input[type=file]').set_input_files(str(ROOT/'data/samples/ResearchLens_Example.pdf'))
        page.get_by_text('ResearchLens_Example.pdf', exact=True).first.wait_for(timeout=30000)
        assert not page.get_by_test_id('stException').count()
        checks.append('Real PDF upload is accepted without application exception.')
        mobile_context = browser.new_context(viewport={'width':390,'height':844})
        mobile = mobile_context.new_page()
        mobile.goto(os.getenv('RESEARCHLENS_URL','http://127.0.0.1:8501'))
        mobile.get_by_role('heading', name='ResearchLens', exact=True).wait_for(timeout=90000)
        mobile.get_by_role('button', name=re.compile('Explore evidence')).wait_for()
        geometry = mobile.evaluate('''() => ({viewport:innerWidth, body:document.body.scrollWidth,
           hero:document.querySelector('.hero').getBoundingClientRect().toJSON(),
           paragraph:document.querySelector('.hero p').getBoundingClientRect().toJSON()})''')
        mobile.screenshot(path=str(OUTPUTS/'figures/app_mobile.png'), full_page=True)
        assert mobile.get_by_role('heading', name='ResearchLens', exact=True).is_visible()
        checks.append('Mobile viewport retains the main workspace heading.')
        mobile_context.close()
        context.close()
        browser.close()
    report = {'passed':len(checks),'checks':checks,'browser':'Installed Edge, headless Playwright',
              'mobile_geometry':geometry,
              'scope':'Rendering, navigation and PDF ingestion; real NLP/generation are covered separately by integration tests.'}
    (OUTPUTS/'revision/web_checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__': main()

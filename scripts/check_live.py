"""Verify one completed, real local-model task through the actual browser UI."""
import hashlib
import json
import os
import re
import time
from src.config import OUTPUTS


def main():
    from playwright.sync_api import sync_playwright
    question = 'Which human language is studied in this paper?'
    key = hashlib.sha256(question.encode()).hexdigest()[:16]
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless=True)
        page = browser.new_page(viewport={'width':1440,'height':1000})
        page.goto(os.getenv('RESEARCHLENS_URL','http://127.0.0.1:8501'))
        page.get_by_role('textbox',name='Research question').wait_for(timeout=90000)
        page.get_by_role('textbox',name='Research question').fill(question)
        started = time.monotonic()
        page.get_by_role('button',name=re.compile('Explore evidence')).click()
        page.locator(f'#completed-task-{key}').wait_for(state='attached',timeout=120000)
        assert not page.get_by_test_id('stException').count()
        assert not page.get_by_text(re.compile('The research task could not complete')).count()
        assert 'Japanese data' in page.locator('body').inner_text()
        page.locator('a[href="#evidence-e1"]').first.click()
        page.locator('#evidence-e1').wait_for(state='attached')
        label = page.get_by_text('LAST COMPLETED RESEARCH TASK',exact=True)
        label.evaluate("el => {el.style.scrollMarginTop='80px';el.scrollIntoView({block:'start'});}")
        page.screenshot(path=str(OUTPUTS/'figures/live_qa_verified.png'))
        result = {'passed':True,'question':question,'elapsed_seconds':round(time.monotonic()-started,3),
                  'completion_check':'Server-rendered question-hash marker after actual agent completion, not input text.',
                  'scope':'Real first-training-paper QA; this is a functional/latency check, not an answer-accuracy score.'}
        browser.close()
    (OUTPUTS/'revision/live_ui_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__': main()

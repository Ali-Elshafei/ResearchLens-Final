"""Record actual app interactions in Edge, including local-model generation.

Run after evaluation: python -m demo.record_demo
Silent screen recording; on-screen chapter captions explain the actions.
"""
import json
import os
import re
import time
import hashlib
import sys
import subprocess
from pathlib import Path
from src.config import ROOT, OUTPUTS
from src.data_loader import load_split


def assemble_video(steps, target):
    from PIL import Image
    from io import BytesIO
    ffmpeg = __import__('imageio_ffmpeg').get_ffmpeg_exe()
    command = [str(ffmpeg),'-hide_banner','-loglevel','error','-f','image2pipe','-vcodec','mjpeg',
               '-framerate','1','-i','pipe:0', '-c:v','libvpx-vp9',
               '-deadline','realtime','-cpu-used','8','-threads','2','-b:v','800k','-pix_fmt','yuv420p','-y',str(target)]
    process = subprocess.Popen(command,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        for step in steps:
            with Image.open(ROOT/step['frame']) as picture:
                buffer = BytesIO()
                picture.convert('RGB').save(buffer,format='JPEG',quality=95,subsampling=0)
                frame_bytes = buffer.getvalue()
            for _ in range(step['hold_seconds']):
                process.stdin.write(frame_bytes)
        process.stdin.close()
    except OSError:
        raise RuntimeError(process.stderr.read().decode('utf-8',errors='replace'))
    errors = process.stderr.read().decode('utf-8',errors='replace')
    if process.wait() != 0:
        raise RuntimeError(errors)


def main():
    if '--assemble-only' in sys.argv:
        report = json.loads((ROOT/'demo/CAPTURE_MANIFEST.json').read_text(encoding='utf-8'))
        assemble_video(report['chapters'], ROOT/report['file'])
        (ROOT/'demo/RECORDING_MANIFEST.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))
        return
    condensed = '--condensed' in sys.argv
    from playwright.sync_api import sync_playwright
    from urllib.request import urlopen
    from urllib.error import URLError
    os.environ['PLAYWRIGHT_BROWSERS_PATH'] = str(ROOT/'cache/playwright')
    papers = load_split('train')[:2]
    folder = ROOT/'demo/recordings'
    folder.mkdir(exist_ok=True)
    for attempt in range(90):
        try:
            with urlopen(os.getenv('RESEARCHLENS_URL','http://127.0.0.1:8501')+'/_stcore/health',timeout=2) as response:
                if response.status == 200: break
        except (URLError, OSError):
            time.sleep(1)
    else:
        raise RuntimeError('ResearchLens did not become ready on port 8501.')
    steps = []
    started = time.monotonic()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', headless=True)
        video_options = {} if condensed else {'record_video_dir':str(folder), 'record_video_size':{'width':1440,'height':1000}}
        context = browser.new_context(viewport={'width':1440,'height':1000}, **video_options)
        page = context.new_page()
        page.set_default_timeout(45000)
        page.goto(os.getenv('RESEARCHLENS_URL','http://127.0.0.1:8501'))
        page.get_by_role('heading', name='ResearchLens', exact=True).wait_for()

        def chapter(title, seconds=12):
            timeline = sum(s['hold_seconds'] for s in steps) if condensed else round(time.monotonic()-started,2)
            steps.append({'seconds':timeline, 'chapter':title, 'hold_seconds':seconds})
            print(title, flush=True)
            page.evaluate('''text => {
                let panel = document.getElementById('demo-caption');
                if (!panel) {panel = document.createElement('div'); panel.id='demo-caption';
                  panel.style.cssText='position:fixed;bottom:12px;left:320px;right:24px;z-index:99999;background:#12243df2;color:white;padding:15px 22px;border-radius:12px;font:18px sans-serif;box-shadow:0 4px 20px #0003;pointer-events:none';
                  document.body.appendChild(panel);}
                panel.textContent=text;
            }''', ('Condensed real-app walkthrough · waits omitted | ' if condensed else '') + title)
            if condensed:
                page.wait_for_timeout(1200)
                stills = ROOT/'demo/stills'
                stills.mkdir(exist_ok=True)
                frame = stills/f'chapter_{len(steps):02}.png'
                page.screenshot(path=str(frame))
                steps[-1]['frame'] = str(frame.relative_to(ROOT))
            else:
                page.wait_for_timeout(seconds*1000)

        def submit(question):
            # Allow pending widget reruns to finish before submitting a new task.
            page.wait_for_timeout(1800)
            page.get_by_role('button',name='Stop',exact=True).wait_for(state='hidden',timeout=300000)
            page.get_by_role('textbox', name='Research question').fill(question)
            page.get_by_role('button', name=re.compile('Explore evidence')).click()
            completed_key = hashlib.sha256(question.encode()).hexdigest()[:16]
            page.locator(f'#completed-task-{completed_key}').wait_for(state='attached',timeout=300000)
            page.get_by_role('button',name='Stop',exact=True).wait_for(state='hidden',timeout=300000)
            page.wait_for_timeout(1200)
            assert not page.get_by_test_id('stException').count()
            assert not page.get_by_text(re.compile('The research task could not complete')).count()

        def focus(locator):
            locator.evaluate("el => {el.style.scrollMarginTop='80px'; el.scrollIntoView({block:'start'});}")

        chapter('ResearchLens | Ziyad Azzaz, Ali Bassem, Abdelrahman Rowehil | Local NLP research assistant', 23)
        page.get_by_role('tab', name='How it works').click()
        chapter('Our pipeline: preprocessing, TF-IDF/BM25, MiniLM/FAISS, rank fusion, local Qwen and bounded tools.', 18)
        page.get_by_role('tab', name='Explore papers').click()
        chapter('1. Ask a question about a real QASPER paper. The paper text is retrieved locally.', 12)
        submit('Which human language is studied in this paper?')
        focus(page.get_by_text('LAST COMPLETED RESEARCH TASK', exact=True))
        chapter('The actual answer is shown with evidence. Invalid model citations trigger exact source excerpts.', 20)
        assert 'Japanese data' in page.locator('body').inner_text()
        page.locator('a[href="#evidence-e1"]').first.click()
        page.locator('#evidence-e1').wait_for(state='attached')
        context_panel = page.get_by_test_id('stExpander').filter(has_text='Retrieved context').first
        context_panel.locator('summary').click()
        focus(page.get_by_text('Supporting evidence',exact=True))
        chapter('2. Inspect the source passage, original section and chunk/paragraph identifiers.', 20)
        execution = page.get_by_test_id('stExpander').filter(has_text='Agent execution')
        execution.locator('summary').click()
        focus(execution)
        chapter('3. Actual agent trace: plan, retrieve, verify, bounded retry, synthesize and validate.', 22)
        page.get_by_text('Summarize a section', exact=True).click()
        page.get_by_role('combobox', name='Section to summarize').click()
        page.get_by_role('option', name='Abstract', exact=True).click()
        chapter('4. Summarize one selected section with the same source-preserving NLP pipeline.', 10)
        submit('Summarize the Abstract section in three short points.')
        focus(page.get_by_text('LAST COMPLETED RESEARCH TASK', exact=True))
        chapter('This is an extractive summary of the selected abstract, with its evidence available below.', 18)
        selector = page.get_by_role('combobox', name='Selected papers (up to 3)')
        selector.click()
        page.get_by_role('option', name=papers[1]['title'], exact=True).click()
        page.keyboard.press('Escape')
        page.get_by_text('Compare papers', exact=True).click()
        chapter('5. Compare two real papers. The planner retrieves each requested field separately for each paper.', 12)
        submit('Compare these papers by method, language and reported results. Do not rank different tasks.')
        focus(page.get_by_text('LAST COMPLETED RESEARCH TASK', exact=True))
        chapter('The cited comparison and per-paper evidence are real outputs. Missing evidence is disclosed.', 22)
        body = page.locator('body').inner_text()
        assert 'discourse' in body and 'Japanese' in body and '.52 F1-micro' in body
        focus(page.get_by_text('Reported Results',exact=True).first)
        chapter('Source excerpts remain inspectable for each comparison dimension. Citation IDs alone do not prove correctness.', 18)
        page.locator('input[type=file]').set_input_files(str(ROOT/'data/samples/ResearchLens_Example.pdf'))
        page.get_by_text('ResearchLens_Example.pdf', exact=True).first.wait_for()
        page.get_by_text('Summarize a section', exact=True).click()
        page.get_by_role('combobox', name='Section to summarize').wait_for()
        chapter('6. Upload a real PDF. Extracted sources retain actual PDF page numbers instead of guessed locations.', 12)
        submit('Summarize the selected page in three short points.')
        focus(page.get_by_text('LAST COMPLETED RESEARCH TASK', exact=True))
        assert 'PDF page 1' in page.locator('body').inner_text()
        chapter('The uploaded example PDF is processed through the same local pipeline, with page-based sections.', 15)
        page.get_by_text('Ask a question', exact=True).click()
        submit('What is the telescope mirror diameter used in this project?')
        focus(page.get_by_text('LAST COMPLETED RESEARCH TASK', exact=True))
        assert 'Insufficient evidence' in page.locator('body').inner_text()
        chapter('7. An unrelated question exercises the real evidence check and bounded retry. Inspect the observed answer.', 18)
        page.get_by_role('tab', name='Measured results').click()
        focus(page.get_by_role('heading', name='Measured performance'))
        chapter('8. Measured QASPER test results: baselines, recall, MRR and evidence metrics on a fixed-seed sample.', 25)
        focus(page.get_by_text('Answer quality', exact=True))
        chapter('Answer EM/F1, abstentions and fallback rates are reported honestly. These are project metrics, not leaderboard scores.', 20)
        chapter('Submission includes executed notebook, source code, tests, model/data provenance, evaluation artifacts and viva preparation.', 15)
        duration = time.monotonic()-started
        # Keep the overview close to the requested 5–7 minutes without editing out failures.
        if not condensed and duration < 300:
            page.wait_for_timeout(min(50,300-duration)*1000)
        video = None if condensed else page.video
        page.screenshot(path=str(OUTPUTS/'figures/demo_final.png'))
        context.close()
        target = ROOT/'demo/ResearchLens_Demo.webm'
        if video:
            video.save_as(str(target))
        browser.close()
    report = {'file':str(target.relative_to(ROOT)), 'recording':('Condensed walkthrough of real completed Edge interactions, assembled from captured app screenshots; inference waits omitted; silent captions.' if condensed else 'Actual Edge app interactions; silent with chapter captions.'),
              'duration_seconds':sum(s['hold_seconds'] for s in steps) if condensed else round(time.monotonic()-started,2),
              'capture_elapsed_seconds':round(time.monotonic()-started,2),'chapters':steps,
              'review':'Review the video before university submission; add your own narration if required.'}
    (ROOT/'demo/CAPTURE_MANIFEST.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if condensed:
        assemble_video(steps, target)
    (ROOT/'demo/RECORDING_MANIFEST.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__': main()

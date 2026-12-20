"""Audit software deliverables separately from human/team obligations."""
import json
import re
import hashlib
import csv
from src.config import ROOT, MODELS, OUTPUTS
from src.artifacts import read_log


def main():
    required = ['README.md','docs/CHANGES.md','docs/PRESENTATION_FILES.md','outputs/revision/development.json','outputs/revision/review.md','requirements.txt','launch.ps1',
                'ResearchLens_Final.ipynb','reports/ResearchLens_Final.html',
                'data/samples/ResearchLens_Example.pdf','outputs/revision/live_ui_check.json',
                'reports/RESULTS.md','outputs/revision/retrieval_summary.csv','outputs/revision/qa_summary.json',
                'outputs/revision/agent_ablation_summary.csv','outputs/revision/comparison_results.json',
                'outputs/revision/experiment_manifest.json','outputs/revision/environment.json',
                'outputs/revision/web_checks.json',
                'models/manifest.json','data/raw/qasper/qasper-test-v0.3.json']
    checks = {name:(ROOT/name).exists() for name in required}
    notebook = {'exists':False,'code_cells':0,'executed_cells':0,'errors':[]}
    source_checks = []
    path = ROOT/'ResearchLens_Final.ipynb'
    if path.exists():
        nb = json.loads(path.read_text(encoding='utf-8'))
        cells = [c for c in nb['cells'] if c['cell_type']=='code']
        notebook = {'exists':True, 'code_cells':len(cells),
                    'executed_cells':sum(c.get('execution_count') is not None for c in cells),
                    'errors':[o.get('evalue') for c in cells for o in c.get('outputs',[]) if o['output_type']=='error']}
        for cell in nb['cells']:
            meta = cell.get('metadata',{})
            if meta.get('researchlens_source_path'):
                source = ROOT/meta['researchlens_source_path']
                source_checks.append(source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()==meta['researchlens_source_sha256'])
    model_checks = []
    if (MODELS/'manifest.json').exists():
        for model in json.loads((MODELS/'manifest.json').read_text()):
            for file in model.get('files',[]):
                p = ROOT/'models'/('minilm' if 'MiniLM' in model['repository'] else 'qwen')/file['file']
                valid = p.exists() and p.stat().st_size == file['bytes']
                if valid:
                    with p.open('rb') as stream:
                        valid = hashlib.file_digest(stream, 'sha256').hexdigest() == file['sha256']
                model_checks.append(valid)
    tests = read_log(OUTPUTS/'logs/pytest.txt') if (OUTPUTS/'logs/pytest.txt').exists() else ''
    integrity = {'checked':False}
    manifest_path = OUTPUTS/'revision/experiment_manifest.json'
    if manifest_path.exists() and (OUTPUTS/'revision/qa_predictions.json').exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        ids = set(manifest['question_ids'])
        predictions = json.loads((OUTPUTS/'revision/qa_predictions.json').read_text(encoding='utf-8'))
        earlier_path = OUTPUTS/'metrics/baseline_v1/experiment_manifest.json'
        earlier = set(json.loads(earlier_path.read_text(encoding='utf-8'))['question_ids']) if earlier_path.exists() else set()
        with (OUTPUTS/'revision/retrieval_per_question.csv').open(encoding='utf-8',newline='') as file:
            retrieval = list(csv.DictReader(file))
        integrity = {'checked':True, 'complete':manifest.get('status')=='complete',
                     'same_order':manifest['question_ids']==json.loads((OUTPUTS/'metrics/experiment_manifest.json').read_text())['question_ids'],
                     'qa_order':[a['question_id'] for a in predictions]==manifest['question_ids'][:50],
                     'sample_has_unique_ids':len(ids)==manifest['retrieval_sample_size'],
                     'disjoint_from_inspected_first_test_sample':not bool(ids & earlier),
                     'qa_count_matches_manifest':len(predictions)==manifest['qa_sample_size'],
                     'qa_ids_belong_to_sample':all(row['question_id'] in ids for row in predictions),
                     'retrieval_row_count_matches':len(retrieval)==4*manifest['retrieval_evaluable_questions'],
                     'all_prediction_traces_exist':all((OUTPUTS/'revision/traces'/f"{row['trace_id']}.json").exists() for row in predictions)}
    web = json.loads((OUTPUTS/'revision/web_checks.json').read_text(encoding='utf-8')) if (OUTPUTS/'revision/web_checks.json').exists() else {}
    video_files = [p for p in (ROOT/'demo').glob('ResearchLens_Demo.*') if p.suffix.lower() in {'.mp4','.webm','.mov'} and p.stat().st_size > 100000]
    live = json.loads((OUTPUTS/'revision/live_ui_check.json').read_text())
    software_ready = live.get('passed') is True and all(checks.values()) and notebook['code_cells'] > 0 and notebook['code_cells'] == notebook['executed_cells'] and not notebook['errors'] and bool(source_checks) and all(source_checks) and bool(model_checks) and all(model_checks) and all(integrity.values()) and web.get('passed',0)>=7 and bool(re.search(r'\d+ passed',tests)) and not re.search(r'\d+ failed|\d+ error',tests)
    video_check_path = OUTPUTS/'revision/video_check.json'
    video_check = json.loads(video_check_path.read_text(encoding='utf-8')) if video_check_path.exists() else {}
    checked_video = ROOT/video_check.get('file','__missing_video__')
    video_verified = bool(video_check.get('full_decode_passed')) and checked_video.is_file() and checked_video.stat().st_size == video_check.get('bytes')
    report = {'files':checks, 'notebook':notebook,'all_model_files_present_and_size_verified':bool(model_checks) and all(model_checks),
              'all_model_sha256_verified':bool(model_checks) and all(model_checks),
              'notebook_source_snapshot_matches_files':bool(source_checks) and all(source_checks),
              'source_files_in_notebook':len(source_checks),
              'experiment_integrity':integrity, 'browser_checks_passed':web.get('passed',0),
              'tests_summary':tests[-1500:], 'software_ready':software_ready,
              'demo_videos':[str(p.relative_to(ROOT)) for p in video_files],
              'demo_decode_verified':video_verified,
              'demo_duration':video_check.get('duration') if video_verified else None,
              'submission_complete':False,
              'student_actions':['Review the three supplied names and record actual student contributions.',
                                 'Confirm idea-form registration, rehearse discussion and confirm submission status with course staff.'] + (['Review the actual demonstration video and add student narration if needed.'] if video_files else ['Record and review the required real demonstration video.']),
              'note':'Human contribution, registration and university upload cannot be certified by this automated audit.'}
    (ROOT/'reports/SUBMISSION_AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf-8',newline='\n')
    print(json.dumps(report,indent=2))
    if not software_ready or not video_verified:
        raise SystemExit(1)


if __name__ == '__main__': main()

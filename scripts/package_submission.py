"""Build a reviewable ZIP; does not upload or publish anything."""
import argparse
from pathlib import Path
import zipfile
import json
import hashlib
from src.config import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--include-models', action='store_true', help='Include ~1.1 GB pretrained weights for offline running.')
    args = parser.parse_args()
    output = ROOT/'reports'/('ResearchLens_Submission.zip' if args.include_models else 'ResearchLens_Code_And_Notebook.zip')
    # The same allowlist works in a fresh checkout and in an extracted ZIP.
    patterns = ['.gitignore','README.md','ResearchLens_Final.ipynb','requirements.txt','requirements/*.txt',
                'launch.ps1','.streamlit/config.toml','pytest.ini','app/*.py','src/*.py','tests/*.py',
                'scripts/*.py','scripts/*.ps1','scripts/discussion.md','docs/*.md',
                'demo/*.py','demo/*.json','demo/ResearchLens_Demo.webm','demo/stills/chapter_*.png',
                'reports/ResearchLens_Final.html','reports/RESULTS.md','reports/SUBMISSION_AUDIT.json',
                'data/LICENSE*','data/samples/*.json','data/samples/ResearchLens_Example.pdf',
                'models/manifest.json','models/LICENSE*','outputs/logs/pytest.txt',
                'outputs/revision/*.json','outputs/revision/*.csv','outputs/revision/*.png',
                'outputs/revision/review.md','outputs/revision/traces/*.json','outputs/figures/*.png',
                'outputs/metrics/experiment_manifest.json','outputs/metrics/baseline_v1/experiment_manifest.json',
                'outputs/metrics/qa_summary.json','outputs/metrics/comparison_results.json',
                'outputs/metrics/*_summary.csv']
    files = sorted({p for pattern in patterns for p in ROOT.glob(pattern) if p.is_file()})
    if args.include_models:
        for item in json.loads((ROOT/'models/manifest.json').read_text()):
            files.extend(ROOT/item['path']/f['file'] for f in item['files'])
        files.extend((ROOT/'data/raw/qasper').glob('qasper-*.tgz'))
        files.extend((ROOT/'data/raw/qasper').glob('qasper-*.json'))
    manifest = ROOT/'reports'/('ZIP_CONTENTS_FULL.json' if args.include_models else 'ZIP_CONTENTS_CODE.json')
    manifest.write_text(json.dumps({'archive':output.name, 'includes_model_weights':args.include_models,
        'excluded':['.envs/','cache/','__pycache__/','demo/recordings/'],
        'files':[{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size} for p in files]},indent=2),encoding='utf-8')
    files.append(manifest)
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as archive:
        for file in sorted(set(files)):
            if file.exists() and file != output:
                archive.write(file,file.relative_to(ROOT))
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f'ZIP CRC check failed: {bad}')
        names = set(archive.namelist())
        expected = {'README.md','ResearchLens_Final.ipynb','reports/ResearchLens_Final.html',
                    'docs/PRESENTATION_FILES.md','demo/ResearchLens_Demo.webm','requirements.txt',
                    'scripts/prepare.py','models/manifest.json','src/agent_workflow.py','app/streamlit_app.py',
                    'outputs/revision/experiment_manifest.json','data/samples/ResearchLens_Example.pdf'}
        if args.include_models:
            expected |= {'models/minilm/model.safetensors','models/qwen/model.safetensors'}
        if not expected <= names:
            raise RuntimeError(f'ZIP missing key deliverables: {expected-names}')
    with output.open('rb') as stream:
        digest = hashlib.file_digest(stream,'sha256').hexdigest()
    output.with_suffix('.zip.sha256').write_text(digest+'  '+output.name+'\n',encoding='ascii')
    print(output, output.stat().st_size, 'bytes; CRC verified; SHA-256', digest)


if __name__ == '__main__': main()

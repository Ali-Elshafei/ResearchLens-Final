"""Download official data/models, audit splits, and save provenance."""
import argparse
import hashlib
import json
import platform
import shutil
import sys
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from src.config import ROOT, DATA, MODELS, OUTPUTS, EMBEDDING_MODEL, GENERATION_MODEL

URLS = {
    'qasper-train-dev-v0.3.tgz': 'https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz',
    'qasper-test-and-evaluator-v0.3.tgz': 'https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz',
}


def download(url: str, destination: Path):
    from urllib.request import urlopen, Request
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.partial')
    with urlopen(Request(url, headers={'User-Agent': 'ResearchLens/1.0'}), timeout=180) as response:
        with temporary.open('wb') as output:
            while block := response.read(1024 * 1024):
                output.write(block)
    temporary.replace(destination)


def prepare_data():
    from src.data_loader import SPLIT_FILES, load_split, dataset_audit
    for path in (DATA/'processed', DATA/'samples', OUTPUTS/'revision'):
        path.mkdir(parents=True, exist_ok=True)
    folder = DATA / 'raw/qasper'
    provenance = []
    for filename, url in URLS.items():
        path = folder / filename
        download(url, path)
        provenance.append({'url': url, 'file': filename, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        # Read permitted members directly, never extract untrusted archive paths.
        with tarfile.open(path) as archive:
            for member in archive.getmembers():
                if Path(member.name).name in SPLIT_FILES.values() and member.isfile():
                    (folder / Path(member.name).name).write_bytes(archive.extractfile(member).read())
                elif member.isfile() and ('evaluator' in member.name.lower() or Path(member.name).name.lower().startswith('readme')):
                    official = folder / 'official'
                    official.mkdir(exist_ok=True)
                    (official / Path(member.name).name).write_bytes(archive.extractfile(member).read())
    splits = {name: load_split(name) for name in SPLIT_FILES}
    audit = dataset_audit(splits)
    audit['sources'] = provenance
    audit['downloaded_at_utc'] = datetime.now(timezone.utc).isoformat()
    (OUTPUTS / 'revision/dataset_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    samples = [p for split in splits.values() for p in split][:5]
    (DATA / 'samples/five_real_records.json').write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding='utf-8')
    for split, papers in splits.items():
        path = DATA / f'processed/{split}.jsonl'
        with path.open('w', encoding='utf-8') as output:
            for paper in papers:
                output.write(json.dumps(paper, ensure_ascii=False) + '\n')
    print(json.dumps(audit, indent=2), flush=True)


def prepare_models():
    for model in json.loads((MODELS/'manifest.json').read_text()):
        for item in model['files']:
            path = ROOT / model['path'] / item['file']
            url = f"https://huggingface.co/{model['repository']}/resolve/{model['revision']}/{item['file']}"
            download(url, path)
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != item['sha256']:
                    raise ValueError(f"Remove corrupt file and retry: {item['file']}")
        print('Verified', model['repository'], flush=True)


def environment_report():
    (OUTPUTS/'revision').mkdir(parents=True, exist_ok=True)
    import psutil
    import torch
    report = {'python': sys.version, 'platform': platform.platform(),
              'cpu': platform.processor(), 'ram_gb': round(psutil.virtual_memory().total / 1024**3, 2),
              'physical_cpu_cores': psutil.cpu_count(logical=False), 'logical_cpu_cores': psutil.cpu_count(),
              'disk_free_gb': round(shutil.disk_usage(ROOT).free / 1024**3, 2), 'torch': torch.__version__,
              'cuda_available': torch.cuda.is_available()}
    if platform.system() == 'Windows':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            report['cpu'] = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    try:
        hardware = subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],
                                  capture_output=True,text=True,timeout=10,check=True)
        report['nvidia_hardware'] = hardware.stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        report['nvidia_hardware'] = []
    if torch.cuda.is_available():
        report.update(gpu=torch.cuda.get_device_name(0), vram_gb=torch.cuda.get_device_properties(0).total_memory/1024**3)
    (OUTPUTS / 'revision/environment.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-only', action='store_true')
    parser.add_argument('--models-only', action='store_true')
    args = parser.parse_args()
    if not args.models_only:
        prepare_data()
    if not args.data_only:
        prepare_models()
        environment_report()


if __name__ == '__main__':
    main()

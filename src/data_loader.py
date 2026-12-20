"""Load the original QASPER v0.3 JSON without executing remote dataset code."""
import json
from collections import Counter
from .config import DATA
from .preprocessing import normalize_text

SPLIT_FILES = {'train': 'qasper-train-v0.3.json', 'validation': 'qasper-dev-v0.3.json',
               'test': 'qasper-test-v0.3.json'}


def load_split(split: str) -> list[dict]:
    if split not in SPLIT_FILES:
        raise ValueError(f'Unknown split: {split}')
    path = DATA / 'raw/qasper' / SPLIT_FILES[split]
    if not path.exists():
        raise FileNotFoundError('Run python -m scripts.prepare first to download QASPER.')
    raw = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError('Expected original QASPER paper-ID dictionary.')
    papers = []
    for paper_id, record in raw.items():
        if not isinstance(record.get('full_text'), list) or not isinstance(record.get('qas'), list):
            raise ValueError(f'Malformed paper {paper_id}')
        papers.append({**record, 'id': paper_id, 'split': split})
    return papers


def answer_text(answer: dict) -> str:
    if answer.get('unanswerable'):
        return 'unanswerable'
    # False is a valid "no" answer; it must not be treated as an empty field.
    if answer.get('yes_no') is not None:
        return 'yes' if answer['yes_no'] else 'no'
    return normalize_text(', '.join(answer.get('extractive_spans', [])) or answer.get('free_form_answer', ''))


def references(qa: dict) -> list[str]:
    return [answer_text(a['answer']) for a in qa['answers']]


def dataset_audit(splits: dict[str, list[dict]]) -> dict:
    report = {'splits': {}, 'paper_overlap': {}, 'schema': 'original QASPER v0.3 JSON'}
    for split, papers in splits.items():
        kinds = Counter()
        missing = []
        for paper in papers:
            if not paper.get('title') or not paper.get('full_text'):
                missing.append(paper['id'])
            for qa in paper['qas']:
                for ann in qa['answers']:
                    a = ann['answer']
                    kind = ('unanswerable' if a.get('unanswerable') else 'yes_no' if a.get('yes_no') is not None
                            else 'extractive' if a.get('extractive_spans') else 'free_form')
                    kinds[kind] += 1
        report['splits'][split] = {'papers': len(papers), 'questions': sum(len(p['qas']) for p in papers),
                                   'answers': sum(len(q['answers']) for p in papers for q in p['qas']),
                                   'answer_categories': dict(kinds), 'missing_title_or_text': missing}
    names = list(splits)
    for i, first in enumerate(names):
        for second in names[i+1:]:
            overlap = sorted({p['id'] for p in splits[first]} & {p['id'] for p in splits[second]})
            report['paper_overlap'][f'{first}/{second}'] = overlap
            if overlap:
                raise ValueError(f'Paper leakage between {first} and {second}: {overlap}')
    return report

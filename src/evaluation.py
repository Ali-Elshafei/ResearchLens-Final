"""Project metrics: paragraph coverage and multi-reference normalized QA overlap.

These are explicitly project metrics, not the official QASPER leaderboard evaluator.
"""
from collections import Counter
import re
import string
from .chunking import paragraphs
from .preprocessing import normalize_text


def normalize_answer(text: str) -> str:
    text = re.sub(r'\[E\d+\]', '', text).lower()
    text = ''.join(c for c in text if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def token_metrics(prediction: str, reference: str) -> dict:
    p, r = normalize_answer(prediction).split(), normalize_answer(reference).split()
    exact = float(p == r)
    if not p or not r:
        return dict(exact_match=exact, precision=exact, recall=exact, f1=exact)
    common = sum((Counter(p) & Counter(r)).values())
    precision, recall = common/len(p), common/len(r)
    return dict(exact_match=exact, precision=precision, recall=recall,
                f1=2*precision*recall/(precision+recall) if common else 0.0)


def qa_metrics(prediction: str, references: list[str]) -> dict:
    if not references:
        raise ValueError('Reference answers are required.')
    scores = [token_metrics(prediction, reference) for reference in references]
    # Choose one reference by highest F1 for coherent P/R/F1; EM uses any match.
    best = max(scores, key=lambda s: s['f1'])
    return {**best, 'exact_match': max(s['exact_match'] for s in scores)}


def set_metrics(predicted: set, gold: set) -> dict:
    if not predicted and not gold:
        return dict(precision=1.0, recall=1.0, f1=1.0)
    common = len(predicted & gold)
    precision, recall = common/max(len(predicted), 1), common/max(len(gold), 1)
    return dict(precision=precision, recall=recall,
                f1=2*precision*recall/(precision+recall) if common else 0.0)


def gold_paragraphs(paper: dict, qa: dict) -> dict:
    lookup = {}
    for p in paragraphs(paper):
        lookup.setdefault(normalize_text(p['text']), set()).add(p['paragraph_id'])
    evidence = {normalize_text(e) for ann in qa['answers'] for e in ann['answer'].get('evidence', []) if e}
    matched = set()
    unmatched = []
    for text in evidence:
        if text in lookup:
            matched |= lookup[text]
        else:
            unmatched.append(text)
    return {'paragraph_ids': matched, 'unmatched': unmatched, 'annotated_count': len(evidence),
            'float_count': sum(e.startswith('FLOAT SELECTED') for e in evidence)}


def retrieval_metrics(hits: list[dict], gold: set[str]) -> dict:
    if not gold:
        raise ValueError('Retrieval metrics require mapped textual evidence.')
    def found(k):
        return set().union(*(set(h['paragraph_ids']) for h in hits[:k])) if hits else set()
    first = next((rank for rank, h in enumerate(hits[:10], 1) if set(h['paragraph_ids']) & gold), None)
    return {'recall_at_5': len(found(5) & gold)/len(gold),
            'recall_at_10': len(found(10) & gold)/len(gold),
            'mrr_at_10': 1/first if first else 0.0,
            **{f'evidence_{k}': v for k, v in set_metrics(found(5), gold).items()}}


def score_cells(cases, reviews, get_trace):
    """Bind the assistant review to exact text. Changed cells require a new review."""
    lookup = {(r['case'],r['paper'],r['field']):r for r in reviews}
    counts = Counter(total=0, cited=0, swapped=0, unsupported=0)
    for case in cases:
        result = get_trace(case['trace_id'])
        assert case['comparison_evidence'] == result['comparison_evidence']
        for cell in case['comparison_evidence']:
            key = (case['case_id'],cell['paper_id'],cell['dimension'])
            review = lookup.pop(key)
            if review['quote'] != cell['evidence_excerpt']:
                raise ValueError('Reassess changed table cells before reporting.')
            counts['total'] += 1
            counts[review['verdict']] += 1
            if cell['citation']:
                hit = result['sources'][cell['citation'][1:-1]]
                counts['cited'] += 1
                counts['swapped'] += int(hit['paper_id'] != cell['paper_id'])
                counts['unsupported'] += int(cell['evidence_excerpt'] not in hit['quotes'])
    assert not lookup
    return dict(counts)

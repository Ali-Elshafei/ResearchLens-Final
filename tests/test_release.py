"""Content gates for the checked-in outputs. No inference inside these tests."""
import json
from src.config import RESULTS, OUTPUTS
from src.evaluation import qa_metrics


def load(name):
    return json.loads((RESULTS / (name + '.json')).read_text(encoding='utf8'))


def trace(row):
    return load('traces/' + row['trace_id'])


def test_regression_predictions():
    manifest = load('experiment_manifest')
    archived = json.loads((OUTPUTS/'metrics/experiment_manifest.json').read_text())
    rows = load('qa_predictions')
    assert manifest['status'] == 'complete'
    assert manifest['question_ids'] == archived['question_ids']
    assert [r['question_id'] for r in rows] == manifest['question_ids'][:50]
    for row in rows:
        result = trace(row)
        assert row['prediction'] == result['answer_body']
        assert abs(qa_metrics(row['prediction'],row['references'])['f1']-row['f1']) < 1e-8
        assert result['abstained'] or result['citation_validation']['valid']
        check_quotes(result)


def check_quotes(result):
    chunks = {h['chunk_id']:h for h in result['context']}
    for h in result['sources'].values():
        original = chunks[h['chunk_id']]
        assert h['paper_id']==original['paper_id']
        assert all(q in original['text'] for q in h['quotes'])


def test_actual_recovery_and_scope():
    dev = load('development')
    assert all(on['correct'] for off,on in dev['pairs'])
    assert any(off['gap'] and on['correct'] and on['calls']==2 for off,on in dev['pairs'])
    for off,on in dev['pairs']:
        first,second = trace(off),trace(on)
        assert first['trace'][1]==second['trace'][1]
        assert first['verification_enabled'] and second['verification_enabled']
        check_quotes(second)
    assert len(dev['summaries'])==2
    for summary in dev['summaries']:
        result = trace(summary)
        check_quotes(result)
        assert {s['section'] for s in result['sources'].values()}=={summary['section']}


def test_comparison_table():
    cases = load('comparison_results')['cases']
    assert len(cases)==3
    for case in cases:
        result = trace(case)
        check_quotes(result)
        assert result['comparison_evidence']==case['comparison_evidence']
        for row in case['comparison_evidence']:
            if row['citation']:
                hit = result['sources'][row['citation'][1:-1]]
                assert row['paper_id']==hit['paper_id']
                assert row['evidence_excerpt'] in hit['quotes']
    assert len({c['paper_id'] for c in cases[2]['comparison_evidence']})==3
    text = ' '.join(c['evidence_excerpt'] for c in cases[0]['comparison_evidence'])
    assert 'discourse' in text and 'BERT' in text and 'up to .52 F1-micro' in text

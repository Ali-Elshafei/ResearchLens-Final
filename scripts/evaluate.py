"""Seeded test experiments; per-example rows make aggregate claims auditable."""
import argparse
import json
import random
import time
import pandas as pd
import numpy as np
from src.config import RESULTS, ROOT, OUTPUTS, METHOD, TOP_K, THRESHOLD, DATA, SEED, EMBEDDING_MODEL, GENERATION_MODEL
from src.data_loader import load_split, references
from src.chunking import chunk_paper
from src.embeddings import get_encoder
from src.retrieval import ResearchIndex
from src.evaluation import gold_paragraphs, retrieval_metrics, qa_metrics
from src.agent_workflow import ResearchAgent


def run(sample_size=60, qa_size=50, ablation_size=12, split='test', resume=False, seed=SEED, exclude_manifest=None):
    if resume:
        raise ValueError('Resume disabled. Always run from scratch.')
    RESULTS.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    papers = load_split(split)
    candidates = [(p, q) for p in papers for q in p['qas']]
    excluded_ids = set()
    if exclude_manifest:
        with open(exclude_manifest, encoding='utf-8') as file:
            excluded_ids = set(json.load(file)['question_ids'])
        candidates = [(p,q) for p,q in candidates if q['question_id'] not in excluded_ids]
    sample = random.Random(seed).sample(candidates, min(sample_size, len(candidates)))
    manifest = {'seed': seed, 'split': split, 'retrieval_sample_size': len(sample),
                'citation_policy': 'Exact spans with IDs; semantic support requires review.',
                'prior_exposed_test_questions_excluded': len(excluded_ids),
                'excluded_question_manifest': str(exclude_manifest) if exclude_manifest else None,
                'qa_sample_size': min(qa_size, len(sample)), 'ablation_sample_size': min(ablation_size, len(sample)),
                'embedding_model': EMBEDDING_MODEL, 'generation_model': GENERATION_MODEL,
                'chunk_tokens': 220, 'overlap_tokens': 40, 'top_k': TOP_K, 'cosine_threshold': THRESHOLD,
                'qa_retrieval_method': METHOD, 'max_retries':1, 'spans_per_field':1,
                'selection_basis': 'Hybrid preselected for lexical and semantic coverage; validation reported separately.',
                'max_new_tokens': 40, 'sampling': False, 'training': 'No fine-tuning; pretrained models only.',
                'metric_status': 'Project-specific, not official QASPER scores.',
                'retrieval_unit': 'Unique original paragraphs touched by retrieved chunks; union of all annotators.',
                'mrr': 'Truncated to top 10 chunks.',
                'excluded_from_retrieval_metrics': [], 'question_ids': [q['question_id'] for p, q in sample]}
    rows, answers, ablations = [], [], []
    manifest['support_review'] = 'First five non-abstaining QA outputs in manifest order'
    manifest['revisions'] = {x['repository']:x['revision'] for x in json.loads((ROOT/'models/manifest.json').read_text())}
    prefix = '' if split == 'test' else f'{split}_'
    manifest_path = RESULTS/f'{prefix}experiment_manifest.json'
    if split == 'test':
        old = json.loads((OUTPUTS/'metrics/experiment_manifest.json').read_text())
        if manifest['question_ids'] != old['question_ids'] or excluded_ids.intersection(manifest['question_ids']):
            raise ValueError('Regression IDs differ from archived seed 43.')
    manifest_path.write_text(json.dumps(dict(manifest,status='running'),indent=2))
    tokenizer = get_encoder().tokenizer
    for number, (paper, qa) in enumerate(sample):
        print(f"{split} {number+1}/{len(sample)} {paper['id']} {qa['question']}", flush=True)
        chunks = chunk_paper(paper, tokenizer)
        index = ResearchIndex(chunks)
        gold = gold_paragraphs(paper, qa)
        if gold['paragraph_ids']:
            for method in ['tfidf', 'bm25', 'dense', 'hybrid']:
                hits = index.search(qa['question'], method, top_k=10, paper_id=paper['id'])
                rows.append({'paper_id': paper['id'], 'question_id': qa['question_id'], 'method': method,
                             'gold_paragraphs': len(gold['paragraph_ids']), 'unmatched_annotations': len(gold['unmatched']),
                             **retrieval_metrics(hits, gold['paragraph_ids'])})
        else:
            manifest['excluded_from_retrieval_metrics'].append({'question_id': qa['question_id'],
                  'annotated_count': gold['annotated_count'], 'float_count': gold['float_count'],
                  'reason': 'No gold evidence maps exactly to available textual paragraphs.'})
        if number < qa_size:
            agent = ResearchAgent(index)
            result = agent.run(qa['question'], [paper['id']], task='qa', method=METHOD)
            prediction = 'unanswerable' if result['abstained'] else result.get('answer_body',result['answer'])
            metrics = qa_metrics(prediction, references(qa))
            answers.append({'paper_id': paper['id'], 'question_id': qa['question_id'], 'question': qa['question'],
                            'references': references(qa), 'prediction': prediction, 'raw_answer': result['raw_answer'],
                            'type':result['answer_type'], 'error':result['generation_error'], 'cited':bool(result['citation_validation']['cited_ids']),
                            'fallback': result['fallback'], 'abstained': result['abstained'],
                            'citation_mode': result.get('citation_mode','abstention'),
                            'citation_valid': result['citation_validation']['valid'], 'trace_id': result['trace_id'], **metrics})
            if number < ablation_size:
                for enabled in [True, False]:
                    outcome = result if enabled else agent.run(qa['question'], [paper['id']], task='qa', method=METHOD, verify=False)
                    pred = 'unanswerable' if outcome['abstained'] else outcome.get('answer_body',outcome['answer'])
                    f1 = qa_metrics(pred, references(qa))['f1']
                    cited = outcome['citation_validation']['cited_ids']
                    cited_sources = [outcome['sources'][c] for c in cited]
                    # This measures gold-evidence alignment, NOT semantic claim support.
                    aligned = [bool(set(c['paragraph_ids']) & gold['paragraph_ids']) for c in cited_sources]
                    ablations.append({'question_id': qa['question_id'], 'verification': enabled, 'answer_f1': f1,
                        'task_success': f1 >= 0.5 and outcome['citation_validation']['valid'] and not outcome['fallback'],
                        'citation_identifier_valid': outcome['citation_validation']['valid'],
                        'cited_source_gold_alignment': float(np.mean(aligned)) if aligned else None,
                        'evidence_verification_success': all(c['found'] for c in outcome['coverage']),
                        'completed_multistep': outcome['trace'][-1]['state'] == 'validate_citations',
                        'retry_count': outcome['retry_count'], 'trace_id': outcome['trace_id']})
    dest = RESULTS
    retrieval = pd.DataFrame(rows)
    retrieval.to_csv(dest/f'{prefix}retrieval_per_question.csv', index=False)
    if len(retrieval):
        numeric = ['recall_at_5', 'recall_at_10', 'mrr_at_10', 'evidence_precision', 'evidence_recall', 'evidence_f1']
        summary = retrieval.groupby('method')[numeric].mean().round(6)
        summary['n_questions'] = retrieval.groupby('method').size()
        summary.to_csv(dest/f'{prefix}retrieval_summary.csv')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.style.use('seaborn-v0_8-whitegrid')
        ax = summary[['recall_at_5', 'recall_at_10', 'mrr_at_10']].plot.bar(figsize=(9, 4), color=['#2563eb', '#0891b2', '#14b8a6'])
        ax.set_ylim(0, 1)
        ax.set_ylabel('Score (0–1)')
        ax.set_title(f'QASPER {split}: paragraph coverage and rank (n={len(retrieval)//4})')
        plt.xticks(rotation=0)
        plt.tight_layout()
        for container, hatch in zip(ax.containers, ['', '//', 'xx']):
            for bar in container:
                bar.set_hatch(hatch)
                bar.set_edgecolor('black')
        plt.savefig(RESULTS/f'{prefix}retrieval_comparison.png', dpi=180)
        plt.close()
    if answers:
        pd.DataFrame(answers).to_json(dest/f'{prefix}qa_predictions.json', orient='records', indent=2)
        qa_summary = pd.DataFrame(answers)[['exact_match','precision','recall','f1','fallback','abstained' ]].mean().to_dict()
        claims = [a for a in answers if not a['abstained']]
        cited = [a for a in claims if a['cited']]
        qa_summary.update(types=pd.Series([a['type'] for a in answers]).value_counts().to_dict(),
                          substantive_em=sum(int(a['exact_match']) for a in claims),
                          generation_errors=sum(bool(a['error']) for a in answers),
                          factual_outputs=len(claims), cited_outputs=len(cited),
                          valid_id_outputs=sum(a['citation_valid'] for a in cited))
        qa_summary['n_questions'] = len(answers)
        (dest/f'{prefix}qa_summary.json').write_text(json.dumps(qa_summary, indent=2))
    if ablations:
        frame = pd.DataFrame(ablations)
        frame.to_csv(dest/f'{prefix}agent_ablation_per_question.csv', index=False)
        frame.groupby('verification').mean(numeric_only=True).to_csv(dest/f'{prefix}agent_ablation_summary.csv')
    manifest['status'] = 'complete'
    manifest['runtime_seconds'] = time.perf_counter()-started
    manifest['retrieval_evaluable_questions'] = len(rows)//4
    (dest/f'{prefix}experiment_manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample-size', type=int, default=60)
    parser.add_argument('--qa-size', type=int, default=50)
    parser.add_argument('--ablation-size', type=int, default=12)
    parser.add_argument('--split', choices=['train','validation','test'], default='test')
    parser.add_argument('--resume', action='store_true', help='Unsupported: fresh runs only.')
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--exclude-manifest', help='Exclude previously inspected test IDs recorded in this manifest.')
    args = parser.parse_args()
    print(json.dumps(run(args.sample_size,args.qa_size,args.ablation_size,args.split,args.resume,args.seed,args.exclude_manifest), indent=2))

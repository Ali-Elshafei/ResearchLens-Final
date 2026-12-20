"""Separate developer-curated comparison checks, never reported as QASPER scores."""
import json
from src.config import RESULTS, METHOD, DATA
from src.data_loader import load_split
from src.chunking import chunk_paper
from src.embeddings import get_encoder
from src.retrieval import ResearchIndex
from src.agent_workflow import ResearchAgent

CASES = [
    {'id':'language_and_method', 'paper_ids':['1909.00694','2003.07723'],
     'question':'Compare the methodologies and the languages of the data in these papers. Do their results establish a common winner?',
     'expected_concepts':[['Japanese'],['German'],['English'],['BERT'],['discourse']]},
    {'id':'poetry_vs_clinical', 'paper_ids':['2003.07723','1908.06606'],
     'question':'Compare the application domains and datasets: poetry emotion analysis versus clinical text structuring. Explain why scores across these different tasks should not be directly ranked.',
     'expected_concepts':[['poetry','poetic'],['clinical','pathology'],['Chinese'],['German'],['English']]},
    {'id':'three_paper_scope', 'paper_ids':['1909.00694','2003.07723','1908.06606'],
     'question':'Compare these three papers by methodology, dataset, model, metrics and reported results. Mark missing information and avoid ranking unlike tasks.',
     'expected_concepts':[['Japanese'],['poetry','poetic'],['clinical','pathology'],['BERT']]},
]


def main():
    papers = {p['id']:p for p in load_split('train')}
    curated = []
    outputs = []
    for case in CASES:
        selected = [papers[pid] for pid in case['paper_ids']]
        # These abstracts were inspected in the supplied original data to check the rubric facts.
        curated.append({**case, 'gold_sources':[{'paper_id':p['id'],'title':p['title'],'section':'Abstract',
                            'source_text':p['abstract']} for p in selected],
                        'review_status':'Source facts checked by implementation assistant; not an independent human study.'})
        index = ResearchIndex([c for p in selected for c in chunk_paper(p,get_encoder().tokenizer)])
        result = ResearchAgent(index).run(case['question'],case['paper_ids'],task='compare',method=METHOD)
        # Source-excerpt coverage is also shown, separately from generated answer coverage.
        answer = result['raw_answer'].lower()
        fact_hits = [any(t.lower() in answer for t in alternatives) for alternatives in case['expected_concepts']]
        outputs.append({'case_id':case['id'], 'question':case['question'], 'raw_answer':result['raw_answer'], 'contrast':result['contrast'],
                        'comparison_evidence':result.get('comparison_evidence',[]), 'trace_id':result['trace_id'],
                        'concept_coverage':sum(fact_hits)/len(fact_hits), 'concept_hits':fact_hits,
                        'citation_identifier_valid':result['citation_validation']['valid'],
                        'paper_source_coverage':len({h['paper_id'] for h in result['sources'].values()})/len(selected),
                        'field_retrieval_coverage':sum(c['found'] for c in result['coverage'])/len(result['coverage'])})
        print(case['id'], outputs[-1]['concept_coverage'], flush=True)
    (DATA/'samples/comparison_cases.json').write_text(json.dumps(curated,indent=2,ensure_ascii=False),encoding='utf-8')
    summary = {'n_cases':len(outputs), 'mean_concept_coverage':sum(c['concept_coverage'] for c in outputs)/len(outputs),
               'generation_max_new_tokens':100, 'retrieval_method':METHOD,
               'citation_identifier_valid_rate':sum(c['citation_identifier_valid'] for c in outputs)/len(outputs),
               'mean_paper_source_coverage':sum(c['paper_source_coverage'] for c in outputs)/len(outputs),
               'limitations':'Developer-curated training-paper cases; keyword coverage and source presence are proxies, not human correctness judgments.'}
    (RESULTS/'comparison_results.json').write_text(json.dumps({'summary':summary,'cases':outputs},indent=2,ensure_ascii=False),encoding='utf-8')


if __name__ == '__main__': main()

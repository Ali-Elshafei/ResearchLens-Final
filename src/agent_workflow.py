"""An explicit, bounded tool-using state machine; every decision is traceable."""
import json
import re
import time
import uuid
from datetime import datetime, timezone
from .config import RESULTS, METHOD, TOP_K, THRESHOLD
from .evidence_verifier import verify_evidence
from .rag_pipeline import generate_answer

COMPARISON_FIELDS = {
    'methodology': 'What methodology and model architecture are proposed?',
    'dataset': 'Which datasets and corpora are used in the experiments?',
    'model': 'Which neural model or language model is used?',
    'metrics': 'Which evaluation metrics are used to evaluate the model?',
    'reported_results': 'What numerical experimental results and scores are reported?',
}


def make_plan(question: str, paper_ids: list[str], task: str = 'auto', section: str | None = None) -> dict:
    if not question.strip():
        raise ValueError('Enter a question.')
    if not 1 <= len(paper_ids) <= 3 or len(set(paper_ids)) != len(paper_ids):
        raise ValueError('Select between one and three distinct papers.')
    if task == 'auto':
        task = ('compare' if len(paper_ids) > 1 else 'summary' if any(w in question.lower() for w in ['summarize', 'summarise', 'summary']) else 'qa')
    if task not in {'qa', 'summary', 'compare'}:
        raise ValueError('Unknown task.')
    if task == 'compare' and len(paper_ids) < 2:
        raise ValueError('Comparison requires two or three papers.')
    cues = {'methodology':r'\b(method\w*|approach\w*|architecture)\b',
            'dataset':r'\b(datasets?|corpus|corpora)\b', 'model':r'\bmodels?\b',
            'metrics':r'\bmetrics?\b', 'reported_results':r'\b(results?|scores?|performance|f-?1|accuracy)\b',
            'language':r'\blanguages?\b(?! model| processing)', 'application_domain':r'\bdomains?\b'}
    prompts = {**COMPARISON_FIELDS, 'language':'languages of data corpus experiments',
               'application_domain':'application domain research task'}
    fields = [k for k,v in cues.items() if re.search(v, question.lower())]
    if task == 'summary' and (not section or len(paper_ids)!=1):
        raise ValueError('Select one section or page.')
    jobs = []
    for paper_id in paper_ids:
        if task == 'compare':
            dimensions = {k:prompts[k] for k in fields or COMPARISON_FIELDS}
        elif task == 'summary':
            dimensions = {'summary':question}
        else:
            dimensions = {k:question for k in fields or ['question']}
        for dimension, query in dimensions.items():
            jobs.append({'paper_id': paper_id, 'dimension': dimension, 'query': query, 'section': section})
    return {'task': task, 'question': question, 'jobs': jobs,
            'steps': ['plan', 'retrieve', 'verify', 'retry_if_missing', 'synthesize', 'validate_citations'],
            'planner_type': 'deterministic task router with evidence-dependent tool decisions'}


class ResearchAgent:
    def __init__(self, index, generator=None, top_k: int = TOP_K, threshold: float = THRESHOLD, max_retries: int = 1):
        if max_retries not in {0, 1}:
            raise ValueError('This bounded agent permits zero or one retry per subtask.')
        self.index, self.generator = index, generator
        self.top_k, self.threshold, self.max_retries = top_k, threshold, max_retries

    def run(self, question: str, paper_ids: list[str], task: str = 'auto', method: str = METHOD,
            section: str | None = None, verify: bool = True, save_trace: bool = True) -> dict:
        started = time.perf_counter()
        plan = make_plan(question, paper_ids, task, section)
        trace = [{'state': 'plan', 'tool': 'planner', 'input': question, 'output': plan}]
        evidence, coverage, field_hits = [], [], []
        retry_count = 0
        context = {}
        for job in plan['jobs']:
            field = job['dimension']
            for attempt in range(1 + self.max_retries):
                k = self.top_k * (1 + attempt)
                query = job['query']
                if attempt and field in COMPARISON_FIELDS:
                    query = question + ' ' + COMPARISON_FIELDS[field]
                if attempt and field == 'question':
                    query = 'Define ' + re.sub(r'^(what is|define) ', '', question, flags=re.I)
                inputs = dict(include_abstract=field in ('language','reported_results','methodology','application_domain','dataset'), query=query, method=method, top_k=k, paper_id=job['paper_id'], section=section)
                hits = [h for h in self.index.search(**inputs) if h['paper_id']==job['paper_id']
                        and (not section or h['section']==section)]
                context.update({h['chunk_id']:h for h in hits})
                retry_count += attempt
                trace.append(dict(state='retry' if attempt else 'retrieve', tool='research_retrieval',
                                  input=inputs, output=[h['chunk_id'] for h in hits]))
                check = verify_evidence(job['query'], hits, self.threshold, field, verify)
                selected = check.pop('accepted')[:3 if field=='summary' else 1]
                trace.append(dict(state='verify', tool='evidence_verification', input=job,
                                  output={**check,'selected':[h['text'] for h in selected]}))
                if selected or not verify:
                    break
            evidence.extend(selected)
            field_hits.append({**job, 'hit':selected[0] if selected else None})
            coverage.append(dict(paper_id=job['paper_id'],dimension=field,found=bool(selected)))
        mode = 'extract' if plan['task']=='qa' and len(coverage)>1 else plan['task']
        result = generate_answer(question, evidence, self.generator, mode)
        result.update(context=list(context.values()), search_calls=len(coverage)+retry_count,
                      spans=len(evidence), stop='complete' if all(x['found'] for x in coverage) else 'budget exhausted')
        if plan['task'] == 'compare':
            labels = {hit['chunk_id']: label for label, hit in result['sources'].items()}
            result['comparison_evidence'] = [{
                'paper_id': item['paper_id'], 'dimension': item['dimension'],
                'evidence_excerpt': item['hit']['text'] if item['hit'] else 'Not found in the selected text.',
                'citation': f"[{labels[item['hit']['chunk_id']]}]" if item['hit'] else '',
                'section': item['hit']['section'] if item['hit'] else None,
            } for item in field_hits]
            result['contrast'] = 'No shared field found.'
            for dimension in dict.fromkeys(x['dimension'] for x in field_hits):
                pair = [x['hit'] for x in field_hits if x['dimension']==dimension and x['hit']]
                if len(pair)>=2 and pair[0]['text'] != pair[1]['text']:
                    result['contrast'] = 'Extractive contrast (' + dimension + '): ' + ' versus '.join(
                        f"{h['paper_id']} [{labels[h['chunk_id']]}] {h['text']}" for h in pair)
                    break
        missing = [f"{x['paper_id']} / {x['dimension']}" for x in coverage if not x['found']]
        if missing and not result['abstained']:
            result['answer'] += '\n\nEvidence not found for: ' + '; '.join(missing) + '.'
        trace.append({'state': 'synthesize', 'tool': 'answer_generation', 'input': {'chunk_ids': [h['chunk_id'] for h in evidence]},
                      'output': {'raw_answer': result['raw_answer'], 'fallback': result['fallback'],
                                 'citation_mode': result.get('citation_mode','abstention')}})
        trace.append({'state': 'validate_citations', 'tool': 'citation_validator', 'output': result['citation_validation']})
        result.update(plan=plan, trace=trace, coverage=coverage, retry_count=retry_count,
                      elapsed_seconds=round(time.perf_counter()-started, 3), verification_enabled=verify,
                      trace_id=uuid.uuid4().hex[:12], timestamp_utc=datetime.now(timezone.utc).isoformat())
        if save_trace:
            path = RESULTS / 'traces' / f"{result['trace_id']}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
            result['trace_file'] = str(path)
        return result

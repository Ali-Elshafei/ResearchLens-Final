"""Paired training checks, real search with the same generator and verifier."""
import json
from src.config import RESULTS, ROOT, METHOD
from src.agent_workflow import ResearchAgent
from src.chunking import chunk_paper
from src.data_loader import load_split
from src.preprocessing import extract_pdf
from src.embeddings import get_encoder
from src.retrieval import ResearchIndex

CASES = [
    (0,'Which human language is studied?', ['Japanese']),
    (0,'What language is used in the data?', ['Japanese']),
    (0,'What is the seed lexicon?', ['positive and negative predicates']),
    (0,'Define the seed lexicon.', ['positive and negative predicates']),
    (1,'What F1 result is reported on the German subset?', ['up to .52 F1-micro','German subset']),
    (1,'Which F1 score did they report for the German subset?', ['up to .52 F1-micro','German subset']),
    (0,'What is the telescope mirror diameter?', []),
    (2,'What is the title of the telescope catalogue?', []),
]


def main():
    papers = load_split('train')[:3]
    pdf = extract_pdf((ROOT/'data/samples/ResearchLens_Example.pdf').read_bytes())
    tokenizer = get_encoder().tokenizer
    indices = [ResearchIndex(chunk_paper(p,tokenizer)) for p in papers+[pdf]]
    pairs = []
    for i, question, expected in CASES:
        pair = []
        for retries in (0,1):
            r = ResearchAgent(indices[i],max_retries=retries).run(question,[papers[i]['id']],method=METHOD)
            ok = (all(term.lower() in r['answer_body'].lower() for term in expected)
                  and r['citation_validation']['valid']) if expected else r['abstained']
            pair.append(dict(question=question, retries_allowed=retries, calls=r['search_calls'],
                             answer=r['answer'], raw=r['raw_answer'], type=r['answer_type'],
                             trace_id=r['trace_id'], correct=ok, gap=bool(expected and r['abstained']),
                             incorrect=not ok and not r['abstained']))
        assert pair[0]['calls']==1
        print(question, pair[1],flush=True)
        pairs.append(pair)
    summaries = []
    for index,paper,section in [(indices[0],papers[0],'Abstract'),(indices[-1],pdf,'Page 1')]:
        result = ResearchAgent(index).run('Summarize '+section,[paper['id']],task='summary',section=section)
        chunks = {h['chunk_id']:h for h in index.chunks}
        sources = result['sources']
        faithful = bool(sources) and all(h['section']==section and all(
            q in chunks[h['chunk_id']]['text'] for q in h['quotes']) for h in sources.values())
        summaries.append(dict(section=section,answer=result['answer'],trace_id=result['trace_id'],faithful=faithful))
    totals = [{key:sum(pair[i][key] for pair in pairs) for key in ('calls','correct','incorrect','gap')} for i in (0,1)]
    report = dict(pairs=pairs, summaries=summaries, off_on=totals,
                  recovered=sum(a['gap'] and b['correct'] for a,b in pairs))
    (RESULTS/'development.json').write_text(json.dumps(report,indent=2))
    print(totals,summaries)
    assert all(s['faithful'] for s in summaries)
    assert all(b['correct'] for a,b in pairs)


if __name__ == '__main__':
    main()

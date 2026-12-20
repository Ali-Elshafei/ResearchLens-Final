"""Development-only citation-format check on train/validation papers."""
import json
from src.config import OUTPUTS
from src.data_loader import load_split
from src.chunking import chunk_paper
from src.embeddings import get_encoder
from src.retrieval import ResearchIndex
from src.agent_workflow import ResearchAgent


def main():
    rows = []
    for split, count in [('train',1),('validation',3)]:
        paper = load_split(split)[0]
        index = ResearchIndex(chunk_paper(paper,get_encoder().tokenizer))
        for qa in paper['qas'][:count]:
            result = ResearchAgent(index).run(qa['question'],[paper['id']])
            row = {'split':split,'paper_id':paper['id'],'question':qa['question'],
                   'raw_answer':result['raw_answer'],'fallback':result['fallback'],'abstained':result['abstained'],
                   'raw_citation_validation':result.get('raw_citation_validation'), 'trace_id':result['trace_id']}
            rows.append(row)
            print(json.dumps(row,ensure_ascii=False),flush=True)
    (OUTPUTS/'revision/generation_development_checks.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')


if __name__ == '__main__': main()

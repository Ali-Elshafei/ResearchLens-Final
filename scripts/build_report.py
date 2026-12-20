"""Write the results report from measured artifacts, never hardcoded scores."""
import json
from src.config import ROOT, OUTPUTS, RESULTS
import pandas as pd
from src.artifacts import read_log


def table(frame):
    frame = frame.fillna('N/A')
    headers = [str(c) for c in frame.columns]
    rows = ['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']
    for row in frame.itertuples(index=False, name=None):
        rows.append('| '+' | '.join(str(x).replace('|','/') for x in row)+' |')
    return '\n'.join(rows)


def main():
    from src.evaluation import score_cells
    def saved(name):
        return json.loads((RESULTS/(name+'.json')).read_text(encoding='utf8'))

    run = saved('experiment_manifest')
    assert run['status']=='complete'
    qa = saved('qa_summary')
    comparisons = saved('comparison_results')
    dev = saved('development')
    cells = score_cells(comparisons['cases'],saved('cell_review'),lambda key:saved('traces/'+key))
    (RESULTS/'cell_summary.json').write_text(json.dumps(cells,indent=2))
    measurements = []
    for label,metrics in [('Archived dense',json.loads((OUTPUTS/'metrics/qa_summary.json').read_text())),
                          ('Revised hybrid',qa)]:
        measurements.append(dict(system=label,n=metrics['n_questions'],EM=metrics['exact_match'],
                                 F1=round(metrics['f1'],4),abstention=metrics['abstained']))
    report = f"""# ResearchLens results

Seed {run['seed']} regression sample. Same ordered IDs as the archived run.
The combined changes cannot isolate a retrieval effect.

{table(pd.DataFrame(measurements))}

{qa['types']}. Substantive exact matches {qa['substantive_em']}. Generator errors {qa['generation_errors']}.
Known IDs on {qa['valid_id_outputs']} of {qa['cited_outputs']} cited outputs. Citations on {qa['cited_outputs']} of {qa['factual_outputs']} non-abstentions.
There is no citation credit for silence. See the [claim review](../outputs/revision/review.md).

## Retrieval

{run['retrieval_evaluable_questions']} of {run['retrieval_sample_size']} with mapped paragraphs. Any paragraph touch counts. Evidence sets use the first five chunks.

{table(pd.read_csv(RESULTS/'retrieval_summary.csv').round(4))}

## Verification and retry

{table(pd.read_csv(RESULTS/'agent_ablation_summary.csv').round(4))}

Verification changes both filtering and retry eligibility. Task success retains the historical proxy of F1 at least 0.5 with valid IDs and no fallback.
Fields recovered on training examples = {dev['recovered']}. Correct includes intended refusals.

{table(pd.DataFrame([dict(retry=mode,**row) for mode,row in zip(['off','on'],dev['off_on'])]))}

## Developer checks

{table(pd.DataFrame([cells]))}

Only direct responses count as fully correct. Partial answers lack scope or specificity.
Wrong field means a real quote answered a different question. Unsupported counts absent quote text.
[Cell decisions](../outputs/revision/cell_review.json) are assistant assessments, pending independent review.
Raw comparison keyword coverage averaged {comparisons['summary']['mean_concept_coverage']:.3f} over three cases.
Copying paper titles or question terms can inflate this diagnostic. No raw comparison prose is delivered.
Exact source and scope checks passed on {sum(x['faithful'] for x in dev['summaries'])}/{len(dev['summaries'])} summaries.
"""
    (ROOT/'reports/RESULTS.md').write_text(report,encoding='utf8')


if __name__ == '__main__':
    main()

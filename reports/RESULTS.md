# ResearchLens results

Seed 43 regression sample. Same ordered IDs as the archived run.
The combined changes cannot isolate a retrieval effect.

| system | n | EM | F1 | abstention |
| --- | --- | --- | --- | --- |
| Archived dense | 50 | 0.06 | 0.1334 | 0.36 |
| Revised hybrid | 50 | 0.04 | 0.1111 | 0.24 |

{'Extractive answer': 26, 'Generated answer': 12, 'Abstention': 12}. Substantive exact matches 0. Generator errors 0.
Known IDs on 38 of 38 cited outputs. Citations on 38 of 38 non-abstentions.
There is no citation credit for silence. See the [claim review](../outputs/revision/review.md).

## Retrieval

58 of 60 with mapped paragraphs. Any paragraph touch counts. Evidence sets use the first five chunks.

| method | recall_at_5 | recall_at_10 | mrr_at_10 | evidence_precision | evidence_recall | evidence_f1 | n_questions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 0.4511 | 0.6632 | 0.3381 | 0.0887 | 0.4511 | 0.1442 | 58 |
| dense | 0.5204 | 0.6966 | 0.4311 | 0.1181 | 0.5204 | 0.187 | 58 |
| hybrid | 0.6236 | 0.7747 | 0.4861 | 0.1243 | 0.6236 | 0.1997 | 58 |
| tfidf | 0.4379 | 0.6632 | 0.3286 | 0.093 | 0.4379 | 0.1491 | 58 |

## Verification and retry

| verification | answer_f1 | task_success | citation_identifier_valid | cited_source_gold_alignment | evidence_verification_success | completed_multistep | retry_count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| False | 0.0687 | 0.0833 | 1.0 | 0.0833 | 1.0 | 1.0 | 0.0 |
| True | 0.03 | 0.0 | 1.0 | 0.1667 | 1.0 | 1.0 | 0.1667 |

Verification changes both filtering and retry eligibility. Task success retains the historical proxy of F1 at least 0.5 with valid IDs and no fallback.
Fields recovered on training examples = 1. Correct includes intended refusals.

| retry | calls | correct | incorrect | gap |
| --- | --- | --- | --- | --- |
| off | 8 | 7 | 0 | 1 |
| on | 11 | 8 | 0 | 0 |

## Developer checks

| total | cited | swapped | unsupported | direct | gap | partial | wrong field |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 27 | 21 | 0 | 0 | 13 | 6 | 5 | 3 |

Only direct responses count as fully correct. Partial answers lack scope or specificity.
Wrong field means a real quote answered a different question. Unsupported counts absent quote text.
[Cell decisions](../outputs/revision/cell_review.json) are assistant assessments, pending independent review.
Raw comparison keyword coverage averaged 0.700 over three cases.
Copying paper titles or question terms can inflate this diagnostic. No raw comparison prose is delivered.
Exact source and scope checks passed on 2/2 summaries.

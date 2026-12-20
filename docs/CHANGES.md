# What changed

ResearchLens now shows the sentence behind a claim, retries a missing field once and preserves good comparison cells when another field fails. It recovered a real definition and corrected the three headline training examples. **General QA got worse on the inspected regression set.** A valid source can still be irrelevant. Present the working examples alongside the errors.

This release is based on [ResearchLens-NLP at 3776074](https://github.com/ZiyadAzzaz/ResearchLens-NLP/tree/377607484b17aaab072e9587dd103e9dd268fa51). Baseline summaries and manifests are in outputs/metrics. Current rows and traces are in [outputs/revision](../outputs/revision/). Private materials and historical development files stay outside this release.

## Before and after

| Measure | Archived | Revised |
|---|---:|---:|
| Seed 43, 58/60 mapped, hybrid Recall@5 / @10 | .6236 / .7747 | .6236 / .7747 |
| Hybrid MRR@10 / evidence F1 | .4861 / .1997 | .4861 / .1997 |
| QA method / delivered F1, 50 | dense / .1334 | hybrid / .1111 |
| Exact matches / substantive | 3 / 0 | 2 / 0 |
| Abstentions / extracts / accepted model citations | 18 / 0 / 0 | 12 / 26 / 12 |
| Raw comparison concept coverage, 3 training cases | 0 | .700 |
| Verification off / on F1, paired 12 | .1564 / .1564 | .0687 / .0300 |

All 60 IDs match in order and exclude the earlier 60 seed-42 IDs. The two exclusions have no exact textual evidence mapping. Any touch of a gold paragraph counts. Evidence precision, recall and F1 use unique paragraphs at five. MRR uses the first relevant rank within ten. [Full results](../reports/RESULTS.md) include all baselines. The plain retrieval benchmark uses unmodified search without the agent’s overview reservation. Comparisons across releases combine settings and code changes. The regression questions were already inspected. There is no independent test claim.

## Change log and residual risks

- **Setup and portability.** Missing output parents blocked preparation before indexing. scripts/prepare.py creates them, checks pinned files from models/manifest.json and reuses existing downloads. scripts/download_models.py delegates to that implementation. scripts/setup.ps1 and environment.ps1 use a relative Python 3.11 environment. Preparation started with no processed directory and created three splits. Repeated preparation verified both snapshots. Windows pytest file-descriptor capture caused a FAISS DLL initialization failure. pytest.ini uses Python stream capture, verified with 33 core tests. Pinning does not remove the need for an initial download.
- **Search and decisions.** Inconsistent defaults and generic verification hid gaps. src/config.py, retrieval.py, evidence_verifier.py and agent_workflow.py share hybrid, five candidates and cosine .25 or 50% lexical overlap. Lexical methods skip cosine. For certain fields a ranked abstract can occupy one candidate and a field cue there can qualify it. Summary scope replaces similarity. A missed field gets at most ten candidates on retry at default settings, retaining filters. Dense beat hybrid .515 to .385 on validation Recall@5 (10/12). Hybrid was fixed for demonstration of lexical plus semantic ranks before regression. Field rules and language suffixes remain heuristic.
- **QA and evidence.** src/rag_pipeline.py prompts local Qwen with selected text, an unrelated format example and a 40-token limit. Single-field generation must match a labeled substring. For numbers or sensitive qualifiers the full sentence is retained. Uncited drafts no longer receive all context IDs. A first development run returned a lexicon use and a .42 result under different conditions. A definition check, overview candidate and subset condition produced positive and negative predicates, Japanese data and up to .52 F1-micro. The latter is distinct from .70 annotation agreement. [Paired traces](../outputs/revision/development.json) include paraphrases and refusals. Three extra searches recovered one of six answerable fields, leaving zero gaps and zero wrong fields on these checks. Two unsupported queries stayed unanswered. These examples drove development. The separate verification ablation also changes retry eligibility. Its cited paragraph alignment increased from .0833 to .1667 while F1 fell.
- **Actual claims.** scripts/evaluate.py verifies sample order, refuses checkpoint reuse and writes status, rows and traces. Scoring uses only delivered bodies and the original normalization, with abstention mapped to unanswerable. No generator errors occurred. The old 100% identifier statistic included 32 context footers and 18 refusals. Now 38/38 non-abstentions cite known IDs, 12 refusals have no citation. In the fixed [five-answer audit](../outputs/revision/review.md), zero fully responded, one was ambiguous and four unsupported as answers. A retrieved statement can repeat a question category. Future changes should test answer types on fresh data.
- **Extraction and comparison.** app/streamlit_app.py labels answer types, clears stale results on selection/submission, separates retrieved context, displays precise locations and exposes per-paper field rows. scripts/evaluate_comparison.py keeps the three original cases. One optional 100-token draft per comparison is logged, never used as the table. Titles, prompt overlap and truncation limit raw keyword coverage as a diagnostic. src/evaluation.py and scripts/build_report.py bind the [assistant rubric](../outputs/revision/cell_review.json) to exact cells. Of 27 cells, 13 directly answer, five are partial, six missing and three wrong-field. No swapped sources or incorrect numerical values observed. All 21 populated cells quote their source. German is shown but English is omitted in the language cell. Both summary checks preserve source and scope (abstract and sample PDF page 1). They do not measure completeness. No whole-paper summary, OCR or automatic ranking claim.
- **Presentation and controls.** scripts/discussion.md and build_notebook.py replace the path-specific notebook with live examples, saved experiment tables and a source appendix. README and presentation guide replace the old handoff route. scripts/development.py, tests/test_core.py and test_release.py check content and trace identity. Browser tools check_web.py, check_live.py and browser_run.py use installed Edge. demo/record_demo.py and scripts/check_video.py use FFmpeg for a silent, condensed real-app recording and decoded frames. scripts/check_repository.py, verify_submission.py and package_submission.py distinguish revision artifacts from historical evidence. Team ownership is unchanged.

## Reproduce and verify

Windows x64, Python 3.11.18, Intel i7-1165G7, 15.7 GiB RAM, torch 2.16.0 CPU. Python and dependencies were installed using local uv after sandbox DNS failure. See [runtime details](../outputs/revision/environment.json), [pins](../models/manifest.json) and [README commands](../README.md#reproduce). In the prepared environment use the following for browser capture and release checks.

~~~text
python -m pip install -r requirements/dev.txt
python -m scripts.browser_run
python -m scripts.check_video
python -m scripts.check_repository --write-report
python -m scripts.verify_submission
python -m scripts.package_submission
~~~

The browser runner opens an isolated loopback server and closes it after capture. It requires Edge on Windows. The public demo and paired checks use an original two-page sample, so no private handout is needed. All 39 tests include real inference and saved-output checks. The agent evaluation and both summaries are developer checks, separate from regression QA.

The default ZIP includes the notebook, demo, source, dependency lists, attribution, executed HTML, audit and measured evidence. Run `python -m scripts.package_submission --include-models` for a larger bundle with pinned pretrained assets and QASPER. Both require a Python environment. The project has no fine-tuned weights.

Independent review, registration, individual contributions, attendance and university submission remain the team's responsibility.

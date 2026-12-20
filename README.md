# ResearchLens: An Agentic AI-Powered Research Paper Assistant for Evidence-Grounded Question Answering and Multi-Paper Comparison

ResearchLens searches scientific papers locally and shows the passages behind each answer. It accepts QASPER papers or text PDFs and supports single-field questions, section or page summaries and two- or three-paper comparisons.

[Executed notebook](ResearchLens_Final.ipynb) | [Captioned demo](demo/ResearchLens_Demo.webm) | [Quick start](#quick-start) | [Changes](docs/CHANGES.md) | [Presentation files](docs/PRESENTATION_FILES.md)

## Try the evidence trail

On the first QASPER paper, ask **What is the seed lexicon?** The first search misses the definition. A second search finds the sentence about positive and negative predicates. Expand **Agent execution** to see both queries. Then compare the first paper with PO-EMO by method, language and results.

![ResearchLens showing the answer, source sentence and paragraph location](outputs/figures/demo_frame_qa.png)

## Quick start

Use Windows x64 and Python 3.11 with the Windows launcher. Allow several GB for dependencies and caches, about 1.1 GB for pretrained assets plus QASPER and internet access for initial preparation. Tested on a 16 GB laptop using CPU inference. Close other model sessions before starting. From the root in PowerShell run

~~~powershell
.\scripts\setup.ps1
.\launch.ps1
~~~

Open [localhost](http://127.0.0.1:8501). For a prepared copy just launch. If PowerShell blocks local scripts, use the equivalent commands below from the root, one line at a time.

~~~powershell
py -3.11 -m venv .envs/run
$python = ".envs/run/Scripts/python.exe"
& $python -m pip install -r requirements.txt
& $python -m scripts.prepare
& $python -m scripts.serve
~~~

Use [the example PDF](data/samples/ResearchLens_Example.pdf) to try a page summary. For the [HTML reading copy](reports/ResearchLens_Final.html) or video, no Python setup is needed.

## What happens

Structured sections or PDF page blocks become normalized 220-WordPiece windows with 40 overlap. A Python planner searches by paper and field. BM25 and normalized MiniLM vectors in FAISS contribute ranks to hybrid retrieval. The selector checks candidate sentences and can widen once. Local Qwen drafts single-field answers. Failed citation or span checks lead to a labeled quote, or the agent abstains when no eligible sentence exists. Summaries and comparison cells are extractive. We never rank unlike experiments.

## Evidence

| Measure | Archived | Revised |
|---|---:|---:|
| Hybrid paragraph Recall@10, 58 mapped questions | 0.7747 | 0.7747 |
| Delivered QA token F1, 50 questions | 0.1334 | 0.1111 |
| Exact matches, all abstentions | 3/50 | 2/50 |
| QA with accepted generated citations | 0/50 | 12/50 |

**QA regressed** on the inspected seed-43 sample. Archived QA used dense search. Revised QA uses hybrid and a different answer policy. On eight separate training checks, retries recovered one missing field with three extra searches. Of 27 comparison cells, 13 fully answered their field. None of five audited QA responses fully answered the request despite identifiable sources. See [results](reports/RESULTS.md) and [claim review](outputs/revision/review.md). These are project metrics. No independent human assessment has been performed.

The selector can confuse mentions with answers. Summaries cover only a selected section or page. PDF reading order, scans, equations and table cells are unreliable. There is no OCR or fine-tuning.

## Reproduce

After setup, activate the environment with `.\.envs\run\Scripts\Activate.ps1`. From the root, run the following in order. The checkout already contains measured results. Preserve a copy before rerunning because evaluation replaces revision files. Reassess changed claims and cells before rebuilding reports.

~~~text
python -m scripts.prepare
python -m scripts.development
python -m scripts.evaluate --split validation --sample-size 12 --qa-size 0 --ablation-size 0 --seed 42
python -m scripts.evaluate_comparison
python -m scripts.evaluate --sample-size 60 --qa-size 50 --ablation-size 12 --seed 43 --exclude-manifest outputs/metrics/baseline_v1/experiment_manifest.json
python -m pytest tests/test_core.py -q
python -m pytest -q
python -m scripts.build_report
python -m scripts.build_notebook --execute
python -m scripts.check_repository
~~~

Browser and package verification commands are in [CHANGES](docs/CHANGES.md). The notebook reads saved experiments and executes selected examples. The full benchmark is separate.

## Project map and credits

- [src](src/) implements the pipeline. [app](app/) contains Streamlit. [scripts](scripts/) builds and measures it. [tests](tests/) covers components, real assets and release evidence.
- [outputs/revision](outputs/revision/) contains current rows, figures and traces. [outputs/metrics](outputs/metrics/) retains baseline summaries and sampling manifests. [reports](reports/) contains the reading copy and audits.
- QASPER v0.3 by Dasigi et al. ([data attribution](data/LICENSE-CC-BY-4.0.txt), CC BY 4.0). [Pinned model manifest](models/manifest.json) for sentence-transformers/all-MiniLM-L6-v2 and Qwen/Qwen2.5-0.5B-Instruct, Apache 2.0. Retain upstream licenses and paper attribution.
- Based on [ResearchLens-NLP at 3776074](https://github.com/ZiyadAzzaz/ResearchLens-NLP/tree/377607484b17aaab072e9587dd103e9dd268fa51). This standalone release retains the original team attribution and reports the revised measurements separately.
- The AAST NLP team includes Ziyad Azzaz, Ali Bassem and Abdelrahman Rowehil. Codex assisted with this revision and its checks. Actual student contributions, registration, attendance and submission remain for the team to document.

# ResearchLens discussion route

| Open in order | What to show | Likely question | Offline fallback |
|---|---|---|---|
| 1. [ResearchLens_Final.ipynb](../ResearchLens_Final.ipynb) | **2 · A first complete example**, **7 · Agent bonus**, **8 · Extraction, summary and comparison**, **9 · Evaluation**, **10 · Error analysis and conclusions** | Why can a valid citation still fail? Compare the corpus count with the missing corpus names. | [Executed HTML](../reports/ResearchLens_Final.html) |
| 2. [Streamlit](http://127.0.0.1:8501) | First paper, “What is the seed lexicon?” Expand Agent execution. Add PO-EMO, choose Compare papers, ask “Compare methods, language and results.” Open E1. | What did the agent choose? It checked each job, changed a failed definition query and doubled the pool once. | Saved before/after trace in §7 and table in §8 |
| 3. [ResearchLens_Demo.webm](../demo/ResearchLens_Demo.webm) | Play the condensed Edge capture with captions. Return to §9 for measured results. | Can we rank the scores? Only under matching task, data, split, metric and conditions. | [Capture frames](../demo/stills/) |

For deeper questions use **1 · Problem and scope**, **3 · Data and integrity**, **4 · Preprocessing and chunking**, **5 · Representation and search**, **6 · RAG and evidence** and **Optional · Complete implementation source appendix**.

**Before presenting.** In the first paper, ask "Which human language is studied?" and verify Japanese data in the abstract. In the comparison, point out that up to .52 F1-micro describes the German subset. The .70 value measures agreement. Upload the sample PDF and summarize Page 1. Ask about telescope diameter to show refusal. Say explicitly that token F1 fell from 0.1334 to 0.1111 across the 50 regression questions.

**Run.** From the root in PowerShell, use `.\scripts\setup.ps1` once, then `.\launch.ps1`. Use the saved notebook during live inference to conserve memory.

**Runtime.** Python 3.11, [requirements](../requirements.txt) with transitive dependencies. App imports Streamlit, pandas, PyMuPDF, NumPy, SciPy via scikit-learn, rank-bm25, faiss-cpu, sentence-transformers, transformers, torch, accelerate and safetensors. Preparation uses psutil. Keep [app](../app/), [src](../src/), [.streamlit](../.streamlit/), [scripts](../scripts/), [launch.ps1](../launch.ps1), [model manifest](../models/manifest.json), prepared `models/minilm/`, `models/qwen/` and `data/raw/qasper/qasper-train-v0.3.json`. Caches and indexes rebuild locally. For the notebook keep IPython, ipykernel, nbformat, nbclient, nbconvert, [revision outputs](../outputs/revision/) including traces, figure, summaries and review, and [old QA summary](../outputs/metrics/qa_summary.json) and [comparison baseline](../outputs/metrics/comparison_results.json). Evaluation uses all splits, matplotlib and the [original manifests](../outputs/metrics/).

**Include.** Package the project with notebook, HTML, video, code, tests, dependency lists, samples, [example PDF](../data/samples/ResearchLens_Example.pdf), reports, evaluation rows, traces, test log, licenses and checksums. The compact ZIP needs model and dataset downloads. The offline ZIP includes both. Neither includes the Python environment.

**Keep closed.** Environment, caches, raw data, old metrics, manifests and development tools. Keep [README](../README.md), [agent](../src/agent_workflow.py), [generation](../src/rag_pipeline.py), [retrieval](../src/retrieval.py) and [evaluation](../src/evaluation.py) ready for questions.

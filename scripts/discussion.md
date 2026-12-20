# ResearchLens: An Agentic AI-Powered Research Paper Assistant for Evidence-Grounded Question Answering and Multi-Paper Comparison

AAST · Natural Language Processing · September 2026
Ziyad Azzaz · Ali Bassem · Abdelrahman Rowehil

**Presentation route** · [1 Scope](#s1) → [2 Answer](#s2) → [7 Decision](#s7) → [8 Comparison](#s8) → [9 Results](#s9) → [10 Limits](#s10)
**Technical route** · [3 Data](#s3) · [4 Windows](#s4) · [5 Search](#s5) · [6 Generation](#s6) · [Source appendix](#source)

<a id="s1"></a>

## 1 · Problem and scope

When two papers both mention a score, how can a reader check what was measured? We help the reader locate claims and inspect their conditions. Start with one question, then follow it back to the paper. We cover English research text and selectable PDF pages. Scans require optical character recognition elsewhere. Equations, figures and table values may be missing.

```text
QASPER sections or PDF pages → normalized windows → lexical and dense indexes
                                                        ↓
user task → paper × field plan → ranked candidates → sentence check
                                   ↑ wider search once ↙     ↓
                                      gap or quote → Qwen for QA → citation gate
                                                    ↘ extractive rows or points
```

**Course evidence.** Sections 3–5 show preprocessing and representation in actual windows and ranks. Section 6 shows transformer inference and retrieval-augmented generation (RAG). Section 7 tests our own bounded control logic for the agent bonus. Section 8 demonstrates functionality. Section 9 measures performance. Section 10 asks each student to justify the choices. Registration, attendance and individual contributions require team confirmation.

Check capabilities from the current working directory. Run from the extracted root in a Python 3.11 kernel after following the README.

```python
from pathlib import Path
import sys, json, importlib.util, warnings
# This notebook does not use progress widgets.
warnings.filterwarnings("ignore", message="IProgress not found.*", module="tqdm.auto")
root = next((d for d in (Path.cwd(), *Path.cwd().parents) if (d/'src/config.py').is_file()), None)
assert root, 'Open the project folder first.'
sys.path.insert(0,str(root))
from src.config import RESULTS, DATA, MODELS, METHOD, TOP_K
missing = [m for m in 'torch transformers sentence_transformers faiss rank_bm25 sklearn pymupdf pandas accelerate'.split() if not importlib.util.find_spec(m)]
assert not missing, f'Install requirements.txt in this kernel. Missing {missing}'
assert all((root/m['path']/f['file']).is_file() for m in json.loads((MODELS/'manifest.json').read_text()) for f in m['files']), 'Run python -m scripts.prepare'
assert (DATA/'raw/qasper/qasper-train-v0.3.json').exists(), 'Run python -m scripts.prepare'
import pandas as pd
from IPython.display import display, Markdown, Image, HTML
from html import escape
from src.data_loader import load_split
from src.chunking import chunk_paper
from src.embeddings import get_encoder
from src.retrieval import ResearchIndex
from src.agent_workflow import ResearchAgent
def saved(name):
    return json.loads((RESULTS/(name+'.json')).read_text(encoding='utf8'))
print('Python', sys.version.split()[0], '· local assets found ·', METHOD, TOP_K)
```

This checks availability. Preparation separately verifies the pinned model hashes.

<a id="s2"></a>

## 2 · A first complete example

**Live.** Ask about the language of the data. Look for an experiment using that language. A topic in the title would be a misleading answer.

```python
papers = load_split('train')[:2]
p = papers[0]
tok = get_encoder().tokenizer
chunks = chunk_paper(p,tok)
index = ResearchIndex(chunks)
agent = ResearchAgent(index)
q = 'Which human language is studied?'
r = agent.run(q,[p['id']],method=METHOD,save_trace=False)
print(q, r['answer_type'], sep='\n')
h = r['sources']['E1']
assert 'Japanese data' in h['text'] and 'Japanese' in r['answer']
display(HTML(f"<p>{escape(r['answer'])} <a href='#quote'>Check E1</a></p><div id='quote'><b>{escape(p['title'])} · {escape(h['section'])}</b><p><mark>{escape(h['text'])}</mark></p></div>"))
print(h['chunk_id'],h['paragraph_ids'])
```

The experiment explicitly uses Japanese data. E1 is local to this answer. The chunk and paragraph IDs let us find the original wording again.

<a id="s3"></a>

## 3 · Data and integrity

QASPER pairs scientific papers with information-seeking questions and multiple human annotations. Inspect one record and the saved preparation audit. Free text, spans, yes/no and unanswerable labels have different scoring risks.

```python
qa = p['qas'][0]
ann = qa['answers'][0]['answer']
print(p['id'], p['full_text'][0]['section_name'], qa['question'], sep='\n')
print('Annotation keys', list(ann), 'Evidence sample', str(ann['evidence'])[:180])
audit = saved('dataset_audit')
display(pd.DataFrame(audit['splits']).T[['papers','questions','answers']])
print('Shared paper IDs',audit['paper_overlap'])
assert not any(audit['paper_overlap'].values())
```

**Optional · Why split by paper?** Two questions could otherwise share the same answer paragraph across splits. We iterate on training and validation examples. The index reads title, abstract, sections and captions. It never indexes annotations. References enter only after inference. A PDF has page blocks and no annotated questions.

<a id="s4"></a>

## 4 · Preprocessing and chunking

Unicode normalization and whitespace repair preserve negation, decimals and case. Lowercase lexical terms support matching. The encoder splits words into smaller WordPieces, so a word count cannot enforce its input limit.

```python
from src.preprocessing import normalize_text, tokenize
raw = 'BERT\n does  not improve F1=95.3% on microbenchmarks.'
print(repr(raw),normalize_text(raw),tokenize(raw),tok.tokenize(raw),sep='\n')
a,b = next((a,b) for a,b in zip(chunks,chunks[1:]) if a['section']==b['section'] and a['token_count']==220)
for c in (a,b):
    print(c['chunk_id'], c['token_count'], c['paragraph_ids'])
print(a['text'][-230:], b['text'][:230],sep='\n')
```

**Optional · Why 220?** The encoder budget is 256 tokens. A 220-token window leaves room for special tokens. A stride of 180 repeats 40 tokens to protect boundaries but creates duplicate hits. Sections never merge. A truncated sentence may still be lost.

<a id="s5"></a>

## 5 · Representation and search

Term frequency–inverse document frequency (TF-IDF) weights terms by local frequency and corpus rarity. BM25 also saturates repeated terms and corrects for length. Both can miss paraphrases. MiniLM uses transformer attention to represent words in context, then pools them into one vector. Unit normalization makes the inner product equal cosine similarity. FAISS searches those vectors exactly here.

```python
print('Sparse matrix and dense vectors',index.tfidf.shape,index.embeddings.shape)
rankings = {m:index.search(q,m,50) for m in ['tfidf','bm25','dense','hybrid']}
for m,hits in rankings.items():
    print(m,hits[0]['chunk_id'],hits[0]['text'][:75])
winner = rankings['hybrid'][0]
ranks = [i for m in ('bm25','dense') for i,x in enumerate(rankings[m],1)
         if x['chunk_id']==winner['chunk_id'] and (m=='dense' or x['score']>0)]
print('Contributing ranks',ranks,'→',sum(1/(60+i) for i in ranks),'stored',winner['score'])
```

**Optional · Why fuse ranks?** BM25 and cosine have different scales. Reciprocal rank fusion adds 1/(60 + rank) per contributing list. Positive lexical hits alone contribute from BM25. Agreement can outweigh first place in one list. Hybrid is our teaching default for exact terms and paraphrases. Section 9 checks its cost against dense retrieval.

<a id="s6"></a>

## 6 · RAG and evidence

The selector ranks source sentences using field cues, query words and retrieval rank. A candidate can pass by cosine ≥ 0.25 or at least half the content terms. Lexical searches use overlap alone. For overview fields we reserve one candidate for the abstract when ranked and allow a direct field cue there. The field check then rejects weak candidates such as captions. Summary scope replaces the similarity test.

Qwen2.5-0.5B-Instruct is a pretrained causal transformer. Attention reads earlier tokens and greedy decoding takes the most likely next token. No weights change. We ask for a short exact phrase with its label, using one selected span for single-field QA, up to 6,500 input tokens and 40 new tokens. Examine the raw response before the gate.

```python
print('Candidates',r['trace'][1]['output'])
print('Instruction: copy one short exact phrase and its source. Example: Paris [E1]')
print('Question',q,'\nEvidence [E1]',h['text'])
print('Raw',repr(r['raw_answer']),'\nDelivered',r['answer_type'],r['answer'])
print('ID check',r['citation_validation'])
dev = saved('development')
for pair in dev['pairs']:
    case = pair[1]
    if case['type']=='Extractive answer':
        print('Saved fallback',case['question'],repr(case['raw']),case['answer'],sep='\n')
        break
```

**Optional · Can the verifier prove truth?** No. It checks a single labeled substring and falls back to a sentence for risky conditions or numbers. Even a copied phrase can answer the wrong question. Without an eligible sentence we abstain. The original demo returned “Affective Events” despite the language evidence.

<a id="s7"></a>

## 7 · Agent bonus

**Live decision.** The user chooses papers and task. Python chooses fields, queries and when to spend another retrieval call. Each job follows **search → check → keep** or **miss → widen once → keep or disclose a gap**. Watch the tool inputs and returned IDs change.

```python
miss = agent.run('What is the telescope mirror diameter?',[p['id']],method=METHOD,save_trace=False)
for step in miss['trace']:
    print(step['state'],step['tool'],step.get('input','') if step['state'] in ('retrieve','retry') else '')
    if step['state'] in ('retrieve','retry','verify'): print(step['output'])
print(miss['answer'],miss['search_calls'],miss['stop'])
display(pd.DataFrame(dev['off_on'],index=['retry off','retry on']))
print('Recovered gaps',dev['recovered'])
for off,on in dev['pairs']:
    print(on['question'],off['correct'],'→',on['correct'],on['calls']-off['calls'],'extra')
```

These are saved training checks with the same verifier, generator and initial pool. Correct includes intended refusals. Gaps count missed answerable cases. The retry found the definition after replacing the original query with a definition request. Inspect the saved decision below.

```python
a0,a1 = dev['pairs'][2]
print('Before',a0['answer'],'After',a1['answer'],sep='\n')
recovery = saved('traces/'+a1['trace_id'])
for step in recovery['trace']:
    if step['state'] in ('retrieve','retry'): print(step['input'],step['output'])
    if step['state']=='verify': print(step['output']['reason'],step['output']['selected'])
print('Qwen',recovery['raw_answer'],recovery['answer_type'])
```

A condition about matching events does not define a lexicon. The wider pool supplied a sentence giving its composition. More calls alone earn no credit. A negative result tells us what wider search cannot fix.

<a id="s8"></a>

## 8 · Extraction, summary and comparison

**Live section, saved comparison.** Extraction selects one cited scientific field. A summary returns up to three distinct sentences from a section or PDF page. The comparison runs one job per paper and field. The displayed cells come directly from the same records used for scoring.

```python
summary = agent.run('Summarize the abstract',[p['id']],task='summary',section='Abstract',method=METHOD,save_trace=False)
print(summary['answer_type'],summary['answer'],sep='\n')
comp = saved('comparison_results')
case = comp['cases'][0]
print(case['question'])
cells = pd.DataFrame(case['comparison_evidence'])
cells['fact'] = cells.evidence_excerpt+' '+cells.citation
table = cells.pivot(index='dimension',columns='paper_id',values='fact').rename(columns={x['id']:x['title'] for x in papers})
display(HTML(table.to_html().replace('<table','<table style="table-layout:fixed;width:100%;overflow-wrap:anywhere"')))
print(case['contrast'])
```

A missing cell describes the selected text. It cannot establish that the paper never reported the value. The German subset has **up to .52 F1-micro**. Expert agreement (.70 kappa) measures another property. We never award a winner without matching task, dataset, split, metric and conditions. The table is extractive. Raw comparison generation is evaluated separately.

<a id="s9"></a>

## 9 · Evaluation

**Saved runs.** Seed 43 reuses an inspected regression sample, excluding seed 42. A gold paragraph counts if any part is touched by a top-K chunk. Union evidence across annotators. Omit retrieval questions with no exact textual mapping, including figure-only cases. Keep all QA rows.

Recall@K = found gold paragraphs / gold paragraphs. Reciprocal rank = 1 / first relevant rank, or zero outside ten. Mean reciprocal rank (MRR) averages that quantity. For two gold paragraphs, one at rank 2 and one absent through rank 5, Recall@5 = 1/2 and reciprocal rank = 1/2. Evidence precision uses unique touched paragraphs at five as denominator.

```python
run = saved('experiment_manifest')
print({k:run[k] for k in ['status','seed','retrieval_sample_size','retrieval_evaluable_questions','qa_retrieval_method','top_k','cosine_threshold']})
print('Validation')
display(pd.read_csv(RESULTS/'validation_retrieval_summary.csv').round(3))
print('Regression')
display(pd.read_csv(RESULTS/'retrieval_summary.csv').round(3))
display(Image(filename=str(RESULTS/'retrieval_comparison.png'),width=760))
```

Dense led on validation Recall@5 (0.515 vs 0.385 for hybrid, only ten mapped questions). We kept hybrid to demonstrate both channels. The chart measures finding paragraphs. A boundary touch may miss the actual answer. Inspect precision alongside recall.

**Optional · QA mathematics.** Exact match (EM) compares normalized strings after lowercasing and removing punctuation, articles and citation IDs. Precision P = shared token count / predicted length, recall R = shared count / reference length. F1 = 2PR/(P+R), zero for no overlap. Two shared tokens out of three on both sides give F1 = 2/3. Take the best reference. An abstention scores as “unanswerable”. Only delivered bodies score, including extracts.

```python
baseline = json.loads((root/'outputs/metrics/qa_summary.json').read_text())
current = saved('qa_summary')
display(pd.DataFrame([baseline,current],index=['Archived dense','Revised hybrid'])[['n_questions','exact_match','f1','abstained']])
print(current)
print('Verification ablation (paired subset)')
display(pd.read_csv(RESULTS/'agent_ablation_summary.csv').round(3))
print('Historical generated keyword coverage',json.loads((root/'outputs/metrics/comparison_results.json').read_text(encoding='utf8'))['summary']['mean_concept_coverage'])
print('Raw comparison keyword coverage',comp['summary']['mean_concept_coverage'])
print('Table review',saved('cell_summary'))
print('Page and section quote checks',[(x['section'],x['faithful']) for x in dev['summaries']])
```

**Interpretation of the frozen run.** Token F1 fell from 0.1334 to 0.1111. Neither system exactly matched a substantive answer. Both revised exact matches were correct abstentions. On twelve paired questions, verification improved cited paragraph alignment but decreased F1 (0.0687 off, 0.0300 on). Do not transfer the training recovery to a claim of benchmark improvement.

A raw draft can copy titles and gain keyword credit. Only **direct** cells count as fully responsive in the assistant review. Partial cells omit scope. Wrong-field quotes discuss something else. Unsupported counts missing source text. The paired verification experiment changes filtering and retry together. The separate retry experiment in §7 isolates widening. Changes across releases combine prompting, selection and retrieval. Citation presence and known labels measure provenance. Independent semantic review remains pending.

<a id="s10"></a>

## 10 · Error analysis and conclusions

Read the strongest and weakest saved rows along with their references. Compare with the language success and unsupported telescope question above.

```python
rows = saved('qa_predictions')
for x in [max((a for a in rows if not a['abstained']),key=lambda a:a['f1']),min((a for a in rows if not a['abstained']),key=lambda a:a['f1'])]:
    print(x['question'],x['prediction'],x['references'],x['type'],x['f1'],sep='\n')
display(Markdown((RESULTS/'review.md').read_text(encoding='utf8')))
```

**Viva · Where does a wrong answer start?** Look for the gold paragraph in retrieval first. Then inspect the selected sentence. If the right sentence survives, compare raw generation and delivered body. An extract can lose F1 simply by including context. A zero can also indicate a fundamentally unrelated sentence.

**What is original?** Our integration of field planning, filtered retrieval, bounded recovery and source checks. We use published pretrained models. **What would you test next?** Independent double annotation of claim relevance and a fresh unseen sample before generalizing. Each teammate should explain a failed trace and the cost of another search.

**Reproduce.** From the root run `python -m scripts.prepare`, then `python -m scripts.build_notebook --execute`. Full evaluation is separate. See README for frozen commands. Discussion references are the course handout and team proposal (private), [Dasigi et al. on QASPER](https://aclanthology.org/2021.naacl-main.365/) (CC BY 4.0 data), [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0). Preserve attribution and check source paper rights.

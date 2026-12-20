"""Run with: python -m streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT, RESULTS, METHOD, TOP_K, THRESHOLD
import json
import re
import hashlib
import pandas as pd
import streamlit as st
from src.data_loader import load_split
from src.embeddings import get_encoder
from src.chunking import chunk_paper
from src.preprocessing import extract_pdf
from src.retrieval import ResearchIndex
from src.agent_workflow import ResearchAgent

st.set_page_config(page_title='ResearchLens · Evidence first', page_icon='🔎', layout='wide')
st.markdown('''<style>
.stApp {background: #f6f8fc;} .block-container {max-width: 1240px; padding-top: 2.2rem;}
h1,h2,h3 {color:#12243d;} [data-testid="stSidebar"] {background:#eaf0f8;}
.hero {padding:28px 32px; background:linear-gradient(120deg,#12243d,#195778); border-radius:20px; color:white; margin-bottom:24px;}
.hero h1 {color:white; margin:0;} .eyebrow {letter-spacing:2px; font-size:12px; color:#8be0da; font-weight:700;}
.hero p {color:#d7e8f5; max-width:740px;} .source {border-left:3px solid #14b8a6; padding-left:16px;}
@media (max-width: 600px) {
  .block-container {padding: 1rem;}
  .hero {padding:22px 20px; border-radius:14px;}
  .hero h1 {font-size:2.15rem; overflow-wrap:anywhere;}
}
</style>''', unsafe_allow_html=True)
st.markdown('''<div class="hero"><div class="eyebrow">RESEARCH WORKSPACE</div>
<h1>ResearchLens</h1><p>Read closely. Ask better questions. Explore scientific papers with answers you can trace back to the evidence.</p></div>''', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def catalog():
    return load_split('train')


@st.cache_resource(show_spinner='Building your paper workspace…', max_entries=3)
def build_index(serialized):
    papers = json.loads(serialized)
    return ResearchIndex([c for p in papers for c in chunk_paper(p, get_encoder().tokenizer)])


try:
    papers = catalog()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.code('python -m scripts.prepare')
    st.stop()

with st.sidebar:
    st.markdown('### Your library')
    st.caption('Choose prepared research papers or upload your own PDFs.')
    uploaded = st.file_uploader('Add papers', type=['pdf'], accept_multiple_files=True, help='Text PDFs, up to 30 MB and 200 pages each.')
    upload_papers = []
    for file in uploaded or []:
        try:
            upload_papers.append(extract_pdf(file.getvalue(), file.name))
        except Exception as exc:
            st.error(f'{file.name}: {exc}')
    all_papers = {p['id']: p for p in papers + upload_papers}
    default_ids = [p['id'] for p in upload_papers[:3]] or [papers[0]['id']]
    selected = st.multiselect('Selected papers (up to 3)', list(all_papers), default=default_ids,
                              format_func=lambda pid: all_papers[pid]['title'], max_selections=3)
    st.divider()
    with st.expander('Research settings'):
        method = st.selectbox('Retrieval method', [METHOD,'dense','bm25','tfidf'])
        top_k = st.slider('Initial candidates per field', 2, 8, TOP_K)
        threshold = st.slider('Cosine OR 50% lexical overlap', 0.10, 0.70, THRESHOLD, 0.05, disabled=method in ('bm25','tfidf'))
        st.caption('Lexical methods skip cosine. A matching abstract cue can also qualify. Field checks follow. One span per field or up to three per section. Retry doubles candidates.')
    st.caption('Local models · No API key required')

research, experiments, about = st.tabs(['Explore papers', 'Measured results', 'How it works'])
with research:
    if not selected:
        st.session_state.pop('result', None)
        st.info('Select a paper in your library to begin.')
    else:
        chosen = [all_papers[pid] for pid in selected]
        cols = st.columns(len(chosen))
        for col, paper in zip(cols, chosen):
            with col, st.container(border=True):
                st.caption('SELECTED PAPER')
                st.markdown(f"**{paper['title']}**")
                st.caption(f"{len(paper['full_text'])} sections · {paper.get('source', 'QASPER training split')}")
        mode = st.radio('What would you like to do?', ['Ask a question', 'Summarize a section', 'Compare papers'], horizontal=True)
        task = {'Ask a question':'qa','Summarize a section':'summary','Compare papers':'compare'}[mode]
        section = None
        if task == 'summary':
            if len(chosen) != 1:
                st.info('Select one paper for a section summary.')
            sections = (['Abstract'] if chosen[0].get('abstract') else []) + list(dict.fromkeys(s.get('section_name') or 'Untitled section' for s in chosen[0]['full_text']))
            section = st.selectbox('Section to summarize', sections)
        if task == 'qa' and chosen[0].get('qas'):
            suggestions = ['Write my own question'] + [q['question'] for q in chosen[0]['qas'][:6]]
            suggestion = st.selectbox('Try a benchmark question', suggestions)
        else:
            suggestion = 'Write my own question'
        default = ('Compare the methodologies, datasets, and reported evaluation results. Explain any missing information.' if task == 'compare'
                   else f'Summarize the {section} section.' if task == 'summary'
                   else suggestion if suggestion != 'Write my own question' else '')
        with st.form('research_question'):
            question = st.text_area('Research question', value=default, placeholder='Which dataset did the authors use, and how did they evaluate the model?', height=100)
            submitted = st.form_submit_button('Explore evidence →', type='primary', width='stretch')
        signature = (tuple(selected), task, section, method, top_k, threshold, suggestion)
        if submitted or signature != st.session_state.get('signature'):
            st.session_state.pop('result', None)
        st.session_state.signature = signature
        if submitted:
            if not question.strip():
                st.warning('Enter a question to continue.')
            elif task == 'compare' and len(selected) < 2:
                st.warning('Select two or three papers to compare.')
            elif task == 'summary' and len(selected) != 1:
                st.warning('Select one paper to summarize.')
            else:
                try:
                    with st.spinner('Retrieving passages, checking evidence, and composing an answer…'):
                        index = build_index(json.dumps(chosen, ensure_ascii=False, sort_keys=True))
                        result = ResearchAgent(index, top_k=top_k, threshold=threshold).run(question, selected, task=task, method=method, section=section, save_trace=False)
                        st.session_state['result'] = result
                except Exception as exc:
                    st.error(f'The research task could not complete: {exc}')
        result = st.session_state.get('result')
        if result:
            st.divider()
            completed_key = hashlib.sha256(result['plan']['question'].encode()).hexdigest()[:16]
            st.markdown(f'<span id="completed-task-{completed_key}"></span>', unsafe_allow_html=True)
            st.caption('LAST COMPLETED RESEARCH TASK')
            st.markdown(f"**{result['plan']['question']}**")
            a, b, c = st.columns(3)
            a.metric('Selected spans', result['spans'])
            b.metric('Tool retries', result['retry_count'])
            c.metric('Completed in', f"{result['elapsed_seconds']:.1f}s")
            st.subheader(result['answer_type'])
            st.caption(f"{result['search_calls']} searches / {result['stop']}")
            if result['abstained']:
                st.warning(result['answer'])
            if result.get('comparison_evidence'):
                cells = result['comparison_evidence']
                columns = [1] + [3]*len(selected)
                for col, name in zip(st.columns(columns), ['Field']+[p['title'] for p in chosen]):
                    col.markdown(f'**{name}**')
                for field in dict.fromkeys(c['dimension'] for c in cells):
                    row = st.columns(columns)
                    row[0].write(field.replace('_',' ').title())
                    for col, cell in zip(row[1:], [c for c in cells if c['dimension']==field]):
                        col.text(cell['evidence_excerpt'])
                        if cell['citation']:
                            key = cell['citation'][1:-1]
                            col.markdown(f'[{key}](#evidence-{key.lower()})')
                st.caption(result['contrast'])
                st.caption('No ranking across tasks. Values in image tables may be inaccessible.')
            elif not result['abstained']:
                st.markdown(re.sub(r'\[(E\d+)\]', lambda m: f'[{m[1]}](#evidence-{m[1].lower()})', result['answer']))
            if result['fallback']:
                st.info('No acceptable generated claim. Showing a verbatim passage.')
            st.caption('Source checks validate citation identifiers and heuristic relevance. They do not prove every generated claim.')
            st.markdown('### Supporting evidence')
            for label, hit in result['sources'].items():
                with st.container(border=True):
                    st.markdown(f'<span id="evidence-{label.lower()}"></span>', unsafe_allow_html=True)
                    st.write(f"[{label}] {hit['paper_title']} / {hit['section']}")
                    st.text(hit['text'])
                    st.caption(f"Chunk: {hit['chunk_id']} · Paragraphs: {', '.join(hit['paragraph_ids'])}")
                    if hit.get('page_number'):
                        st.caption(f"PDF page {hit['page_number']}")
            with st.expander('Retrieved context'):
                for hit in result['context']:
                    st.caption(hit['chunk_id']+' / '+hit['section'])
                    st.text(hit['text'])
            with st.expander('Agent execution · plan, tools, decisions'):
                st.json(result['plan'])
                for step in result['trace']:
                    st.markdown(f"**{step['state'].replace('_',' ').title()}** · `{step['tool']}`")
                    st.json(step)
            st.download_button('Download answer, sources, and execution trace', json.dumps(result, indent=2, ensure_ascii=False),
                               file_name=f"researchlens_{result['trace_id']}.json", mime='application/json')
with experiments:
    st.subheader('Measured performance')
    st.caption('Seed 43 regression / hybrid QA / paragraph coverage on mapped questions')
    path = RESULTS / 'retrieval_summary.csv'
    manifest_path = RESULTS/'experiment_manifest.json'
    if path.exists() and manifest_path.exists() and json.loads(manifest_path.read_text()).get('status') == 'complete':
        st.dataframe(pd.read_csv(path), hide_index=True, width='stretch')
        chart = RESULTS/'retrieval_comparison.png'
        if chart.exists():
            st.image(str(chart))
        if (RESULTS/'qa_summary.json').exists():
            st.markdown('#### Answer quality')
            st.json(json.loads((RESULTS/'qa_summary.json').read_text()))
        if (RESULTS/'cell_summary.json').exists():
            st.markdown('#### Comparison field review')
            st.json(json.loads((RESULTS/'cell_summary.json').read_text()))
        with st.expander('Protocol and sample manifest'):
            manifest_path = RESULTS/'experiment_manifest.json'
            if manifest_path.exists():
                st.json(json.loads(manifest_path.read_text()))
    else:
        st.info('No experiment outputs yet. Run python -m scripts.evaluate to measure performance.')
    st.caption('Hybrid QA and four search methods. Seed 43 regression metrics on a reproducible QASPER sample; these are not official benchmark scores.')
with about:
    st.markdown('''### Evidence first, from input to answer
1. **Read** structured QASPER papers or extract text and page locations from PDFs.
2. **Prepare** normalized text and section-aware windows with original paragraph identifiers.
3. **Retrieve** with BM25, MiniLM embeddings and FAISS, then fuse the rankings.
4. **Plan and verify** each task, check evidence, and retry once per missing field.
5. **Answer** with local Qwen for single-field QA. Use cited extracts for failed checks, summaries and comparisons.

The system uses pretrained models, with no fine-tuning. It handles text; scanned pages, equations and table cells can need manual reading.
Comparing numeric results requires the same dataset, task, metric and evaluation conditions. A larger number alone does not establish a better method.
''')

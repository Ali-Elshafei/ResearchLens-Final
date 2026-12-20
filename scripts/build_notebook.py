"""Create a student-readable notebook, then execute it with the NLP interpreter."""
from src.config import ROOT
import json
import sys
import hashlib


def source_appendix():
    """Mirror exact implementation files for self-contained academic reading."""
    import nbformat as nbf
    cells = [nbf.v4.new_markdown_cell('''<a id="source"></a>

## Optional · Complete implementation source appendix

The executed walkthrough above imports these modules. This appendix mirrors their actual source so the professor can read the implementation in this notebook. **The executable source of truth remains the named `.py` file**, and the submission must include those files. Markdown source listings do not run a second copy of the pipeline.

The appendix includes every core NLP module, the web app, experiment drivers and tests. Setup, packaging and handoff files are included separately in the ZIP.''')]
    paths = sorted((ROOT/'src').glob('*.py')) + [ROOT/'app/streamlit_app.py',ROOT/'scripts/prepare.py',
             ROOT/'scripts/development.py', ROOT/'scripts/evaluate.py',ROOT/'scripts/evaluate_comparison.py'] + sorted((ROOT/'tests').glob('*.py'))
    for path in paths:
        cell = nbf.v4.new_markdown_cell(f"### `{path.relative_to(ROOT).as_posix()}`\n\n````python\n{path.read_text(encoding='utf-8')}\n````")
        cell.metadata['researchlens_source_path'] = path.relative_to(ROOT).as_posix()
        cell.metadata['researchlens_source_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        cells.append(cell)
    for cell in cells:
        cell.metadata['researchlens_source_appendix'] = True
    return cells


def build():
    import nbformat as nbf
    cells = []
    import re
    discussion = (ROOT/'scripts/discussion.md').read_text(encoding='utf8')
    for i, part in enumerate(re.split(r'^```python\n(.*?)\n```$', discussion, flags=re.M|re.S)):
        if part.strip():
            factory = nbf.v4.new_code_cell if i%2 else nbf.v4.new_markdown_cell
            cells.append(factory(part.strip()))
    kernel_dir = ROOT/'cache/jupyter/data/kernels/researchlens'
    kernel_dir.mkdir(parents=True,exist_ok=True)
    (kernel_dir/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
                                                    'display_name':'ResearchLens · NLP','language':'python'}),encoding='utf-8')
    nb = nbf.v4.new_notebook(cells=cells+source_appendix(), metadata={'kernelspec':{'display_name':'ResearchLens · NLP','language':'python','name':'researchlens'}, 'language_info':{'name':'python','version':'3.11'}})
    path = ROOT/'ResearchLens_Final.ipynb'
    return nb, path


if __name__ == '__main__':
    import sys
    import nbformat
    nb, path = build()
    if '--execute' in sys.argv:
        from nbclient import NotebookClient
        from nbconvert import HTMLExporter
        NotebookClient(nb, timeout=900, kernel_name='researchlens',
                       resources={'metadata':{'path':str(ROOT)}}).execute()
        nbformat.validate(nb)
        if str(ROOT).lower() in str(nb).lower():
            raise ValueError('Local project path detected in notebook output. Inspect kernel warnings.')
        html, _ = HTMLExporter().from_notebook_node(nb)
        style = '<style>pre{white-space:pre-wrap!important;overflow-wrap:anywhere} table{max-width:100%} td,th{white-space:normal!important;overflow-wrap:anywhere}</style>'
        html = html.replace('-%C2%B7-', '-'+chr(183)+'-')
        html = html.replace('</head>',style+'</head>')
        html = '\n'.join(line.rstrip() for line in html.splitlines())+'\n'
        (ROOT/'reports/ResearchLens_Final.html').write_text(html, encoding='utf8')
    nbformat.write(nb,path)

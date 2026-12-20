"""Section-aware windows measured using the embedding model's actual tokenizer."""
from .preprocessing import normalize_text


def paragraphs(paper: dict) -> list[dict]:
    result = []
    sections = ([{'section_name': 'Abstract', 'paragraphs': [paper['abstract']]}]
                if paper.get('abstract') else []) + paper['full_text']
    for section_idx, section in enumerate(sections):
        for para_idx, text in enumerate(section.get('paragraphs', [])):
            text = normalize_text(text)
            if text:
                result.append({'paragraph_id': f"{paper['id']}:s{section_idx}:p{para_idx}",
                               'section_id': section_idx, 'section': section.get('section_name') or 'Untitled section',
                               'text': text, 'page_number': section.get('page_number')})
    # Captions are textual sources, not reconstructed table cell values.
    for idx, figure in enumerate(paper.get('figures_and_tables', [])):
        if figure.get('caption'):
            result.append({'paragraph_id': f"{paper['id']}:caption{idx}", 'section_id': len(sections)+idx,
                           'section': 'Figure/table caption', 'text': normalize_text(figure['caption']), 'page_number': None})
    return result


def chunk_paper(paper: dict, tokenizer, max_tokens: int = 220, overlap: int = 40) -> list[dict]:
    if not 0 <= overlap < max_tokens:
        raise ValueError('Require 0 <= overlap < max_tokens.')
    chunks = []
    records = paragraphs(paper)
    for section_id in dict.fromkeys(p['section_id'] for p in records):
        group = [p for p in records if p['section_id'] == section_id]
        text = ''
        ranges = []
        for p in group:
            start = len(text)
            text += p['text'] + '\n\n'
            ranges.append((start, len(text)-2, p))
        # Tokenize the whole section for offsets only; never forward it to the encoder.
        offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)['offset_mapping']
        for token_start in range(0, len(offsets), max_tokens-overlap):
            token_end = min(token_start + max_tokens, len(offsets))
            start, end = offsets[token_start][0], offsets[token_end-1][1]
            included = [p for left, right, p in ranges if left < end and right > start]
            chunk_id = f"{paper['id']}:c{len(chunks):04d}"
            chunks.append({'chunk_id': chunk_id, 'paper_id': paper['id'], 'paper_title': paper['title'],
                           'section': group[0]['section'], 'paragraph_ids': [p['paragraph_id'] for p in included],
                           'paragraph_texts': {p['paragraph_id']: p['text'] for p in included},
                           'page_number': group[0]['page_number'], 'token_count': token_end-token_start,
                           'text': text[start:end]})
            if token_end == len(offsets):
                break
    return chunks

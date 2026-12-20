"""Conservative scientific text normalization and page-aware PDF extraction."""
import hashlib
import re
import unicodedata


def normalize_text(text: str) -> str:
    # NFC preserves scientific symbols; do not lowercase transformer input.
    text = unicodedata.normalize('NFC', text or '').replace('\u00ad', '')
    return re.sub(r'\s+', ' ', text.replace('\x00', ' ')).strip()


def tokenize(text: str) -> list[str]:
    """Lexical tokens only; original text is retained for transformer models."""
    return re.findall(r'\w+(?:[-.]\w+)*', normalize_text(text).lower())


def extract_pdf(content: bytes, filename: str = 'Uploaded paper') -> dict:
    import pymupdf
    if len(content) > 30 * 1024 * 1024:
        raise ValueError('Please upload a PDF smaller than 30 MB.')
    sections = []
    with pymupdf.open(stream=content, filetype='pdf') as doc:
        if doc.needs_pass:
            raise ValueError('Password-protected PDFs are not supported.')
        if len(doc) > 200:
            raise ValueError('Please upload a paper with at most 200 pages.')
        title = normalize_text(doc.metadata.get('title', '')) or filename
        for page_number, page in enumerate(doc, 1):
            paragraphs = [normalize_text(b[4]) for b in page.get_text('blocks') if len(b) > 4 and isinstance(b[4], str)]
            paragraphs = [p for p in paragraphs if p]
            if paragraphs:
                sections.append({'section_name': f'Page {page_number}', 'paragraphs': paragraphs,
                                 'page_number': page_number})
    if not sections:
        raise ValueError('No readable text found. Scanned PDFs require OCR before upload.')
    return {'id': 'upload-' + hashlib.sha256(content).hexdigest()[:16], 'title': title,
            'abstract': '', 'full_text': sections, 'qas': [], 'source': filename}

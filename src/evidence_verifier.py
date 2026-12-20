"""Rank verbatim sentences. These checks are relevance proxies only."""
import re
from .preprocessing import tokenize
from .config import THRESHOLD

STOP = set("the a an is are was were do does did what which how why when where of to in for and or by with this that paper research study authors describe explain compare summarize summary main proposed used use they their reported report using studied human".split())
METRIC = r"\b(?:f[- ]?1|accuracy|precision|recall|bleu|rouge|auc|perplexity|map|mrr|wer)\b"
VALUE = r"(?<![\w.])(?:\d{1,3}\.\d+|\.\d+|\d{1,3}%)"
CUES = {
    'methodology': r'\b(?:we (?:propose|present|introduce|conduct|develop|apply)|our (?:method|approach)|based on|proposed method)',
    'dataset': r'\b(?:data(?:sets?)?|corpus|corpora|benchmark|reports|treebank)\b',
    'model': r'\b(?:bert|transformers?|lstm|cnn|gru|neural|classifier|pre-trained|encoder|rnn)\b',
    'metrics': METRIC,
    'application_domain': r'\b(?:task|domain|analysis|classification|application|structuring)\b',
    'language': r'\b[A-Z][a-z]+(?:ese|ish|ian|ic|an|ch|di|ai|ili|du)\b',
}


def field_score(field, sentence):
    if field == 'reported_results':
        pair = rf"(?:{METRIC}[^.;\d]{{0,28}}{VALUE}|{VALUE}[^.;\d]{{0,28}}{METRIC})"
        return 6 if re.search(pair, sentence, re.I) else 0
    if field == 'language':
        names = re.findall(CUES[field], sentence)
        return min(2,len(set(names))) if re.search(r'\b(data\w*|subset|corpus|texts?|languages?|poems?|reports|sentences?|articles?)\b', sentence, re.I) else 0
    return int(bool(re.search(CUES.get(field, '.'), sentence, re.I)))


def verify_evidence(question, hits, threshold=THRESHOLD, field='question', verify=True):
    terms = set(tokenize(question)) - STOP
    candidates, rejected = [], []
    for rank, hit in enumerate(hits, 1):
        text = hit.get('text', '')
        overlap = len(terms & set(tokenize(text))) / max(len(terms), 1)
        semantic = hit.get('method') not in ('tfidf', 'bm25') and hit.get('dense_score', 0) >= threshold
        relevant = semantic or overlap >= .5 or field == 'summary'
        if field in ('language','reported_results','methodology','dataset','application_domain') and hit.get('section')=='Abstract':
            # Field-specific lexical route for overview sentences.
            relevant |= bool(field_score(field, text))
        before = len(candidates)
        if (not verify or relevant) and all(hit.get(k) for k in ('paper_id','paper_title','section','chunk_id','text')) and hit['section'].lower() not in ('references','figure/table caption'):
            for s in re.split(r'(?<=[.!?])\s+|\n+', text):
                s = s.strip()
                if not 15 <= len(s) <= 480 or not s[0].isupper() or s[-1] not in '.?!' or re.match(r'(Table|Figure|Fig\.) \d', s):
                    continue
                if field == 'summary' and (s.endswith(('Dr.', 'Eng.', 'Prof.')) or len(s.split())<4):
                    continue
                words = set(tokenize(s))
                matches = len(terms & words)
                cue = field_score(field, s)
                if verify and (not cue or (field == 'question' and terms and matches < min(2,len(terms)))):
                    continue
                if verify and field == 'reported_results':
                    requested = re.findall(METRIC, question.lower())
                    if requested and not all(m in s.lower() for m in requested):
                        continue
                definition = bool(re.search(r'\b(consists? of|refers? to|defined as|comprises?|is a)\b', s, re.I))
                if verify and field == 'question' and re.match(r'^(what is (?:the |an? )?|define )[\w-]+(?: [\w-]+){0,2}[?.]?$', question, re.I):
                    subject = re.sub(r'^(what is |define )(the |an? )?', '', question.lower()).rstrip('?.')
                    if not definition and not re.search(re.escape(subject)+r' (is|are|means|contains|includes)\b', s.lower()):
                        continue
                if verify and field == 'reported_results' and 'subset' in terms and 'subset' not in words:
                    continue
                score = (matches * (3 if field == 'question' else .35) + 4*cue + 2/rank
                         + (4 if field=='language' else 5)*(hit['section']=='Abstract') + 5*(definition and field=='question')
                         - 2*('BIBREF' in s) - len(s)/500 + (field=='summary' and not s.startswith(('It ', 'This ', 'These '))))
                ids = [k for k,v in hit.get('paragraph_texts',{}).items() if s in v]
                if s in text and (ids or not hit.get('paragraph_texts')):
                    candidates.append((score, {**hit, 'text':s, 'paragraph_ids':ids or hit.get('paragraph_ids',[])}))
        if before == len(candidates):
            rejected.append(hit.get('chunk_id'))
    accepted = {}
    for _, hit in sorted(candidates, key=lambda x:-x[0]):
        accepted.setdefault(hit['text'], hit)
    return dict(accepted=list(accepted.values()), sufficient=bool(accepted), rejected_ids=rejected,
                reason=f'{field}: ' + ('ranked source sentence' if accepted else 'no eligible sentence after relevance and field checks'),
                threshold=threshold, verification=verify)

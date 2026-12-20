"""Inspectable TF-IDF, BM25, FAISS cosine search and rank-fused retrieval."""
import hashlib
import json
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from .config import DATA, MODELS, METHOD, TOP_K
from .embeddings import encode
from .hybrid_retrieval import reciprocal_rank_fusion
from .preprocessing import tokenize


class ResearchIndex:
    def __init__(self, chunks: list[dict], embeddings=None, encode_fn=None, persist: bool = True):
        if not chunks:
            raise ValueError('Cannot index an empty paper.')
        if len({c['chunk_id'] for c in chunks}) != len(chunks):
            raise ValueError('Duplicate chunk identifiers.')
        self.chunks = chunks
        self.encode_fn = encode_fn or encode
        texts = [c['text'] for c in chunks]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False)
        self.tfidf = self.vectorizer.fit_transform(texts)
        # The key includes text, not only IDs, so changed chunks cannot reuse stale vectors.
        model_manifest = MODELS / 'manifest.json'
        model_revision = model_manifest.read_text(encoding='utf-8') if model_manifest.exists() else 'test-encoder'
        fingerprint = hashlib.sha256(json.dumps({'chunks': [(c['chunk_id'], c['text']) for c in chunks],
                                                'model': model_revision, 'normalized': True},
                                                ensure_ascii=False).encode()).hexdigest()[:24]
        folder = DATA / 'processed/indexes'
        folder.mkdir(parents=True, exist_ok=True)
        self.index_path = folder / f'{fingerprint}.faiss'
        if embeddings is None and encode_fn is None and persist and self.index_path.exists():
            self.dense_index = faiss.read_index(str(self.index_path))
            self.embeddings = self.dense_index.reconstruct_n(0, self.dense_index.ntotal)
        else:
            self.embeddings = np.asarray(embeddings if embeddings is not None else self.encode_fn(texts), dtype='float32')
            faiss.normalize_L2(self.embeddings)
            self.dense_index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.dense_index.add(self.embeddings)
            if persist and encode_fn is None:
                faiss.write_index(self.dense_index, str(self.index_path))

    def search(self, query: str, method: str = METHOD, top_k: int = TOP_K, paper_id: str | None = None, section=None, include_abstract=False) -> list[dict]:
        if method not in {'tfidf', 'bm25', 'dense', 'hybrid'}:
            raise ValueError(f'Unknown retrieval method: {method}')
        if top_k < 1:
            raise ValueError('top_k must be positive.')
        if not tokenize(query):
            return []
        allowed = np.array([i for i, c in enumerate(self.chunks) if (paper_id is None or c['paper_id'] == paper_id) and (not section or c["section"] == section)], dtype=int)
        if not len(allowed):
            return []
        lexical = np.asarray(self.bm25.get_scores(tokenize(query)))
        dense = np.zeros(len(self.chunks))
        if method in {'dense', 'hybrid'}:
            vector = np.asarray(self.encode_fn([query]), dtype='float32')
            faiss.normalize_L2(vector)
            # Search all, then filter: selected papers cannot crowd each other out.
            similarities, positions = self.dense_index.search(vector, len(self.chunks))
            dense[positions[0]] = similarities[0]
        bm_order = sorted(allowed.tolist(), key=lambda i: (-lexical[i], i))
        dense_order = sorted(allowed.tolist(), key=lambda i: (-dense[i], i))
        if method == 'hybrid':
            pool = min(50, len(allowed))
            # A zero-match lexical query should not inject arbitrary BM25 ties.
            lexical_order = [i for i in bm_order[:pool] if lexical[i] > 0]
            ranked = reciprocal_rank_fusion([lexical_order, dense_order[:pool]])
        elif method == 'bm25':
            ranked = [(i, float(lexical[i])) for i in bm_order]
        elif method == 'dense':
            ranked = [(i, float(dense[i])) for i in dense_order]
        else:
            scores = (self.tfidf @ self.vectorizer.transform([query]).T).toarray().ravel()
            ranked = [(i, float(scores[i])) for i in sorted(allowed, key=lambda i: (-scores[i], i))]
        # Reserve one candidate for an overview when a field requests it.
        if include_abstract:
            overview = next((pair for pair in ranked if self.chunks[pair[0]]['section']=='Abstract'), None)
            if overview and overview not in ranked[:top_k]:
                ranked.insert(top_k-1, overview)
        return [{**self.chunks[i], 'score': float(score), 'dense_score': float(dense[i]),
                 'bm25_score': float(lexical[i]), 'method': method} for i, score in ranked[:top_k]]

"""Actual data, transformer embeddings, FAISS and local LLM, no network."""
import pytest
from src.config import MODELS, DATA
from src.data_loader import load_split, dataset_audit
from src.embeddings import get_encoder
from src.embeddings import encode
from src.chunking import chunk_paper
from src.retrieval import ResearchIndex
from src.rag_pipeline import LocalGenerator, generate_answer
from src.agent_workflow import ResearchAgent

pytestmark = pytest.mark.integration


def test_real_dataset_and_splits():
    splits = {s:load_split(s) for s in ['train','validation','test']}
    audit = dataset_audit(splits)
    assert sum(v['papers'] for v in audit['splits'].values()) > 1500
    assert all(not ids for ids in audit['paper_overlap'].values())


def test_real_embeddings_faiss_and_generator():
    paper = load_split('train')[0]
    encoder = get_encoder()
    chunks = chunk_paper(paper, encoder.tokenizer)
    assert all(c['token_count'] <= 220 for c in chunks)
    index = ResearchIndex(chunks)
    hits = index.search(paper['qas'][0]['question'], 'hybrid', 3)
    assert len(hits) == 3
    assert all(h['paper_id'] == paper['id'] for h in hits)
    result = generate_answer(paper['qas'][0]['question'], hits)
    assert result['answer'] and result['citation_validation']['valid']


def test_worker_thread_applies_cpu_limit():
    import torch
    from threading import Thread
    observed = []
    failures = []
    get_encoder()
    def work():
        try:
            torch.set_num_threads(8)
            vectors = encode(['A small scientific evidence passage.'])
            observed.append((torch.get_num_threads(), vectors.shape))
        except Exception as exc:
            failures.append(str(exc))
    worker = Thread(target=work)
    worker.start()
    worker.join(timeout=60)
    assert not worker.is_alive()
    assert not failures
    assert observed == [(4,(1,384))]

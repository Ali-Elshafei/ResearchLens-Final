"""Local MiniLM embeddings shared by ingestion and queries."""
from functools import lru_cache
import numpy as np
from .config import MODELS


@lru_cache(maxsize=1)
def get_encoder():
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(min(4, torch.get_num_threads()))
    # CPU embeddings keep the 4 GB GPU available for the generator.
    model = SentenceTransformer(str(MODELS / 'minilm'), device='cpu', local_files_only=True)
    model.max_seq_length = 256
    return model


def encode(texts: list[str]) -> np.ndarray:
    import torch
    # Streamlit executes in worker threads; apply the limit in that thread even
    # when the cached model was warmed in the main thread.
    torch.set_num_threads(4)
    return get_encoder().encode(texts, batch_size=32, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False).astype('float32')

from __future__ import annotations

from typing import List

import numpy as np

from services.azure_service import AzureService


class RagService:
    """RAG utilities: embeddings + cosine similarity search."""

    def __init__(self, azure: AzureService | None = None):
        self.azure = azure or AzureService()

    def embed_texts_in_batches(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        """Generate embeddings in batches and return a NumPy array."""
        all_vecs: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            vecs = self.azure.create_embeddings(batch)
            all_vecs.extend(vecs)
        return np.array(all_vecs, dtype=np.float32)

    def search_chunks(
        self,
        query: str,
        embeddings: np.ndarray,
        chunks: List[str],
        top_k: int = 3,
    ) -> List[dict]:
        """Cosine-similarity search.

        Returns list of dicts: {chunk, score}
        """
        if not query.strip():
            return []
        q_vec = self.azure.create_embeddings([query])[0]
        q = np.array(q_vec, dtype=np.float32)

        # Normalize and compute cosine similarity.
        e = embeddings.astype(np.float32)
        q_norm = np.linalg.norm(q) + 1e-12
        e_norm = np.linalg.norm(e, axis=1) + 1e-12
        sims = (e @ q) / (e_norm * q_norm)

        top_k = min(top_k, len(chunks))
        best_idx = np.argsort(-sims)[:top_k]
        results = []
        for idx in best_idx:
            results.append({
                "chunk": chunks[idx],
                "score": float(sims[idx]),
            })
        return results

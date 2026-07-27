import re
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from pypdf import PdfReader
from io import BytesIO


class DocumentService:
    """Handle document ingestion.

    Placeholder for PDF/TXT parsing. The capstone will ground puzzles in
    uploaded material, so this service will become the single source of truth.
    """

    def extract_text(self, filename: str, raw_bytes: bytes) -> str:
        """Extract text from a PDF or TXT file."""
        lower = filename.lower()
        if lower.endswith(".pdf"):
            reader = PdfReader(BytesIO(raw_bytes))
            parts: List[str] = []
            for page in reader.pages:
                text = page.extract_text() or ""
                parts.append(text)
            return "\n".join(parts)

        if lower.endswith(".txt"):
            return raw_bytes.decode("utf-8", errors="strict")

        raise ValueError("Unsupported file type. Only PDF and TXT are supported.")

    def clean_text(self, text: str) -> str:
        """Clean excessive whitespace."""
        # Normalize newlines and collapse repeated whitespace.
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def chunk_text(
        self,
        text: str,
        chunk_size: int = 800,
        overlap: int = 100,
    ) -> List[Tuple[str, str]]:
        """Split text into overlapping chunks and assign chunk_id.

        Returns: list of (chunk_id, chunk_text)
        """
        if not text:
            return []

        chunks: List[Tuple[str, str]] = []
        start = 0
        idx = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            chunk = text[start:end].strip()
            if chunk:
                chunk_id = f"chunk-{idx}"
                chunks.append((chunk_id, chunk))
                idx += 1
            if end == len(text):
                break
            start = max(0, end - overlap)
        return chunks


def cosine_similarity_search(
    query_embedding: np.ndarray,
    embeddings: np.ndarray,
    chunks: List[str],
    top_k: int = 3,
) -> List[dict]:
    """Cosine similarity search over chunk embeddings."""
    if embeddings.size == 0:
        return []

    # Normalize for cosine similarity.
    q = query_embedding.astype(np.float32)
    e = embeddings.astype(np.float32)
    q_norm = np.linalg.norm(q) + 1e-12
    e_norm = np.linalg.norm(e, axis=1) + 1e-12
    sims = (e @ q) / (e_norm * q_norm)

    top_k = min(top_k, len(chunks))
    best_idx = np.argsort(-sims)[:top_k]
    results = []
    for i in best_idx:
        results.append({
            "chunk_id": None,
            "chunk": chunks[i],
            "score": float(sims[i]),
        })
    return results

"""
Simple RAG (Retrieval-Augmented Generation) module.
Pure Python + NumPy implementation – no external embedding models required.
Uses TF-IDF + cosine similarity for retrieval.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Tuple

import numpy as np


def tokenize(text: str) -> List[str]:
    """Very simple whitespace + punctuation tokenizer."""
    text = text.lower()
    # Keep code-like tokens (underscores, dots, etc.)
    tokens = re.findall(r"[a-z0-9_\.]+", text)
    return tokens


class SimpleRAG:
    """
    Minimal in-memory RAG index.
    
    - Index any text documents (markdown, code, plain text)
    - Retrieve top-k most relevant chunks via TF-IDF cosine similarity
    """

    def __init__(self):
        self.documents: List[str] = []          # raw text of each chunk
        self.doc_ids: List[str] = []            # human-readable id / filename
        self.vocab: dict[str, int] = {}         # token -> index
        self.idf: np.ndarray | None = None
        self.tfidf_matrix: np.ndarray | None = None  # shape (n_docs, vocab_size)

    def add_document(self, doc_id: str, text: str, chunk_size: int = 800, overlap: int = 100):
        """Add a document, splitting into overlapping chunks if long."""
        if len(text) <= chunk_size:
            self.documents.append(text)
            self.doc_ids.append(doc_id)
            return

        # Simple overlapping chunking
        start = 0
        chunk_idx = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            self.documents.append(chunk)
            self.doc_ids.append(f"{doc_id}#chunk{chunk_idx}")
            start += chunk_size - overlap
            chunk_idx += 1

    def add_directory(self, directory: str | Path, extensions: tuple[str, ...] = (".md", ".py", ".txt", ".rst")):
        """Index all matching files under a directory."""
        directory = Path(directory)
        for path in directory.rglob("*"):
            if path.suffix.lower() in extensions and path.is_file():
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                    self.add_document(str(path.relative_to(directory)), text)
                except Exception as e:
                    print(f"Warning: could not read {path}: {e}")

    def build(self):
        """Build the TF-IDF matrix after all documents have been added."""
        if not self.documents:
            raise ValueError("No documents to index")

        # Build vocabulary and document frequency
        df: dict[str, int] = defaultdict(int)
        tokenized_docs: List[List[str]] = []

        for doc in self.documents:
            tokens = tokenize(doc)
            tokenized_docs.append(tokens)
            for t in set(tokens):
                df[t] += 1

        # Create vocab
        self.vocab = {token: idx for idx, token in enumerate(sorted(df.keys()))}
        vocab_size = len(self.vocab)
        n_docs = len(self.documents)

        # IDF
        self.idf = np.zeros(vocab_size)
        for token, idx in self.vocab.items():
            self.idf[idx] = math.log((n_docs + 1) / (df[token] + 1)) + 1.0

        # TF-IDF matrix
        self.tfidf_matrix = np.zeros((n_docs, vocab_size))
        for i, tokens in enumerate(tokenized_docs):
            counts = Counter(tokens)
            length = len(tokens) or 1
            for token, count in counts.items():
                if token in self.vocab:
                    j = self.vocab[token]
                    tf = count / length
                    self.tfidf_matrix[i, j] = tf * self.idf[j]

        # L2 normalize rows for cosine similarity
        norms = np.linalg.norm(self.tfidf_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.tfidf_matrix = self.tfidf_matrix / norms

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, str, float]]:
        """
        Retrieve top-k most relevant documents.
        Returns list of (doc_id, text, score).
        """
        if self.tfidf_matrix is None:
            raise RuntimeError("Call .build() before retrieving")

        tokens = tokenize(query)
        q_vec = np.zeros(len(self.vocab))
        counts = Counter(tokens)
        length = len(tokens) or 1
        for token, count in counts.items():
            if token in self.vocab:
                j = self.vocab[token]
                tf = count / length
                q_vec[j] = tf * self.idf[j]

        # Normalize
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm

        # Cosine similarity
        scores = self.tfidf_matrix @ q_vec
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0.01:  # ignore near-zero matches
                results.append((self.doc_ids[idx], self.documents[idx], float(scores[idx])))
        return results

    def format_context(self, query: str, top_k: int = 3) -> str:
        """Convenience: retrieve and format as a single context string for prompting."""
        hits = self.retrieve(query, top_k=top_k)
        if not hits:
            return "No relevant documents found."

        parts = []
        for doc_id, text, score in hits:
            parts.append(f"### Source: {doc_id} (score={score:.3f})\n{text.strip()}")
        return "\n\n".join(parts)

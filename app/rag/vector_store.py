"""Hybrid BM25 + TF-IDF (+ optional neural embedding) knowledge base for Assistly."""

import json
import math
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import DATA_DIR, settings

KB_FILE: Path = DATA_DIR / "knowledge_base.json"

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
        "was", "were", "will", "with", "this", "these", "those", "can", "how",
        "what", "when", "where", "which", "who", "why", "do", "does", "did",
    }
)

DEFAULT_SEED_DOCUMENTS = [
    {
        "title": "Assistly Agentic RAG Architecture",
        "source": "system://architecture-guide.md",
        "content": (
            "Assistly implements a five-stage Agentic Retrieval-Augmented Generation (RAG) pipeline. "
            "Unlike naive single-shot RAG systems that retrieve once and immediately prompt a language model, "
            "Assistly routes every user prompt through specialized autonomous agents: "
            "1) Planner Agent decomposes multi-hop questions into focused sub-queries. "
            "2) Retriever Agent executes hybrid BM25 lexical matching and TF-IDF or dense vector cosine search. "
            "3) Critic Agent grades retrieved chunks against a relevance threshold and triggers an adaptive "
            "query-rewrite loop if evidence is weak. "
            "4) Synthesizer Agent drafts a structured, citation-grounded response using your configured Gemini or OpenAI API key. "
            "5) Verifier Agent audits citation coverage and computes a groundedness confidence score before delivery."
        ),
    },
    {
        "title": "API Key Security & Authentication Flow",
        "source": "system://security-spec.md",
        "content": (
            "Assistly enforces two layers of key-based security. First, browser users sign in through the "
            "Login Gate using PBKDF2-HMAC-SHA256 verified credentials, receiving an HTTP-only signed session cookie. "
            "Second, programmatic clients integrate with Assistly REST endpoints (/api/v1/query, /api/v1/documents) "
            "by sending their personal Assistly Client API Key in the X-API-Key HTTP header. "
            "Additionally, users can attach a Gemini or OpenAI LLM API key during sign-in or inside the Home Studio "
            "API Key Vault to power neural synthesis and dense embeddings."
        ),
    },
    {
        "title": "Hybrid Retrieval & Self-Correction Loop",
        "source": "system://retrieval-tuning.md",
        "content": (
            "Chunking in Assistly splits uploaded TXT, Markdown, JSON, and PDF documents into overlapping "
            "windows of 420 characters with 70-character overlap to preserve cross-sentence context. "
            "During retrieval, each chunk receives a blended score combining BM25 term-frequency saturation, "
            "TF-IDF cosine similarity, and optional neural embedding similarity. "
            "If the Critic Agent finds that the top retrieved chunk scores below the configured relevance threshold, "
            "it expands domain synonyms, strips noise words, and re-runs retrieval before synthesis."
        ),
    },
]


def tokenize(text: str) -> List[str]:
    """Tokenize text into normalized lowercase terms excluding common stopwords."""
    raw_tokens = re.findall(r"[a-zA-Z0-9_]{2,}", text.lower())
    return [tok for tok in raw_tokens if tok not in STOPWORDS] or raw_tokens


def chunk_text(text: str, chunk_size: int = settings.chunk_size, overlap: int = settings.chunk_overlap) -> List[str]:
    """Split text into overlapping chunks preferring sentence or whitespace boundaries."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    step_floor = max(chunk_size // 3, 50)

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            # Prefer breaking near a sentence boundary or space inside the last 25% of the window.
            window = cleaned[start:end]
            split_idx = max(window.rfind(". "), window.rfind("! "), window.rfind("? "), window.rfind(" "))
            if split_idx > step_floor:
                end = start + split_idx + 1

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(cleaned):
            break
        start = max(end - overlap, start + step_floor)

    return chunks


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute cosine similarity between two dense float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, dot / (norm_a * norm_b))


class HybridKnowledgeBase:
    """Persistent hybrid document store supporting lexical and vector search."""

    def __init__(self, store_path: Path = KB_FILE) -> None:
        self.store_path = store_path
        self.documents: List[Dict[str, Any]] = []
        self.chunks: List[Dict[str, Any]] = []
        self._load_or_seed()

    def _load_or_seed(self) -> None:
        if self.store_path.exists():
            with self.store_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            self.documents = payload.get("documents", [])
            self.chunks = payload.get("chunks", [])
            return

        for doc in DEFAULT_SEED_DOCUMENTS:
            self.add_document(
                title=doc["title"],
                content=doc["content"],
                source=doc["source"],
                is_seed=True,
            )

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        with self.store_path.open("w", encoding="utf-8") as fh:
            json.dump({"documents": self.documents, "chunks": self.chunks}, fh, indent=2)

    def add_document(
        self,
        title: str,
        content: str,
        source: str = "manual-input",
        is_seed: bool = False,
        embeddings: Optional[List[List[float]]] = None,
    ) -> Dict[str, Any]:
        """Chunk and index a new document into the knowledge base."""
        pieces = chunk_text(content)
        if not pieces:
            raise ValueError("Document content is empty after normalization.")

        doc_id = f"doc_{uuid.uuid4().hex[:10]}"
        created_at = datetime.now(timezone.utc).isoformat()
        doc_record = {
            "id": doc_id,
            "title": title.strip() or "Untitled Knowledge Doc",
            "source": source,
            "chunk_count": len(pieces),
            "char_count": len(content),
            "is_seed": is_seed,
            "created_at": created_at,
        }
        self.documents.insert(0, doc_record)

        for idx, piece in enumerate(pieces):
            chunk_vec = embeddings[idx] if embeddings and idx < len(embeddings) else []
            self.chunks.append(
                {
                    "id": f"{doc_id}_c{idx + 1}",
                    "doc_id": doc_id,
                    "doc_title": doc_record["title"],
                    "source": source,
                    "chunk_index": idx + 1,
                    "text": piece,
                    "tokens": tokenize(piece),
                    "embedding": chunk_vec,
                }
            )

        self._save()
        return doc_record

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document and all of its chunks by doc_id."""
        before = len(self.documents)
        self.documents = [d for d in self.documents if d["id"] != doc_id]
        if len(self.documents) == before:
            return False
        self.chunks = [c for c in self.chunks if c["doc_id"] != doc_id]
        self._save()
        return True

    def list_documents(self) -> List[Dict[str, Any]]:
        """Return indexed document summaries."""
        return list(self.documents)

    def stats(self) -> Dict[str, int]:
        """Return aggregate corpus counts."""
        return {
            "document_count": len(self.documents),
            "chunk_count": len(self.chunks),
        }

    def search(
        self,
        query: str,
        top_k: int = settings.top_k,
        query_embedding: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """Rank chunks using BM25 + TF-IDF cosine + optional dense embedding similarity."""
        if not self.chunks:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        n_docs = len(self.chunks)
        avg_dl = sum(max(len(c["tokens"]), 1) for c in self.chunks) / n_docs

        # Document frequency per token
        df: Counter = Counter()
        for chunk in self.chunks:
            for term in set(chunk["tokens"]):
                df[term] += 1

        q_tf = Counter(q_tokens)
        q_weights = {
            term: (1.0 + math.log(count)) * math.log((n_docs + 1.0) / (df.get(term, 0) + 1.0))
            for term, count in q_tf.items()
        }
        q_norm = math.sqrt(sum(v * v for v in q_weights.values())) or 1.0

        k1 = 1.5
        b = 0.75
        raw_results: List[Dict[str, Any]] = []
        max_bm25 = 0.0

        lowered_query = query.lower().strip()

        for chunk in self.chunks:
            c_tokens = chunk["tokens"]
            dl = max(len(c_tokens), 1)
            c_tf = Counter(c_tokens)

            # BM25 score
            bm25 = 0.0
            for term in q_tokens:
                tf = c_tf.get(term, 0)
                if tf == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
                bm25 += idf * ((tf * (k1 + 1.0)) / denom)

            if bm25 > max_bm25:
                max_bm25 = bm25

            # TF-IDF cosine similarity
            c_weights = {
                term: (1.0 + math.log(count)) * math.log((n_docs + 1.0) / (df.get(term, 0) + 1.0))
                for term, count in c_tf.items()
            }
            c_norm = math.sqrt(sum(v * v for v in c_weights.values())) or 1.0
            dot = sum(q_weights[t] * c_weights.get(t, 0.0) for t in q_weights)
            tfidf_cos = dot / (q_norm * c_norm)

            # Exact phrase / title affinity bonus
            phrase_bonus = 0.12 if lowered_query in chunk["text"].lower() else 0.0
            title_hits = sum(1 for t in set(q_tokens) if t in chunk["doc_title"].lower())
            title_bonus = min(0.15, title_hits * 0.05)

            dense_sim = 0.0
            if query_embedding and chunk.get("embedding"):
                dense_sim = _cosine_similarity(query_embedding, chunk["embedding"])

            raw_results.append(
                {
                    "chunk": chunk,
                    "bm25": bm25,
                    "tfidf_cos": tfidf_cos,
                    "dense_sim": dense_sim,
                    "bonus": phrase_bonus + title_bonus,
                }
            )

        scored: List[Dict[str, Any]] = []
        for item in raw_results:
            bm25_norm = (item["bm25"] / max_bm25) if max_bm25 > 0 else 0.0
            if item["dense_sim"] > 0:
                score = 0.35 * bm25_norm + 0.25 * item["tfidf_cos"] + 0.40 * item["dense_sim"] + item["bonus"]
            else:
                score = 0.55 * bm25_norm + 0.45 * item["tfidf_cos"] + item["bonus"]

            score = round(min(0.99, score), 4)
            c = item["chunk"]
            scored.append(
                {
                    "chunk_id": c["id"],
                    "doc_id": c["doc_id"],
                    "doc_title": c["doc_title"],
                    "source": c["source"],
                    "chunk_index": c["chunk_index"],
                    "text": c["text"],
                    "score": score,
                    "bm25_raw": round(item["bm25"], 3),
                    "tfidf_cos": round(item["tfidf_cos"], 3),
                    "dense_sim": round(item["dense_sim"], 3),
                }
            )

        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:top_k]

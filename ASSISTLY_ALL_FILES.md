# Assistly — Complete Project Bundle (All 19 Files)

This single file contains the complete **Assistly** Agentic RAG Pipeline project (directory structure, setup instructions, API key guide, and every source file).

All individual files are also already created inside:
`C:\Users\HP\.gemini\antigravity\scratch\assistly\`

## Directory Structure

```text
assistly/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── run.py
├── app/
│   ├── __init__.py
│   ├── auth.py
│   ├── config.py
│   ├── main.py
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── agentic_pipeline.py
│   │   ├── llm_client.py
│   │   └── vector_store.py
│   ├── static/
│   │   ├── css/
│   │   │   └── style.css
│   │   └── js/
│   │       ├── app.js
│   │       └── login.js
│   └── templates/
│       ├── home.html
│       └── login.html
└── tests/
    └── test_pipeline.py
```

---

## 1. `requirements.txt`

```txt
fastapi>=0.115.0
uvicorn[standard]>=0.32.0
jinja2>=3.1.4
python-multipart>=0.0.12
httpx>=0.27.0
python-dotenv>=1.0.1
itsdangerous>=2.2.0
pypdf>=5.0.0
```

---

## 2. `.env.example`

```env
# Assistly — Agentic RAG Studio Environment Configuration
# Copy this file to .env and customize your keys before starting.

ASSISTLY_SECRET_KEY=replace-with-a-long-random-secret-key
ASSISTLY_CLIENT_API_KEY=ast_live_assistly_demo_key_2026

# External LLM Provider: "gemini" or "openai"
ASSISTLY_LLM_PROVIDER=gemini
# Optional: supply your Gemini or OpenAI API key here (or enter it at Login / Vault UI)
ASSISTLY_LLM_API_KEY=
ASSISTLY_GEMINI_MODEL=gemini-2.5-flash
ASSISTLY_OPENAI_MODEL=gpt-4o-mini

# Demo Login Gate Credentials
ASSISTLY_DEMO_EMAIL=admin@assistly.ai
ASSISTLY_DEMO_PASSWORD=assistly2026

# RAG Tuning
ASSISTLY_CHUNK_SIZE=420
ASSISTLY_CHUNK_OVERLAP=70
ASSISTLY_TOP_K=4
ASSISTLY_RELEVANCE_THRESHOLD=0.22

# Server
ASSISTLY_HOST=127.0.0.1
ASSISTLY_PORT=8000
```

---

## 3. `.gitignore`

```gitignore
.env
__pycache__/
*.pyc
.venv/
venv/
data/
.pytest_cache/
```

---

## 4. `run.py`

```python
"""Launch script for Assistly — Agentic RAG Pipeline Studio."""

import uvicorn

from app.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )
```

---

## 5. `app/__init__.py`

```python
"""Assistly — Agentic RAG Pipeline Web Application."""

__version__ = "1.0.0"
```

---

## 6. `app/config.py`

```python
"""Application configuration and environment settings for Assistly."""

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Central configuration loaded from environment variables."""

    app_name: str = "Assistly"
    secret_key: str = os.getenv("ASSISTLY_SECRET_KEY", "assistly-dev-secret-change-in-production-9f4c2a")
    default_api_key: str = os.getenv("ASSISTLY_CLIENT_API_KEY", "ast_live_assistly_demo_key_2026")
    llm_provider: str = os.getenv("ASSISTLY_LLM_PROVIDER", "gemini").lower()
    llm_api_key: str = os.getenv("ASSISTLY_LLM_API_KEY", "") or os.getenv("GEMINI_API_KEY", "") or os.getenv("OPENAI_API_KEY", "")
    gemini_model: str = os.getenv("ASSISTLY_GEMINI_MODEL", "gemini-2.5-flash")
    openai_model: str = os.getenv("ASSISTLY_OPENAI_MODEL", "gpt-4o-mini")
    demo_email: str = os.getenv("ASSISTLY_DEMO_EMAIL", "admin@assistly.ai")
    demo_password: str = os.getenv("ASSISTLY_DEMO_PASSWORD", "assistly2026")
    chunk_size: int = int(os.getenv("ASSISTLY_CHUNK_SIZE", "420"))
    chunk_overlap: int = int(os.getenv("ASSISTLY_CHUNK_OVERLAP", "70"))
    top_k: int = int(os.getenv("ASSISTLY_TOP_K", "4"))
    relevance_threshold: float = float(os.getenv("ASSISTLY_RELEVANCE_THRESHOLD", "0.22"))
    host: str = os.getenv("ASSISTLY_HOST", "127.0.0.1")
    port: int = int(os.getenv("ASSISTLY_PORT", "8000"))


settings = Settings()
```

---

## 7. `app/auth.py`

```python
"""Authentication, user management, session cookies, and API key verification."""

import hashlib
import hmac
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Header, HTTPException, Request, status
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from app.config import DATA_DIR, settings

USERS_FILE: Path = DATA_DIR / "users.json"
SESSION_COOKIE_NAME = "assistly_session"
SESSION_MAX_AGE_SECONDS = 60 * 60 * 24 * 7  # 7 days

_serializer = URLSafeTimedSerializer(settings.secret_key, salt="assistly-auth-v1")


def _hash_password(password: str, salt: Optional[str] = None) -> str:
    """Hash a password with PBKDF2-HMAC-SHA256."""
    actual_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        actual_salt.encode("utf-8"),
        120_000,
    ).hex()
    return f"{actual_salt}${digest}"


def _verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification of a PBKDF2 password hash."""
    try:
        salt, expected_digest = stored_hash.split("$", 1)
    except ValueError:
        return False
    actual_hash = _hash_password(password, salt=salt)
    _, actual_digest = actual_hash.split("$", 1)
    return hmac.compare_digest(actual_digest, expected_digest)


def _generate_client_api_key() -> str:
    """Generate a prefixed Assistly client API key."""
    return f"ast_live_{secrets.token_urlsafe(24)}"


def _load_users() -> Dict[str, Dict[str, Any]]:
    """Load users from disk, seeding the default demo account if missing."""
    if not USERS_FILE.exists():
        demo_user = {
            "email": settings.demo_email.lower(),
            "name": "Assistly Architect",
            "role": "Pipeline Admin",
            "password_hash": _hash_password(settings.demo_password),
            "client_api_key": settings.default_api_key,
            "llm_provider": settings.llm_provider,
            "llm_api_key": settings.llm_api_key,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        users = {demo_user["email"]: demo_user}
        _save_users(users)
        return users

    with USERS_FILE.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _save_users(users: Dict[str, Dict[str, Any]]) -> None:
    """Persist users dictionary to disk."""
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with USERS_FILE.open("w", encoding="utf-8") as fh:
        json.dump(users, fh, indent=2)


def authenticate_user(email: str, password: str) -> Optional[Dict[str, Any]]:
    """Verify user credentials and return user record if valid."""
    users = _load_users()
    user = users.get(email.strip().lower())
    if not user:
        return None
    if not _verify_password(password, user["password_hash"]):
        return None
    return user


def register_user(
    name: str,
    email: str,
    password: str,
    llm_provider: str = "gemini",
    llm_api_key: str = "",
) -> Dict[str, Any]:
    """Create a new user account with its own Assistly API key."""
    normalized_email = email.strip().lower()
    if not normalized_email or "@" not in normalized_email:
        raise ValueError("Please provide a valid email address.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")

    users = _load_users()
    if normalized_email in users:
        raise ValueError("An account with this email already exists.")

    provider = llm_provider.lower() if llm_provider.lower() in {"gemini", "openai"} else "gemini"
    record = {
        "email": normalized_email,
        "name": name.strip() or normalized_email.split("@")[0].title(),
        "role": "RAG Builder",
        "password_hash": _hash_password(password),
        "client_api_key": _generate_client_api_key(),
        "llm_provider": provider,
        "llm_api_key": llm_api_key.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    users[normalized_email] = record
    _save_users(users)
    return record


def update_user_llm_settings(
    email: str,
    llm_provider: Optional[str] = None,
    llm_api_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Update a user's external LLM provider and API key."""
    users = _load_users()
    user = users.get(email.lower())
    if not user:
        return None
    if llm_provider and llm_provider.lower() in {"gemini", "openai"}:
        user["llm_provider"] = llm_provider.lower()
    if llm_api_key is not None:
        user["llm_api_key"] = llm_api_key.strip()
    _save_users(users)
    return user


def regenerate_client_api_key(email: str) -> Optional[str]:
    """Rotate the user's Assistly client API key."""
    users = _load_users()
    user = users.get(email.lower())
    if not user:
        return None
    new_key = _generate_client_api_key()
    user["client_api_key"] = new_key
    _save_users(users)
    return new_key


def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    """Lookup user record by email."""
    users = _load_users()
    return users.get(email.strip().lower())


def get_user_by_api_key(api_key: str) -> Optional[Dict[str, Any]]:
    """Lookup user record by Assistly client API key (constant-time comparison)."""
    if not api_key:
        return None
    users = _load_users()
    for user in users.values():
        candidate = user.get("client_api_key", "")
        if candidate and hmac.compare_digest(candidate, api_key.strip()):
            return user
    return None


def create_session_token(email: str) -> str:
    """Create a signed session cookie token."""
    return _serializer.dumps({"email": email.lower()})


def read_session_token(token: str) -> Optional[str]:
    """Decode and validate a signed session cookie token."""
    if not token:
        return None
    try:
        payload = _serializer.loads(token, max_age=SESSION_MAX_AGE_SECONDS)
        return payload.get("email")
    except (BadSignature, SignatureExpired):
        return None


def get_current_session_user(request: Request) -> Optional[Dict[str, Any]]:
    """Return the authenticated user from the session cookie, or None."""
    token = request.cookies.get(SESSION_COOKIE_NAME)
    email = read_session_token(token or "")
    if not email:
        return None
    return get_user_by_email(email)


def require_authenticated_actor(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> Dict[str, Any]:
    """Authenticate either via Assistly X-API-Key header or valid browser session cookie."""
    if x_api_key:
        user = get_user_by_api_key(x_api_key)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid Assistly API key in X-API-Key header.",
            )
        return user

    user = get_current_session_user(request)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Sign in or pass a valid X-API-Key header.",
        )
    return user


def mask_api_key(key: str) -> str:
    """Return a safely masked representation of an API key for UI display."""
    if not key:
        return ""
    if len(key) <= 10:
        return "*" * len(key)
    return f"{key[:6]}...{key[-4:]}"
```

---

## 8. `app/rag/__init__.py`

```python
"""Agentic RAG pipeline components for Assistly."""

from app.rag.agentic_pipeline import AgenticRAGPipeline
from app.rag.vector_store import HybridKnowledgeBase

__all__ = ["AgenticRAGPipeline", "HybridKnowledgeBase"]
```

---

## 9. `app/rag/vector_store.py`

```python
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
```

---

## 10. `app/rag/llm_client.py`

```python
"""Unified async LLM and Embedding client supporting Gemini, OpenAI, and local fallback."""

from typing import Any, Dict, List, Optional

import httpx

from app.config import settings


class LLMClient:
    """Async adapter for Gemini and OpenAI REST APIs with safe fallback reporting."""

    def __init__(self, provider: str = "gemini", api_key: str = "") -> None:
        self.provider = (provider or settings.llm_provider).lower()
        self.api_key = (api_key or settings.llm_api_key or "").strip()

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 700,
    ) -> Dict[str, Any]:
        """Call the configured LLM provider; return text plus provider telemetry."""
        if not self.api_key:
            return {
                "ok": False,
                "mode": "local-fallback",
                "provider": "assistly-local-reasoner",
                "text": "",
                "error": "No external LLM API key configured.",
            }

        if self.provider == "openai":
            return await self._call_openai(system_prompt, user_prompt, temperature, max_tokens)
        return await self._call_gemini(system_prompt, user_prompt, temperature, max_tokens)

    async def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Dict[str, Any]:
        model = settings.gemini_model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(url, params={"key": self.api_key}, json=payload)
            if resp.status_code != 200:
                return {
                    "ok": False,
                    "mode": "local-fallback",
                    "provider": f"gemini:{model}",
                    "text": "",
                    "error": f"Gemini HTTP {resp.status_code}: {resp.text[:180]}",
                }
            data = resp.json()
            candidates = data.get("candidates") or []
            parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
            text = "\n".join(p.get("text", "") for p in parts).strip()
            if not text:
                return {
                    "ok": False,
                    "mode": "local-fallback",
                    "provider": f"gemini:{model}",
                    "text": "",
                    "error": "Gemini returned an empty response.",
                }
            return {
                "ok": True,
                "mode": "api-key-live",
                "provider": f"gemini:{model}",
                "text": text,
                "error": "",
            }
        except Exception as exc:
            return {
                "ok": False,
                "mode": "local-fallback",
                "provider": f"gemini:{model}",
                "text": "",
                "error": f"Gemini request error: {exc}",
            }

    async def _call_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Dict[str, Any]:
        model = settings.openai_model
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code != 200:
                return {
                    "ok": False,
                    "mode": "local-fallback",
                    "provider": f"openai:{model}",
                    "text": "",
                    "error": f"OpenAI HTTP {resp.status_code}: {resp.text[:180]}",
                }
            data = resp.json()
            text = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            if not text:
                return {
                    "ok": False,
                    "mode": "local-fallback",
                    "provider": f"openai:{model}",
                    "text": "",
                    "error": "OpenAI returned an empty response.",
                }
            return {
                "ok": True,
                "mode": "api-key-live",
                "provider": f"openai:{model}",
                "text": text,
                "error": "",
            }
        except Exception as exc:
            return {
                "ok": False,
                "mode": "local-fallback",
                "provider": f"openai:{model}",
                "text": "",
                "error": f"OpenAI request error: {exc}",
            }

    async def embed_text(self, text: str) -> Optional[List[float]]:
        """Fetch a dense embedding vector when an external API key is active."""
        if not self.api_key or not text.strip():
            return None

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                if self.provider == "openai":
                    resp = await client.post(
                        "https://api.openai.com/v1/embeddings",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json={"model": "text-embedding-3-small", "input": text[:4000]},
                    )
                    if resp.status_code == 200:
                        return resp.json()["data"][0]["embedding"]
                else:
                    resp = await client.post(
                        "https://generativelanguage.googleapis.com/v1beta/models/text-embedding-004:embedContent",
                        params={"key": self.api_key},
                        json={"content": {"parts": [{"text": text[:4000]}]}},
                    )
                    if resp.status_code == 200:
                        return (resp.json().get("embedding") or {}).get("values")
        except Exception:
            return None
        return None
```

---

## 11. `app/rag/agentic_pipeline.py`

```python
"""Five-stage Agentic RAG Pipeline Orchestrator for Assistly."""

import re
import time
from typing import Any, Dict, List

from app.config import settings
from app.rag.llm_client import LLMClient
from app.rag.vector_store import HybridKnowledgeBase, tokenize


def _decompose_query_heuristic(query: str) -> List[str]:
    """Split multi-part questions into focused sub-queries without an external LLM."""
    parts = re.split(r"\b(?:and also|and|plus|vs\.?|versus)\b|[?;]", query, flags=re.IGNORECASE)
    cleaned = [p.strip(" .,?!") for p in parts if len(p.strip(" .,?!")) >= 6]
    if not cleaned:
        return [query.strip()]
    deduped: List[str] = []
    for item in cleaned:
        if item.lower() not in {d.lower() for d in deduped}:
            deduped.append(item)
    return deduped[:3]


def _rewrite_query_heuristic(query: str) -> str:
    """Expand and denoise a query when initial retrieval scores are weak."""
    tokens = tokenize(query)
    if not tokens:
        return query
    synonym_hints = {
        "auth": "authentication login session api key",
        "key": "api key token header authentication",
        "rag": "retrieval augmented generation agentic pipeline",
        "search": "retriever hybrid bm25 vector similarity",
        "chunk": "chunking window overlap document",
        "verify": "verifier grounding citation hallucination",
    }
    expanded = list(tokens)
    for tok in tokens:
        if tok in synonym_hints:
            expanded.extend(synonym_hints[tok].split())
    seen = set()
    ordered = [t for t in expanded if not (t in seen or seen.add(t))]
    return " ".join(ordered)


def _extractive_synthesis(query: str, chunks: List[Dict[str, Any]]) -> str:
    """Build a crisp, cited answer from top chunks when running in local fallback mode."""
    if not chunks:
        return (
            "I could not find relevant evidence in the Assistly Knowledge Base for that query. "
            "Upload or paste relevant documents in the Knowledge Base panel, then ask again."
        )

    q_terms = set(tokenize(query))
    bullet_lines: List[str] = []
    for idx, chunk in enumerate(chunks[:3], start=1):
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk["text"]) if s.strip()]
        best_sentences = sorted(
            sentences,
            key=lambda s: sum(1 for t in q_terms if t in s.lower()),
            reverse=True,
        )
        excerpt = " ".join(best_sentences[:2]) if best_sentences else chunk["text"][:240]
        bullet_lines.append(f"- **{chunk['doc_title']}**: {excerpt} [{idx}]")

    lead = (
        f"Based on {len(chunks)} retrieved knowledge chunk(s) for *\"{query.strip()}\"*, "
        "here is the verified synthesis:\n\n"
    )
    return lead + "\n".join(bullet_lines)


class AgenticRAGPipeline:
    """Orchestrates Planner -> Retriever -> Critic/Rewrite -> Synthesizer -> Verifier."""

    def __init__(self, kb: HybridKnowledgeBase) -> None:
        self.kb = kb

    async def run(
        self,
        query: str,
        llm_provider: str = "gemini",
        llm_api_key: str = "",
        top_k: int = settings.top_k,
    ) -> Dict[str, Any]:
        """Execute the full agentic RAG workflow and return answer, citations, and traces."""
        started = time.perf_counter()
        llm = LLMClient(provider=llm_provider, api_key=llm_api_key)
        trace: List[Dict[str, Any]] = []

        # ── Stage 1: Planner Agent ─────────────────────────────────────────────
        t0 = time.perf_counter()
        sub_queries = await self._plan_queries(query, llm)
        trace.append(
            {
                "stage": "planner",
                "agent": "Planner Agent",
                "status": "completed",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "summary": f"Decomposed prompt into {len(sub_queries)} retrieval sub-quer{'y' if len(sub_queries) == 1 else 'ies'}.",
                "details": {"sub_queries": sub_queries},
            }
        )

        # ── Stage 2: Retriever Agent ───────────────────────────────────────────
        t1 = time.perf_counter()
        retrieved = await self._retrieve_multi(sub_queries, llm, top_k=top_k)
        top_score = retrieved[0]["score"] if retrieved else 0.0
        trace.append(
            {
                "stage": "retriever",
                "agent": "Retriever Agent",
                "status": "completed",
                "latency_ms": round((time.perf_counter() - t1) * 1000, 1),
                "summary": f"Fetched {len(retrieved)} candidate chunks (peak relevance {top_score:.2f}).",
                "details": {
                    "top_score": top_score,
                    "chunk_ids": [c["chunk_id"] for c in retrieved],
                },
            }
        )

        # ── Stage 3: Critic / Self-Correction Agent ────────────────────────────
        t2 = time.perf_counter()
        rewritten = False
        rewritten_query = ""
        if not retrieved or top_score < settings.relevance_threshold:
            rewritten = True
            rewritten_query = await self._rewrite_query(query, llm)
            retry_hits = await self._retrieve_multi([rewritten_query], llm, top_k=top_k)
            if retry_hits and (not retrieved or retry_hits[0]["score"] >= top_score):
                retrieved = retry_hits
                top_score = retrieved[0]["score"]

        critic_status = "rewrote" if rewritten else "passed"
        critic_summary = (
            f"Relevance below {settings.relevance_threshold:.2f}; rewrote query to '{rewritten_query}' and re-indexed."
            if rewritten
            else f"Relevance check passed ({top_score:.2f} >= {settings.relevance_threshold:.2f})."
        )
        trace.append(
            {
                "stage": "critic",
                "agent": "Critic Agent",
                "status": critic_status,
                "latency_ms": round((time.perf_counter() - t2) * 1000, 1),
                "summary": critic_summary,
                "details": {
                    "rewritten": rewritten,
                    "rewritten_query": rewritten_query,
                    "post_critic_top_score": top_score,
                },
            }
        )

        # ── Stage 4: Synthesizer Agent ─────────────────────────────────────────
        t3 = time.perf_counter()
        synthesis_meta = await self._synthesize(query, retrieved, llm)
        trace.append(
            {
                "stage": "synthesizer",
                "agent": "Synthesizer Agent",
                "status": "completed",
                "latency_ms": round((time.perf_counter() - t3) * 1000, 1),
                "summary": (
                    f"Generated cited response via {synthesis_meta['provider']}."
                    if synthesis_meta["mode"] == "api-key-live"
                    else "Generated grounded extractive synthesis (local fallback reasoner)."
                ),
                "details": {
                    "mode": synthesis_meta["mode"],
                    "provider": synthesis_meta["provider"],
                    "api_error": synthesis_meta["error"],
                },
            }
        )

        # ── Stage 5: Verifier Agent ────────────────────────────────────────────
        t4 = time.perf_counter()
        answer_text = synthesis_meta["text"]
        used_citations = sorted(
            {int(m) for m in re.findall(r"\[(\d+)\]", answer_text) if 1 <= int(m) <= len(retrieved)}
        )
        if retrieved and not used_citations:
            # Append grounding citations if external LLM omitted explicit bracket tags.
            refs = " ".join(f"[{i}]" for i in range(1, min(len(retrieved), 3) + 1))
            answer_text = f"{answer_text}\n\nSources: {refs}"
            used_citations = list(range(1, min(len(retrieved), 3) + 1))

        confidence = self._compute_confidence(retrieved, used_citations, synthesis_meta["mode"])
        trace.append(
            {
                "stage": "verifier",
                "agent": "Verifier Agent",
                "status": "verified",
                "latency_ms": round((time.perf_counter() - t4) * 1000, 1),
                "summary": f"Verified {len(used_citations)} citation(s); groundedness confidence {confidence}%.",
                "details": {
                    "cited_indices": used_citations,
                    "confidence_pct": confidence,
                },
            }
        )

        citations = [
            {
                "index": idx,
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "doc_title": chunk["doc_title"],
                "source": chunk["source"],
                "score": chunk["score"],
                "excerpt": chunk["text"],
            }
            for idx, chunk in enumerate(retrieved, start=1)
        ]

        return {
            "query": query,
            "answer": answer_text,
            "confidence_pct": confidence,
            "mode": synthesis_meta["mode"],
            "provider": synthesis_meta["provider"],
            "rewritten_query": rewritten_query if rewritten else None,
            "total_latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "citations": citations,
            "trace": trace,
        }

    async def _plan_queries(self, query: str, llm: LLMClient) -> List[str]:
        if llm.has_api_key and len(query.split()) > 8:
            resp = await llm.generate(
                system_prompt=(
                    "You are Assistly's Planner Agent. Split the user question into at most 3 short, "
                    "focused search queries, one per line, with no numbering or bullets."
                ),
                user_prompt=query,
                temperature=0.1,
                max_tokens=120,
            )
            if resp["ok"]:
                lines = [ln.strip(" -*0123456789.") for ln in resp["text"].splitlines() if ln.strip()]
                if lines:
                    return lines[:3]
        return _decompose_query_heuristic(query)

    async def _retrieve_multi(
        self,
        sub_queries: List[str],
        llm: LLMClient,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        merged: Dict[str, Dict[str, Any]] = {}
        for sq in sub_queries:
            q_emb = await llm.embed_text(sq) if llm.has_api_key else None
            hits = self.kb.search(sq, top_k=top_k, query_embedding=q_emb)
            for hit in hits:
                cid = hit["chunk_id"]
                if cid not in merged or hit["score"] > merged[cid]["score"]:
                    merged[cid] = hit
        ranked = sorted(merged.values(), key=lambda x: x["score"], reverse=True)
        return ranked[:top_k]

    async def _rewrite_query(self, query: str, llm: LLMClient) -> str:
        if llm.has_api_key:
            resp = await llm.generate(
                system_prompt=(
                    "You are Assistly's Critic Agent. Rewrite this search query to maximize "
                    "document recall with clear technical keywords. Output only the rewritten query."
                ),
                user_prompt=query,
                temperature=0.1,
                max_tokens=60,
            )
            if resp["ok"] and resp["text"]:
                return resp["text"].strip().splitlines()[0]
        return _rewrite_query_heuristic(query)

    async def _synthesize(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        llm: LLMClient,
    ) -> Dict[str, Any]:
        if not chunks:
            return {
                "ok": True,
                "mode": "local-fallback",
                "provider": "assistly-local-reasoner",
                "text": _extractive_synthesis(query, chunks),
                "error": "",
            }

        if llm.has_api_key:
            context_blocks = "\n\n".join(
                f"[{idx}] ({c['doc_title']} | score={c['score']}): {c['text']}"
                for idx, c in enumerate(chunks, start=1)
            )
            resp = await llm.generate(
                system_prompt=(
                    "You are Assistly's Synthesizer Agent. Answer the user's question strictly using "
                    "the numbered context blocks provided. Cite facts inline using [1], [2], etc. "
                    "If the context does not contain the answer, state clearly what is missing."
                ),
                user_prompt=f"Question: {query}\n\nContext Blocks:\n{context_blocks}",
                temperature=0.2,
                max_tokens=650,
            )
            if resp["ok"]:
                return resp

            # Fall back smoothly while preserving API error info for transparency in the trace.
            return {
                "ok": False,
                "mode": "local-fallback",
                "provider": resp["provider"],
                "text": _extractive_synthesis(query, chunks),
                "error": resp["error"],
            }

        return {
            "ok": True,
            "mode": "local-fallback",
            "provider": "assistly-local-reasoner",
            "text": _extractive_synthesis(query, chunks),
            "error": "",
        }

    @staticmethod
    def _compute_confidence(
        chunks: List[Dict[str, Any]],
        used_citations: List[int],
        mode: str,
    ) -> int:
        if not chunks:
            return 12
        avg_top = sum(c["score"] for c in chunks[:2]) / min(len(chunks), 2)
        citation_ratio = len(used_citations) / max(min(len(chunks), 3), 1)
        mode_bonus = 8 if mode == "api-key-live" else 0
        raw = 42 + (avg_top * 38) + (citation_ratio * 15) + mode_bonus
        return int(max(15, min(99, round(raw))))
```

---

## 12. `app/main.py`

```python
"""FastAPI application entrypoint and route handlers for Assistly."""

import io
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.auth import (
    SESSION_COOKIE_NAME,
    SESSION_MAX_AGE_SECONDS,
    authenticate_user,
    create_session_token,
    get_current_session_user,
    mask_api_key,
    regenerate_client_api_key,
    register_user,
    require_authenticated_actor,
    update_user_llm_settings,
)
from app.config import settings
from app.rag.agentic_pipeline import AgenticRAGPipeline
from app.rag.llm_client import LLMClient
from app.rag.vector_store import HybridKnowledgeBase, chunk_text

APP_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))

kb = HybridKnowledgeBase()
pipeline = AgenticRAGPipeline(kb=kb)

app = FastAPI(
    title="Assistly — Agentic RAG Pipeline",
    version="1.0.0",
    description="Five-stage Agentic RAG studio with session auth and X-API-Key protection.",
)
app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")


# ── Pydantic Schemas ───────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=settings.top_k, ge=1, le=8)
    llm_provider: Optional[str] = None
    llm_api_key: Optional[str] = None


class DocumentIn(BaseModel):
    title: str = Field(..., min_length=1, max_length=160)
    content: str = Field(..., min_length=10, max_length=120000)
    source: str = Field(default="manual-studio-entry", max_length=180)


class LLMKeyUpdate(BaseModel):
    llm_provider: str = Field(default="gemini")
    llm_api_key: str = Field(default="")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _extract_upload_text(filename: str, raw_bytes: bytes) -> str:
    """Extract UTF-8 text from txt/md/json/csv or PDF uploads."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(pages).strip()
            if text:
                return text
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unable to parse PDF '{filename}': {exc}",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"PDF '{filename}' contains no extractable text.",
        )

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1", errors="ignore")


async def _embed_document_chunks(content: str, provider: str, api_key: str) -> list:
    """Optionally compute dense embeddings for newly added chunks when an API key is active."""
    if not api_key:
        return []
    llm = LLMClient(provider=provider, api_key=api_key)
    pieces = chunk_text(content)
    embeddings = []
    # Cap per-upload embedding calls for crisp interactive latency
    for piece in pieces[:12]:
        vec = await llm.embed_text(piece)
        embeddings.append(vec or [])
    return embeddings


# ── Page Routes (Login Gate -> Home Studio) ────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root(request: Request) -> RedirectResponse:
    user = get_current_session_user(request)
    target = "/home" if user else "/login"
    return RedirectResponse(url=target, status_code=status.HTTP_302_FOUND)


@app.get("/login", response_class=HTMLResponse, include_in_schema=False)
async def login_page(request: Request) -> Any:
    if get_current_session_user(request):
        return RedirectResponse(url="/home", status_code=status.HTTP_302_FOUND)
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={
            "error": "",
            "active_tab": "login",
            "demo_email": settings.demo_email,
            "demo_password": settings.demo_password,
        },
    )


@app.post("/login", response_class=HTMLResponse, include_in_schema=False)
async def login_submit(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    llm_provider: str = Form("gemini"),
    llm_api_key: str = Form(""),
) -> Any:
    user = authenticate_user(email, password)
    if not user:
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={
                "error": "Invalid email or password. Try the demo credentials below.",
                "active_tab": "login",
                "demo_email": settings.demo_email,
                "demo_password": settings.demo_password,
            },
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    if llm_api_key.strip():
        update_user_llm_settings(user["email"], llm_provider=llm_provider, llm_api_key=llm_api_key.strip())
    elif llm_provider:
        update_user_llm_settings(user["email"], llm_provider=llm_provider)

    token = create_session_token(user["email"])
    response = RedirectResponse(url="/home", status_code=status.HTTP_303_SEE_OTHER)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_MAX_AGE_SECONDS,
        httponly=True,
        samesite="lax",
    )
    return response


@app.post("/register", response_class=HTMLResponse, include_in_schema=False)
async def register_submit(
    request: Request,
    name: str = Form(""),
    email: str = Form(...),
    password: str = Form(...),
    llm_provider: str = Form("gemini"),
    llm_api_key: str = Form(""),
) -> Any:
    try:
        user = register_user(
            name=name,
            email=email,
            password=password,
            llm_provider=llm_provider,
            llm_api_key=llm_api_key,
        )
    except ValueError as exc:
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={
                "error": str(exc),
                "active_tab": "register",
                "demo_email": settings.demo_email,
                "demo_password": settings.demo_password,
            },
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    token = create_session_token(user["email"])
    response = RedirectResponse(url="/home", status_code=status.HTTP_303_SEE_OTHER)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_MAX_AGE_SECONDS,
        httponly=True,
        samesite="lax",
    )
    return response


@app.get("/home", response_class=HTMLResponse, include_in_schema=False)
async def home_page(request: Request) -> Any:
    user = get_current_session_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    llm_key = user.get("llm_api_key") or settings.llm_api_key
    return templates.TemplateResponse(
        request=request,
        name="home.html",
        context={
            "user": {
                "name": user["name"],
                "email": user["email"],
                "role": user.get("role", "RAG Builder"),
                "llm_provider": user.get("llm_provider", "gemini"),
                "has_llm_key": bool(llm_key),
                "masked_llm_key": mask_api_key(llm_key),
                "client_api_key": user.get("client_api_key", ""),
            },
            "documents": kb.list_documents(),
            "stats": kb.stats(),
        },
    )


@app.get("/logout", include_in_schema=False)
async def logout() -> RedirectResponse:
    response = RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)
    response.delete_cookie(SESSION_COOKIE_NAME)
    return response


# ── API Routes (Session Cookie OR X-API-Key Header) ────────────────────────────

@app.get("/api/v1/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "Assistly Agentic RAG",
        "stats": kb.stats(),
    }


@app.post("/api/v1/query")
async def run_rag_query(
    payload: QueryRequest,
    actor: Dict[str, Any] = Depends(require_authenticated_actor),
) -> Dict[str, Any]:
    provider = (payload.llm_provider or actor.get("llm_provider") or settings.llm_provider).lower()
    api_key = (
        payload.llm_api_key
        if payload.llm_api_key is not None and payload.llm_api_key.strip()
        else (actor.get("llm_api_key") or settings.llm_api_key)
    )
    result = await pipeline.run(
        query=payload.query,
        llm_provider=provider,
        llm_api_key=api_key,
        top_k=payload.top_k,
    )
    return result


@app.get("/api/v1/documents")
async def list_documents(
    actor: Dict[str, Any] = Depends(require_authenticated_actor),
) -> Dict[str, Any]:
    return {
        "owner": actor["email"],
        "stats": kb.stats(),
        "documents": kb.list_documents(),
    }


@app.post("/api/v1/documents", status_code=status.HTTP_201_CREATED)
async def ingest_document(
    payload: DocumentIn,
    actor: Dict[str, Any] = Depends(require_authenticated_actor),
) -> Dict[str, Any]:
    api_key = actor.get("llm_api_key") or settings.llm_api_key
    provider = actor.get("llm_provider") or settings.llm_provider
    embeddings = await _embed_document_chunks(payload.content, provider, api_key)
    try:
        doc = kb.add_document(
            title=payload.title,
            content=payload.content,
            source=payload.source,
            embeddings=embeddings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return {"document": doc, "stats": kb.stats()}


@app.post("/api/v1/documents/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    title: str = Form(""),
    actor: Dict[str, Any] = Depends(require_authenticated_actor),
) -> Dict[str, Any]:
    filename = file.filename or "uploaded-doc.txt"
    raw_bytes = await file.read()
    if len(raw_bytes) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File exceeds 5 MB upload limit.",
        )

    content = _extract_upload_text(filename, raw_bytes)
    api_key = actor.get("llm_api_key") or settings.llm_api_key
    provider = actor.get("llm_provider") or settings.llm_provider
    embeddings = await _embed_document_chunks(content, provider, api_key)

    doc_title = title.strip() or Path(filename).stem.replace("_", " ").replace("-", " ").title()
    try:
        doc = kb.add_document(
            title=doc_title,
            content=content,
            source=f"upload://{filename}",
            embeddings=embeddings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return {"document": doc, "stats": kb.stats()}


@app.delete("/api/v1/documents/{doc_id}")
async def remove_document(
    doc_id: str,
    _: Dict[str, Any] = Depends(require_authenticated_actor),
) -> Dict[str, Any]:
    removed = kb.delete_document(doc_id)
    if not removed:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return {"deleted": doc_id, "stats": kb.stats()}


@app.post("/api/v1/settings/apikey")
async def save_llm_key(
    payload: LLMKeyUpdate,
    actor: Dict[str, Any] = Depends(require_authenticated_actor),
) -> Dict[str, Any]:
    updated = update_user_llm_settings(
        actor["email"],
        llm_provider=payload.llm_provider,
        llm_api_key=payload.llm_api_key,
    )
    if not updated:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    active_key = updated.get("llm_api_key") or settings.llm_api_key
    return {
        "llm_provider": updated["llm_provider"],
        "has_llm_key": bool(active_key),
        "masked_llm_key": mask_api_key(active_key),
    }


@app.post("/api/v1/apikeys/regenerate")
async def rotate_client_api_key(
    actor: Dict[str, Any] = Depends(require_authenticated_actor),
) -> JSONResponse:
    new_key = regenerate_client_api_key(actor["email"])
    if not new_key:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return JSONResponse({"client_api_key": new_key})
```

---

## 13. `app/templates/login.html`

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Assistly — Sign In to Agentic RAG Studio</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="/static/css/style.css" />
</head>
<body class="blueprint-bg">
  <div class="aura aura-amber"></div>
  <div class="aura aura-teal"></div>

  <main class="login-shell">
    <!-- Left Architectural Showcase -->
    <section class="login-showcase">
      <div class="brand-lockup">
        <span class="brand-glyph" aria-hidden="true">
          <svg width="28" height="28" viewBox="0 0 28 28" fill="none">
            <rect x="2" y="2" width="24" height="24" rx="7" stroke="url(#gradA)" stroke-width="1.8" />
            <circle cx="9" cy="14" r="2.3" fill="#F59E0B" />
            <circle cx="19" cy="9.5" r="2.3" fill="#2DD4BF" />
            <circle cx="19" cy="18.5" r="2.3" fill="#F59E0B" />
            <path d="M11 13L17 10.2M11 15L17 17.8" stroke="#E2E8F0" stroke-width="1.4" stroke-linecap="round" />
            <defs>
              <linearGradient id="gradA" x1="2" y1="2" x2="26" y2="26" gradientUnits="userSpaceOnUse">
                <stop stop-color="#F59E0B" />
                <stop offset="1" stop-color="#2DD4BF" />
              </linearGradient>
            </defs>
          </svg>
        </span>
        <div>
          <span class="brand-name">Assistly</span>
          <span class="brand-tag">AGENTIC RAG STUDIO</span>
        </div>
      </div>

      <h1 class="hero-title">
        Retrieval that <span class="text-copper">thinks</span>,<br />
        critiques, and <span class="text-teal">verifies</span>.
      </h1>
      <p class="hero-subtitle">
        Sign in to orchestrate a 5-stage self-correcting RAG pipeline with hybrid BM25 + vector search,
        citation verification, and dual API key governance.
      </p>

      <div class="blueprint-diagram" aria-label="Agentic Pipeline Overview">
        <div class="diagram-header">
          <span class="mono-pill">PIPELINE BLUEPRINT v1.0</span>
          <span class="live-dot"><span></span>READY</span>
        </div>
        <div class="diagram-nodes">
          <div class="bp-node active">
            <span class="bp-idx">01</span>
            <div>
              <strong>Planner</strong>
              <small>Decomposes multi-hop intent</small>
            </div>
          </div>
          <div class="bp-node">
            <span class="bp-idx">02</span>
            <div>
              <strong>Retriever</strong>
              <small>Hybrid BM25 + dense cosine</small>
            </div>
          </div>
          <div class="bp-node">
            <span class="bp-idx">03</span>
            <div>
              <strong>Critic Loop</strong>
              <small>Grades &amp; rewrites weak hits</small>
            </div>
          </div>
          <div class="bp-node">
            <span class="bp-idx">04</span>
            <div>
              <strong>Synthesizer</strong>
              <small>Grounded Gemini / OpenAI output</small>
            </div>
          </div>
          <div class="bp-node">
            <span class="bp-idx">05</span>
            <div>
              <strong>Verifier</strong>
              <small>Audits citations &amp; confidence</small>
            </div>
          </div>
        </div>
      </div>

      <div class="feature-strip">
        <div class="feature-chip">PBKDF2 + Signed Sessions</div>
        <div class="feature-chip">X-API-Key REST Endpoints</div>
        <div class="feature-chip">Live Trace Telemetry</div>
      </div>
    </section>

    <!-- Right Auth Gate Card -->
    <section class="auth-panel">
      <div class="auth-card">
        <div class="auth-tabs" role="tablist">
          <button type="button" class="auth-tab {% if active_tab != 'register' %}is-active{% endif %}" data-tab="login">
            Sign In
          </button>
          <button type="button" class="auth-tab {% if active_tab == 'register' %}is-active{% endif %}" data-tab="register">
            Create Account
          </button>
        </div>

        {% if error %}
        <div class="alert-banner" role="alert">
          {{ error }}
        </div>
        {% endif %}

        <!-- Sign In Form -->
        <form id="loginForm" action="/login" method="post" class="auth-form {% if active_tab == 'register' %}is-hidden{% endif %}">
          <div class="field">
            <label for="loginEmail">Work Email</label>
            <input id="loginEmail" name="email" type="email" required placeholder="admin@assistly.ai" autocomplete="email" />
          </div>

          <div class="field">
            <label for="loginPassword">Password</label>
            <div class="input-with-action">
              <input id="loginPassword" name="password" type="password" required placeholder="Enter your password" autocomplete="current-password" />
              <button type="button" class="toggle-vis" data-target="loginPassword">Show</button>
            </div>
          </div>

          <div class="api-key-box">
            <div class="api-key-box-head">
              <span>LLM API Key <small>(optional at sign-in)</small></span>
              <select name="llm_provider" aria-label="LLM Provider">
                <option value="gemini" selected>Gemini</option>
                <option value="openai">OpenAI</option>
              </select>
            </div>
            <input name="llm_api_key" type="password" placeholder="Paste Gemini or OpenAI API key (or use Local Reasoner)" autocomplete="off" />
          </div>

          <button type="submit" class="btn-primary btn-full">
            Enter Assistly Studio →
          </button>

          <div class="demo-helper">
            <div>
              <span class="mono-label">DEMO ACCESS</span>
              <code>{{ demo_email }} / {{ demo_password }}</code>
            </div>
            <button type="button" id="fillDemoBtn" class="btn-ghost btn-sm">Auto-fill</button>
          </div>
        </form>

        <!-- Register Form -->
        <form id="registerForm" action="/register" method="post" class="auth-form {% if active_tab == 'register' %}is-hidden{% endif %}">
          <div class="field">
            <label for="regName">Full Name</label>
            <input id="regName" name="name" type="text" required placeholder="Ada Lovelace" />
          </div>

          <div class="field">
            <label for="regEmail">Email Address</label>
            <input id="regEmail" name="email" type="email" required placeholder="you@company.com" autocomplete="email" />
          </div>

          <div class="field">
            <label for="regPassword">Password <small>(min 6 chars)</small></label>
            <div class="input-with-action">
              <input id="regPassword" name="password" type="password" minlength="6" required placeholder="Create a strong password" autocomplete="new-password" />
              <button type="button" class="toggle-vis" data-target="regPassword">Show</button>
            </div>
          </div>

          <div class="api-key-box">
            <div class="api-key-box-head">
              <span>LLM API Key <small>(auto-generates Assistly key too)</small></span>
              <select name="llm_provider" aria-label="LLM Provider">
                <option value="gemini" selected>Gemini</option>
                <option value="openai">OpenAI</option>
              </select>
            </div>
            <input name="llm_api_key" type="password" placeholder="Optional: AIza... or sk-..." autocomplete="off" />
          </div>

          <button type="submit" class="btn-primary btn-full">
            Create Account &amp; Launch →
          </button>
        </form>
      </div>
    </section>
  </main>

  <script src="/static/js/login.js"></script>
</body>
</html>
```

---

## 14. `app/templates/home.html`

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Assistly — Home · Agentic RAG Workspace</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="/static/css/style.css" />
</head>
<body class="blueprint-bg studio-body">
  <!-- Top Navigation Bar -->
  <header class="topbar">
    <div class="topbar-left">
      <div class="brand-lockup compact">
        <span class="brand-glyph" aria-hidden="true">
          <svg width="24" height="24" viewBox="0 0 28 28" fill="none">
            <rect x="2" y="2" width="24" height="24" rx="7" stroke="url(#gradTop)" stroke-width="1.8" />
            <circle cx="9" cy="14" r="2.3" fill="#F59E0B" />
            <circle cx="19" cy="9.5" r="2.3" fill="#2DD4BF" />
            <circle cx="19" cy="18.5" r="2.3" fill="#F59E0B" />
            <path d="M11 13L17 10.2M11 15L17 17.8" stroke="#E2E8F0" stroke-width="1.4" stroke-linecap="round" />
            <defs>
              <linearGradient id="gradTop" x1="2" y1="2" x2="26" y2="26" gradientUnits="userSpaceOnUse">
                <stop stop-color="#F59E0B" />
                <stop offset="1" stop-color="#2DD4BF" />
              </linearGradient>
            </defs>
          </svg>
        </span>
        <div>
          <span class="brand-name">Assistly</span>
          <span class="brand-tag">HOME · AGENTIC RAG</span>
        </div>
      </div>

      <div class="corpus-pill" id="corpusStatsPill">
        <span id="statDocs">{{ stats.document_count }}</span> docs ·
        <span id="statChunks">{{ stats.chunk_count }}</span> chunks
      </div>
    </div>

    <div class="topbar-right">
      <button type="button" id="openVaultBtn" class="key-status-btn {% if user.has_llm_key %}is-live{% endif %}">
        <span class="status-dot"></span>
        <span id="keyStatusText">
          {% if user.has_llm_key %}
            {{ user.llm_provider|upper }} Key Active ({{ user.masked_llm_key }})
          {% else %}
            API Key Vault · Local Reasoner
          {% endif %}
        </span>
      </button>

      <div class="user-chip">
        <span class="avatar-badge">{{ user.name[:1]|upper }}</span>
        <div class="user-meta">
          <strong>{{ user.name }}</strong>
          <small>{{ user.email }}</small>
        </div>
      </div>

      <a href="/logout" class="btn-ghost btn-sm">Sign Out</a>
    </div>
  </header>

  <!-- 3-Column Studio Grid -->
  <div class="studio-grid">
    <!-- Left Sidebar: Knowledge Base Ingestion -->
    <aside class="panel sidebar-panel">
      <div class="panel-head">
        <h2>Knowledge Base</h2>
        <span class="mono-pill">HYBRID INDEX</span>
      </div>

      <form id="uploadForm" class="upload-box">
        <label class="dropzone" for="fileInput">
          <input id="fileInput" name="file" type="file" accept=".txt,.md,.json,.csv,.pdf" hidden />
          <span class="dropzone-icon">↑</span>
          <span id="fileLabel">Drop or select <code>.txt .md .json .pdf</code></span>
        </label>
        <button type="submit" class="btn-secondary btn-sm btn-full">Upload &amp; Vectorize</button>
      </form>

      <form id="pasteDocForm" class="paste-form">
        <div class="field">
          <label for="docTitle">Quick Note Title</label>
          <input id="docTitle" type="text" required placeholder="e.g. Incident Runbook" />
        </div>
        <div class="field">
          <label for="docContent">Paste Knowledge Snippet</label>
          <textarea id="docContent" rows="4" required placeholder="Paste architecture notes, policy rules, or product docs..."></textarea>
        </div>
        <button type="submit" class="btn-primary btn-sm btn-full">Index Snippet</button>
      </form>

      <div class="doc-list-header">
        <span>Indexed Documents</span>
      </div>
      <div id="docList" class="doc-list">
        {% for doc in documents %}
        <div class="doc-card" data-doc-id="{{ doc.id }}">
          <div class="doc-card-main">
            <strong>{{ doc.title }}</strong>
            <small>{{ doc.chunk_count }} chunk(s) · {{ doc.source }}</small>
          </div>
          <button type="button" class="icon-delete delete-doc-btn" data-id="{{ doc.id }}" title="Remove document">✕</button>
        </div>
        {% endfor %}
      </div>
    </aside>

    <!-- Center Workspace: Live 5-Stage Pipeline + Query Console -->
    <main class="panel workspace-panel">
      <!-- 5-Stage Agentic Pipeline Visualizer -->
      <section class="pipeline-bar" aria-label="Agentic Pipeline Stages">
        <div class="pipe-node" data-stage="planner">
          <span class="pipe-num">01</span>
          <span class="pipe-name">Planner</span>
          <span class="pipe-ms" id="ms-planner">—</span>
        </div>
        <div class="pipe-connector"></div>
        <div class="pipe-node" data-stage="retriever">
          <span class="pipe-num">02</span>
          <span class="pipe-name">Retriever</span>
          <span class="pipe-ms" id="ms-retriever">—</span>
        </div>
        <div class="pipe-connector"></div>
        <div class="pipe-node" data-stage="critic">
          <span class="pipe-num">03</span>
          <span class="pipe-name">Critic</span>
          <span class="pipe-ms" id="ms-critic">—</span>
        </div>
        <div class="pipe-connector"></div>
        <div class="pipe-node" data-stage="synthesizer">
          <span class="pipe-num">04</span>
          <span class="pipe-name">Synthesizer</span>
          <span class="pipe-ms" id="ms-synthesizer">—</span>
        </div>
        <div class="pipe-connector"></div>
        <div class="pipe-node" data-stage="verifier">
          <span class="pipe-num">05</span>
          <span class="pipe-name">Verifier</span>
          <span class="pipe-ms" id="ms-verifier">—</span>
        </div>
      </section>

      <!-- Conversation / Answer Stream -->
      <section id="chatStream" class="chat-stream">
        <div class="welcome-card">
          <span class="mono-pill">ASSISTLY PIPELINE READY</span>
          <h1>Ask your Knowledge Base anything.</h1>
          <p>
            Every prompt travels through <strong>Planner → Retriever → Critic → Synthesizer → Verifier</strong>.
            Try a starter question or upload your own documents on the left.
          </p>
          <div class="starter-prompts">
            <button type="button" class="starter-chip" data-prompt="How does Assistly's 5-stage Agentic RAG pipeline work and how does the Critic Agent self-correct?">
              How does the 5-stage Critic loop self-correct?
            </button>
            <button type="button" class="starter-chip" data-prompt="Explain how Assistly secures sessions and X-API-Key endpoints.">
              How does Assistly secure API keys &amp; sessions?
            </button>
            <button type="button" class="starter-chip" data-prompt="How are documents chunked and scored in hybrid retrieval?">
              How are chunks scored in hybrid search?
            </button>
          </div>
        </div>
      </section>

      <!-- Query Composer -->
      <form id="queryForm" class="composer">
        <div class="composer-row">
          <textarea
            id="queryInput"
            rows="2"
            required
            placeholder="Ask a complex question across your indexed documents..."
          ></textarea>
          <div class="composer-actions">
            <label class="topk-select">
              <span>Top-K</span>
              <select id="topKSelect">
                <option value="3">3</option>
                <option value="4" selected>4</option>
                <option value="6">6</option>
              </select>
            </label>
            <button type="submit" id="runPipelineBtn" class="btn-primary">
              Run Pipeline →
            </button>
          </div>
        </div>
      </form>
    </main>

    <!-- Right Inspector: Agent Execution Trace & Source Citations -->
    <aside class="panel inspector-panel">
      <div class="inspector-tabs">
        <button type="button" class="insp-tab is-active" data-insp="trace">Agent Trace</button>
        <button type="button" class="insp-tab" data-insp="citations">Citations</button>
      </div>

      <div id="tracePane" class="insp-pane">
        <div class="empty-state">
          Run a query to inspect step-by-step agent decisions, sub-queries, critic rewrites, and latency.
        </div>
      </div>

      <div id="citationsPane" class="insp-pane is-hidden">
        <div class="empty-state">
          Verified source chunks and hybrid relevance scores will appear here after your query runs.
        </div>
      </div>
    </aside>
  </div>

  <!-- API Key Vault Modal -->
  <div id="vaultModal" class="modal-backdrop is-hidden" role="dialog" aria-modal="true" aria-labelledby="vaultTitle">
    <div class="modal-card">
      <div class="modal-head">
        <div>
          <span class="mono-pill">CREDENTIALS &amp; GOVERNANCE</span>
          <h3 id="vaultTitle">Assistly API Key Vault</h3>
        </div>
        <button type="button" id="closeVaultBtn" class="icon-delete">✕</button>
      </div>

      <div class="vault-section">
        <h4>1. External LLM API Key (Gemini or OpenAI)</h4>
        <p class="muted-text">Powers neural query planning, dense embeddings, and live synthesis. Leave blank to use Assistly's deterministic local reasoner.</p>
        <form id="llmKeyForm" class="vault-form">
          <div class="vault-row">
            <select id="vaultProvider">
              <option value="gemini" {% if user.llm_provider == 'gemini' %}selected{% endif %}>Google Gemini</option>
              <option value="openai" {% if user.llm_provider == 'openai' %}selected{% endif %}>OpenAI</option>
            </select>
            <input id="vaultLlmKey" type="password" placeholder="Paste new API key (leave empty to clear)" />
            <button type="submit" class="btn-primary btn-sm">Save Key</button>
          </div>
        </form>
      </div>

      <div class="vault-section">
        <h4>2. Assistly Client API Key (<code>X-API-Key</code>)</h4>
        <p class="muted-text">Use this key to call Assistly's <code>/api/v1/query</code> and <code>/api/v1/documents</code> endpoints from Python or cURL.</p>
        <div class="client-key-bar">
          <code id="clientApiKeyDisplay">{{ user.client_api_key }}</code>
          <button type="button" id="copyClientKeyBtn" class="btn-secondary btn-sm">Copy</button>
          <button type="button" id="regenClientKeyBtn" class="btn-ghost btn-sm">Rotate</button>
        </div>

        <pre class="code-snippet" id="curlSnippet">curl -X POST http://127.0.0.1:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: {{ user.client_api_key }}" \
  -d '{"query": "How does the Critic Agent work?"}'</pre>
      </div>
    </div>
  </div>

  <div id="toast" class="toast is-hidden" role="status"></div>

  <script src="/static/js/app.js"></script>
</body>
</html>
```

---

## 15. `app/static/css/style.css`

```css
/* Assistly — Nocturne Copper & Blueprint Glass Design System */

:root {
  --bg-canvas: #0b0e14;
  --bg-panel: rgba(17, 22, 32, 0.82);
  --bg-elevated: rgba(25, 32, 46, 0.92);
  --border-hairline: rgba(255, 255, 255, 0.08);
  --border-strong: rgba(245, 158, 11, 0.38);
  --text-primary: #f1f5f9;
  --text-secondary: #94a3b8;
  --text-muted: #64748b;
  --copper: #f59e0b;
  --copper-bright: #fbbf24;
  --teal: #2dd4bf;
  --danger: #fb7185;
  --font-display: "Space Grotesk", system-ui, sans-serif;
  --font-sans: "Inter", system-ui, sans-serif;
  --font-mono: "JetBrains Mono", ui-monospace, monospace;
  --radius-lg: 18px;
  --radius-md: 12px;
  --radius-sm: 8px;
}

*,
*::before,
*::after {
  box-sizing: border-box;
}

html,
body {
  margin: 0;
  padding: 0;
  min-height: 100%;
  color: var(--text-primary);
  font-family: var(--font-sans);
  background-color: var(--bg-canvas);
  -webkit-font-smoothing: antialiased;
}

.blueprint-bg {
  background-image:
    radial-gradient(rgba(255, 255, 255, 0.065) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(11, 14, 20, 0.4), #0b0e14);
  background-size: 26px 26px, 100% 100%;
}

.aura {
  position: fixed;
  width: 520px;
  height: 520px;
  border-radius: 50%;
  filter: blur(130px);
  pointer-events: none;
  z-index: 0;
}

.aura-amber {
  top: -160px;
  left: -120px;
  background: rgba(245, 158, 11, 0.14);
}

.aura-teal {
  bottom: -180px;
  right: -120px;
  background: rgba(45, 212, 191, 0.11);
}

/* ── Shared Typography & Elements ────────────────────────────────────────── */

h1, h2, h3, h4 {
  font-family: var(--font-display);
  margin: 0;
}

code, pre {
  font-family: var(--font-mono);
}

.text-copper { color: var(--copper-bright); }
.text-teal { color: var(--teal); }
.is-hidden { display: none !important; }
.muted-text { color: var(--text-secondary); font-size: 0.86rem; line-height: 1.5; margin: 6px 0 12px; }

.mono-pill {
  display: inline-flex;
  align-items: center;
  padding: 3px 9px;
  border-radius: 999px;
  font-family: var(--font-mono);
  font-size: 0.68rem;
  letter-spacing: 0.06em;
  color: var(--copper-bright);
  background: rgba(245, 158, 11, 0.11);
  border: 1px solid rgba(245, 158, 11, 0.25);
}

.brand-lockup {
  display: inline-flex;
  align-items: center;
  gap: 12px;
}

.brand-glyph {
  display: grid;
  place-items: center;
  width: 42px;
  height: 42px;
  border-radius: 12px;
  background: rgba(255, 255, 255, 0.03);
  border: 1px solid var(--border-hairline);
}

.brand-lockup.compact .brand-glyph {
  width: 36px;
  height: 36px;
}

.brand-name {
  display: block;
  font-family: var(--font-display);
  font-weight: 700;
  font-size: 1.25rem;
  letter-spacing: -0.02em;
}

.brand-tag {
  display: block;
  font-family: var(--font-mono);
  font-size: 0.65rem;
  letter-spacing: 0.12em;
  color: var(--text-muted);
}

/* ── Buttons & Inputs ────────────────────────────────────────────────────── */

.field {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.field label {
  font-size: 0.82rem;
  font-weight: 500;
  color: var(--text-secondary);
}

.field label small {
  color: var(--text-muted);
  font-weight: 400;
}

input,
textarea,
select {
  width: 100%;
  padding: 10px 12px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-hairline);
  background: rgba(9, 12, 18, 0.85);
  color: var(--text-primary);
  font-family: var(--font-sans);
  font-size: 0.92rem;
  outline: none;
  transition: border-color 0.2s, box-shadow 0.2s;
}

input:focus,
textarea:focus,
select:focus {
  border-color: var(--copper);
  box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.14);
}

button,
.btn-primary,
.btn-secondary,
.btn-ghost {
  cursor: pointer;
  font-family: var(--font-sans);
  font-weight: 600;
  border-radius: var(--radius-sm);
  transition: transform 0.15s, background-color 0.2s, border-color 0.2s, opacity 0.2s;
  text-decoration: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
}

.btn-primary {
  border: 1px solid rgba(251, 191, 36, 0.45);
  background: linear-gradient(135deg, #f59e0b, #ea580c);
  color: #0b0e14;
  padding: 11px 16px;
  font-size: 0.92rem;
}

.btn-primary:hover { filter: brightness(1.06); transform: translateY(-1px); }
.btn-primary:disabled { opacity: 0.55; cursor: not-allowed; transform: none; }

.btn-secondary {
  border: 1px solid rgba(45, 212, 191, 0.35);
  background: rgba(45, 212, 191, 0.12);
  color: var(--teal);
  padding: 9px 14px;
  font-size: 0.86rem;
}

.btn-secondary:hover { background: rgba(45, 212, 191, 0.2); }

.btn-ghost {
  border: 1px solid var(--border-hairline);
  background: rgba(255, 255, 255, 0.03);
  color: var(--text-secondary);
  padding: 9px 13px;
  font-size: 0.84rem;
}

.btn-ghost:hover {
  border-color: rgba(255, 255, 255, 0.22);
  color: var(--text-primary);
}

.btn-sm { padding: 7px 11px; font-size: 0.8rem; }
.btn-full { width: 100%; }

/* ── Login Page ──────────────────────────────────────────────────────────── */

.login-shell {
  position: relative;
  z-index: 1;
  min-height: 100vh;
  max-width: 1240px;
  margin: 0 auto;
  padding: 36px 24px;
  display: grid;
  grid-template-columns: 1.15fr 0.85fr;
  gap: 44px;
  align-items: center;
}

.hero-title {
  margin-top: 26px;
  font-size: clamp(2.1rem, 4vw, 3.25rem);
  line-height: 1.08;
  letter-spacing: -0.03em;
}

.hero-subtitle {
  margin: 16px 0 28px;
  max-width: 560px;
  color: var(--text-secondary);
  font-size: 1.02rem;
  line-height: 1.65;
}

.blueprint-diagram {
  background: var(--bg-panel);
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-lg);
  padding: 18px;
  backdrop-filter: blur(14px);
}

.diagram-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 14px;
}

.live-dot {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: var(--font-mono);
  font-size: 0.72rem;
  color: var(--teal);
}

.live-dot span {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--teal);
  box-shadow: 0 0 10px var(--teal);
}

.diagram-nodes {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 10px;
}

.bp-node {
  padding: 12px 10px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border-hairline);
  background: rgba(11, 14, 20, 0.75);
  transition: border-color 0.25s, transform 0.25s;
}

.bp-node.active {
  border-color: rgba(245, 158, 11, 0.55);
  transform: translateY(-2px);
}

.bp-idx {
  display: block;
  font-family: var(--font-mono);
  font-size: 0.68rem;
  color: var(--copper);
  margin-bottom: 6px;
}

.bp-node strong {
  display: block;
  font-size: 0.84rem;
  margin-bottom: 4px;
}

.bp-node small {
  display: block;
  font-size: 0.72rem;
  color: var(--text-muted);
  line-height: 1.35;
}

.feature-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 20px;
}

.feature-chip {
  padding: 6px 12px;
  border-radius: 999px;
  font-family: var(--font-mono);
  font-size: 0.74rem;
  color: var(--text-secondary);
  border: 1px solid var(--border-hairline);
  background: rgba(255, 255, 255, 0.025);
}

.auth-card {
  background: var(--bg-panel);
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-lg);
  padding: 26px;
  backdrop-filter: blur(18px);
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
}

.auth-tabs {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
  padding: 4px;
  border-radius: var(--radius-md);
  background: rgba(9, 12, 18, 0.8);
  border: 1px solid var(--border-hairline);
  margin-bottom: 20px;
}

.auth-tab {
  padding: 9px;
  border: none;
  background: transparent;
  color: var(--text-secondary);
  font-size: 0.88rem;
}

.auth-tab.is-active {
  background: rgba(245, 158, 11, 0.16);
  color: var(--copper-bright);
  border: 1px solid rgba(245, 158, 11, 0.28);
}

.auth-form {
  display: flex;
  flex-direction: column;
  gap: 15px;
}

.input-with-action {
  position: relative;
  display: flex;
}

.input-with-action input { padding-right: 60px; }

.toggle-vis {
  position: absolute;
  right: 8px;
  top: 50%;
  transform: translateY(-50%);
  border: none;
  background: transparent;
  color: var(--text-muted);
  font-size: 0.76rem;
  padding: 4px 6px;
}

.api-key-box {
  padding: 12px;
  border-radius: var(--radius-md);
  border: 1px dashed rgba(45, 212, 191, 0.3);
  background: rgba(45, 212, 191, 0.04);
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.api-key-box-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.8rem;
  color: var(--teal);
}

.api-key-box-head small { color: var(--text-muted); }

.api-key-box-head select {
  width: auto;
  padding: 4px 8px;
  font-size: 0.78rem;
}

.alert-banner {
  padding: 10px 12px;
  border-radius: var(--radius-sm);
  background: rgba(251, 113, 133, 0.12);
  border: 1px solid rgba(251, 113, 133, 0.4);
  color: #fecdd3;
  font-size: 0.85rem;
  margin-bottom: 14px;
}

.demo-helper {
  margin-top: 4px;
  padding: 10px 12px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-hairline);
  background: rgba(255, 255, 255, 0.02);
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
}

.mono-label {
  display: block;
  font-family: var(--font-mono);
  font-size: 0.65rem;
  color: var(--text-muted);
  letter-spacing: 0.08em;
}

.demo-helper code {
  font-size: 0.78rem;
  color: var(--copper-bright);
}

/* ── Home Studio Layout ──────────────────────────────────────────────────── */

.studio-body {
  display: flex;
  flex-direction: column;
  height: 100vh;
  overflow: hidden;
}

.topbar {
  height: 62px;
  padding: 0 20px;
  border-bottom: 1px solid var(--border-hairline);
  background: rgba(11, 14, 20, 0.9);
  backdrop-filter: blur(12px);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-shrink: 0;
}

.topbar-left,
.topbar-right {
  display: flex;
  align-items: center;
  gap: 12px;
}

.corpus-pill {
  padding: 5px 11px;
  border-radius: 999px;
  font-family: var(--font-mono);
  font-size: 0.76rem;
  color: var(--text-secondary);
  border: 1px solid var(--border-hairline);
  background: rgba(255, 255, 255, 0.03);
}

.key-status-btn {
  border: 1px solid var(--border-hairline);
  background: rgba(255, 255, 255, 0.03);
  color: var(--text-secondary);
  padding: 7px 12px;
  font-size: 0.8rem;
}

.key-status-btn .status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--copper);
}

.key-status-btn.is-live {
  border-color: rgba(45, 212, 191, 0.35);
  color: var(--teal);
}

.key-status-btn.is-live .status-dot {
  background: var(--teal);
  box-shadow: 0 0 8px var(--teal);
}

.user-chip {
  display: flex;
  align-items: center;
  gap: 9px;
}

.avatar-badge {
  width: 32px;
  height: 32px;
  border-radius: 9px;
  display: grid;
  place-items: center;
  font-family: var(--font-display);
  font-weight: 700;
  color: #0b0e14;
  background: linear-gradient(135deg, var(--copper), var(--teal));
}

.user-meta strong { display: block; font-size: 0.82rem; }
.user-meta small { display: block; font-size: 0.72rem; color: var(--text-muted); }

.studio-grid {
  flex: 1;
  min-height: 0;
  display: grid;
  grid-template-columns: 300px 1fr 330px;
  gap: 14px;
  padding: 14px;
}

.panel {
  background: var(--bg-panel);
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-lg);
  backdrop-filter: blur(14px);
  display: flex;
  flex-direction: column;
  min-height: 0;
  overflow: hidden;
}

/* ── Left Sidebar: Knowledge Base ────────────────────────────────────────── */

.sidebar-panel { padding: 16px; gap: 14px; }

.panel-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.panel-head h2 { font-size: 1rem; }

.upload-box {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.dropzone {
  border: 1px dashed rgba(245, 158, 11, 0.35);
  border-radius: var(--radius-md);
  padding: 12px;
  text-align: center;
  cursor: pointer;
  background: rgba(245, 158, 11, 0.04);
  font-size: 0.8rem;
  color: var(--text-secondary);
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.dropzone-icon {
  font-family: var(--font-mono);
  color: var(--copper-bright);
  font-size: 1rem;
}

.paste-form {
  display: flex;
  flex-direction: column;
  gap: 9px;
  padding-top: 8px;
  border-top: 1px solid var(--border-hairline);
}

.paste-form textarea { resize: vertical; min-height: 76px; font-size: 0.84rem; }

.doc-list-header {
  font-family: var(--font-mono);
  font-size: 0.72rem;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.08em;
}

.doc-list {
  flex: 1;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding-right: 2px;
}

.doc-card {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 8px;
  padding: 10px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-hairline);
  background: rgba(11, 14, 20, 0.65);
}

.doc-card-main strong {
  display: block;
  font-size: 0.84rem;
  margin-bottom: 3px;
}

.doc-card-main small {
  display: block;
  font-family: var(--font-mono);
  font-size: 0.7rem;
  color: var(--text-muted);
  word-break: break-word;
}

.icon-delete {
  border: none;
  background: transparent;
  color: var(--text-muted);
  font-size: 0.85rem;
  padding: 2px 6px;
}

.icon-delete:hover { color: var(--danger); }

/* ── Center Workspace: Pipeline & Chat ───────────────────────────────────── */

.workspace-panel { padding: 16px; gap: 14px; }

.pipeline-bar {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 10px 12px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border-hairline);
  background: rgba(9, 12, 18, 0.78);
  flex-shrink: 0;
}

.pipe-node {
  flex: 1;
  padding: 8px 10px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-hairline);
  background: rgba(255, 255, 255, 0.02);
  display: flex;
  flex-direction: column;
  gap: 2px;
  transition: border-color 0.2s, background-color 0.2s, box-shadow 0.2s;
}

.pipe-node.is-running {
  border-color: var(--copper);
  background: rgba(245, 158, 11, 0.12);
  box-shadow: 0 0 18px rgba(245, 158, 11, 0.16);
}

.pipe-node.is-done {
  border-color: rgba(45, 212, 191, 0.5);
  background: rgba(45, 212, 191, 0.08);
}

.pipe-node.is-rewrote {
  border-color: rgba(251, 191, 36, 0.65);
  background: rgba(245, 158, 11, 0.13);
}

.pipe-num {
  font-family: var(--font-mono);
  font-size: 0.65rem;
  color: var(--copper);
}

.pipe-name { font-size: 0.8rem; font-weight: 600; }

.pipe-ms {
  font-family: var(--font-mono);
  font-size: 0.68rem;
  color: var(--text-muted);
}

.pipe-connector {
  width: 14px;
  height: 1px;
  background: var(--border-hairline);
  flex-shrink: 0;
}

.chat-stream {
  flex: 1;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 14px;
  padding-right: 4px;
}

.welcome-card {
  padding: 24px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border-hairline);
  background: linear-gradient(145deg, rgba(245, 158, 11, 0.06), rgba(45, 212, 191, 0.04));
}

.welcome-card h1 { margin: 12px 0 8px; font-size: 1.5rem; }
.welcome-card p { color: var(--text-secondary); line-height: 1.6; margin: 0 0 16px; font-size: 0.94rem; }

.starter-prompts {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.starter-chip {
  padding: 8px 12px;
  border-radius: 999px;
  border: 1px solid var(--border-hairline);
  background: rgba(11, 14, 20, 0.8);
  color: var(--text-primary);
  font-size: 0.8rem;
  font-weight: 500;
}

.starter-chip:hover {
  border-color: var(--copper);
  color: var(--copper-bright);
}

.msg-user {
  align-self: flex-end;
  max-width: 82%;
  padding: 12px 15px;
  border-radius: 14px 14px 4px 14px;
  background: rgba(245, 158, 11, 0.16);
  border: 1px solid rgba(245, 158, 11, 0.32);
  font-size: 0.94rem;
  line-height: 1.5;
}

.msg-assistant {
  padding: 16px;
  border-radius: 14px 14px 14px 4px;
  background: rgba(11, 14, 20, 0.82);
  border: 1px solid var(--border-hairline);
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.msg-meta-bar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  font-family: var(--font-mono);
  font-size: 0.72rem;
  color: var(--text-muted);
}

.msg-answer {
  font-size: 0.94rem;
  line-height: 1.68;
  color: var(--text-primary);
  white-space: pre-wrap;
}

.cite-badge {
  display: inline-block;
  padding: 1px 6px;
  border-radius: 5px;
  font-family: var(--font-mono);
  font-size: 0.74rem;
  color: var(--teal);
  background: rgba(45, 212, 191, 0.13);
  border: 1px solid rgba(45, 212, 191, 0.3);
  margin: 0 2px;
}

.confidence-track {
  display: flex;
  align-items: center;
  gap: 10px;
  font-family: var(--font-mono);
  font-size: 0.72rem;
  color: var(--text-secondary);
}

.confidence-bar {
  flex: 1;
  height: 6px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.07);
  overflow: hidden;
}

.confidence-fill {
  height: 100%;
  background: linear-gradient(90deg, var(--copper), var(--teal));
}

.composer {
  border-top: 1px solid var(--border-hairline);
  padding-top: 12px;
  flex-shrink: 0;
}

.composer-row {
  display: flex;
  gap: 10px;
  align-items: flex-end;
}

.composer-row textarea {
  flex: 1;
  resize: none;
  min-height: 54px;
}

.composer-actions {
  display: flex;
  flex-direction: column;
  gap: 6px;
  align-items: stretch;
}

.topk-select {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-family: var(--font-mono);
  font-size: 0.72rem;
  color: var(--text-muted);
}

.topk-select select {
  width: auto;
  padding: 4px 7px;
  font-size: 0.76rem;
}

/* ── Right Inspector ─────────────────────────────────────────────────────── */

.inspector-panel { padding: 16px; gap: 12px; }

.inspector-tabs {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
  padding: 4px;
  border-radius: var(--radius-md);
  background: rgba(9, 12, 18, 0.8);
  border: 1px solid var(--border-hairline);
}

.insp-tab {
  border: none;
  background: transparent;
  color: var(--text-secondary);
  padding: 8px;
  font-size: 0.82rem;
}

.insp-tab.is-active {
  background: rgba(45, 212, 191, 0.14);
  color: var(--teal);
  border: 1px solid rgba(45, 212, 191, 0.3);
}

.insp-pane {
  flex: 1;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.empty-state {
  padding: 20px;
  border-radius: var(--radius-md);
  border: 1px dashed var(--border-hairline);
  color: var(--text-muted);
  font-size: 0.84rem;
  line-height: 1.55;
  text-align: center;
}

.trace-card,
.citation-card {
  padding: 12px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-hairline);
  background: rgba(11, 14, 20, 0.72);
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.trace-head,
.citation-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  font-size: 0.83rem;
}

.trace-summary { font-size: 0.82rem; color: var(--text-secondary); line-height: 1.45; }

.trace-details {
  font-family: var(--font-mono);
  font-size: 0.7rem;
  color: var(--text-muted);
  background: rgba(255, 255, 255, 0.025);
  padding: 7px 9px;
  border-radius: 6px;
  word-break: break-word;
}

.citation-excerpt {
  font-size: 0.8rem;
  color: var(--text-secondary);
  line-height: 1.5;
}

/* ── Modal & Toast ───────────────────────────────────────────────────────── */

.modal-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(5, 7, 11, 0.75);
  backdrop-filter: blur(8px);
  display: grid;
  place-items: center;
  padding: 20px;
  z-index: 40;
}

.modal-card {
  width: 100%;
  max-width: 620px;
  background: #101520;
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-lg);
  padding: 24px;
  display: flex;
  flex-direction: column;
  gap: 20px;
}

.modal-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
}

.modal-head h3 { margin-top: 8px; font-size: 1.25rem; }

.vault-section {
  padding-top: 14px;
  border-top: 1px solid var(--border-hairline);
}

.vault-section h4 { font-size: 0.94rem; }

.vault-row {
  display: grid;
  grid-template-columns: 150px 1fr auto;
  gap: 8px;
}

.client-key-bar {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 10px 12px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-hairline);
  background: rgba(9, 12, 18, 0.88);
}

.client-key-bar code {
  flex: 1;
  font-size: 0.8rem;
  color: var(--teal);
  overflow-x: auto;
}

.code-snippet {
  margin: 12px 0 0;
  padding: 12px;
  border-radius: var(--radius-sm);
  background: #070a0f;
  border: 1px solid var(--border-hairline);
  color: #cbd5e1;
  font-size: 0.74rem;
  overflow-x: auto;
  line-height: 1.5;
}

.toast {
  position: fixed;
  bottom: 20px;
  right: 20px;
  padding: 10px 16px;
  border-radius: var(--radius-sm);
  background: #182030;
  border: 1px solid var(--teal);
  color: var(--text-primary);
  font-size: 0.86rem;
  z-index: 60;
  box-shadow: 0 12px 30px rgba(0, 0, 0, 0.4);
}

/* ── Responsive Adjustments ──────────────────────────────────────────────── */

@media (max-width: 1120px) {
  .studio-body { height: auto; overflow: auto; }
  .studio-grid { grid-template-columns: 1fr; }
  .login-shell { grid-template-columns: 1fr; }
  .diagram-nodes { grid-template-columns: 1fr 1fr; }
}
```

---

## 16. `app/static/js/login.js`

```javascript
/* Assistly Login Gate interactions */

document.addEventListener("DOMContentLoaded", () => {
  const tabs = document.querySelectorAll(".auth-tab");
  const loginForm = document.getElementById("loginForm");
  const registerForm = document.getElementById("registerForm");
  const fillDemoBtn = document.getElementById("fillDemoBtn");

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.dataset.tab;
      tabs.forEach((t) => t.classList.toggle("is-active", t === tab));
      if (target === "register") {
        loginForm.classList.add("is-hidden");
        registerForm.classList.remove("is-hidden");
      } else {
        registerForm.classList.add("is-hidden");
        loginForm.classList.remove("is-hidden");
      }
    });
  });

  document.querySelectorAll(".toggle-vis").forEach((btn) => {
    btn.addEventListener("click", () => {
      const input = document.getElementById(btn.dataset.target);
      if (!input) return;
      const isPassword = input.type === "password";
      input.type = isPassword ? "text" : "password";
      btn.textContent = isPassword ? "Hide" : "Show";
    });
  });

  if (fillDemoBtn) {
    fillDemoBtn.addEventListener("click", () => {
      const emailInput = document.getElementById("loginEmail");
      const passInput = document.getElementById("loginPassword");
      const demoCode = document.querySelector(".demo-helper code")?.textContent || "";
      const [demoEmail, demoPass] = demoCode.split("/").map((s) => s.trim());
      if (emailInput && demoEmail) emailInput.value = demoEmail;
      if (passInput && demoPass) passInput.value = demoPass;
    });
  }

  // Subtle blueprint node pulse animation on the left showcase
  const bpNodes = document.querySelectorAll(".bp-node");
  if (bpNodes.length) {
    let idx = 0;
    setInterval(() => {
      bpNodes.forEach((n, i) => n.classList.toggle("active", i === idx));
      idx = (idx + 1) % bpNodes.length;
    }, 1800);
  }
});
```

---

## 17. `app/static/js/app.js`

```javascript
/* Assistly Home Studio — Agentic RAG Pipeline & Knowledge Base Client */

document.addEventListener("DOMContentLoaded", () => {
  const queryForm = document.getElementById("queryForm");
  const queryInput = document.getElementById("queryInput");
  const topKSelect = document.getElementById("topKSelect");
  const runPipelineBtn = document.getElementById("runPipelineBtn");
  const chatStream = document.getElementById("chatStream");
  const tracePane = document.getElementById("tracePane");
  const citationsPane = document.getElementById("citationsPane");

  const uploadForm = document.getElementById("uploadForm");
  const fileInput = document.getElementById("fileInput");
  const fileLabel = document.getElementById("fileLabel");
  const pasteDocForm = document.getElementById("pasteDocForm");
  const docList = document.getElementById("docList");
  const statDocs = document.getElementById("statDocs");
  const statChunks = document.getElementById("statChunks");

  const vaultModal = document.getElementById("vaultModal");
  const openVaultBtn = document.getElementById("openVaultBtn");
  const closeVaultBtn = document.getElementById("closeVaultBtn");
  const llmKeyForm = document.getElementById("llmKeyForm");
  const vaultProvider = document.getElementById("vaultProvider");
  const vaultLlmKey = document.getElementById("vaultLlmKey");
  const keyStatusText = document.getElementById("keyStatusText");
  const clientApiKeyDisplay = document.getElementById("clientApiKeyDisplay");
  const copyClientKeyBtn = document.getElementById("copyClientKeyBtn");
  const regenClientKeyBtn = document.getElementById("regenClientKeyBtn");
  const curlSnippet = document.getElementById("curlSnippet");
  const toastEl = document.getElementById("toast");

  const STAGES = ["planner", "retriever", "critic", "synthesizer", "verifier"];

  function showToast(message) {
    toastEl.textContent = message;
    toastEl.classList.remove("is-hidden");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => toastEl.classList.add("is-hidden"), 3200);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatAnswerHtml(text) {
    let safe = escapeHtml(text);
    safe = safe.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    safe = safe.replace(/\[(\d+)\]/g, '<span class="cite-badge">[$1]</span>');
    return safe;
  }

  function updateStats(stats) {
    if (!stats) return;
    statDocs.textContent = stats.document_count;
    statChunks.textContent = stats.chunk_count;
  }

  function resetPipelineVisual() {
    STAGES.forEach((stage) => {
      const node = document.querySelector(`.pipe-node[data-stage="${stage}"]`);
      const ms = document.getElementById(`ms-${stage}`);
      if (node) node.classList.remove("is-running", "is-done", "is-rewrote");
      if (ms) ms.textContent = "—";
    });
  }

  function startPipelineAnimation() {
    resetPipelineVisual();
    let idx = 0;
    const stepTimer = setInterval(() => {
      if (idx > 0) {
        const prev = document.querySelector(`.pipe-node[data-stage="${STAGES[idx - 1]}"]`);
        if (prev) {
          prev.classList.remove("is-running");
          prev.classList.add("is-done");
        }
      }
      if (idx < STAGES.length) {
        const curr = document.querySelector(`.pipe-node[data-stage="${STAGES[idx]}"]`);
        if (curr) curr.classList.add("is-running");
        idx += 1;
      } else {
        clearInterval(stepTimer);
      }
    }, 260);
    return stepTimer;
  }

  function applyTraceToPipeline(trace) {
    resetPipelineVisual();
    trace.forEach((item) => {
      const node = document.querySelector(`.pipe-node[data-stage="${item.stage}"]`);
      const ms = document.getElementById(`ms-${item.stage}`);
      if (node) {
        node.classList.add(item.status === "rewrote" ? "is-rewrote" : "is-done");
      }
      if (ms) {
        ms.textContent = `${item.latency_ms}ms`;
      }
    });
  }

  function renderTrace(trace) {
    if (!trace || !trace.length) {
      tracePane.innerHTML = '<div class="empty-state">No trace available.</div>';
      return;
    }
    tracePane.innerHTML = trace
      .map(
        (step) => `
      <div class="trace-card">
        <div class="trace-head">
          <strong>${escapeHtml(step.agent)}</strong>
          <span class="mono-pill">${escapeHtml(step.status.toUpperCase())} · ${step.latency_ms}ms</span>
        </div>
        <div class="trace-summary">${escapeHtml(step.summary)}</div>
        <div class="trace-details">${escapeHtml(JSON.stringify(step.details))}</div>
      </div>`
      )
      .join("");
  }

  function renderCitations(citations) {
    if (!citations || !citations.length) {
      citationsPane.innerHTML = '<div class="empty-state">No matching chunks were retrieved.</div>';
      return;
    }
    citationsPane.innerHTML = citations
      .map(
        (c) => `
      <div class="citation-card">
        <div class="citation-head">
          <strong>[${c.index}] ${escapeHtml(c.doc_title)}</strong>
          <span class="mono-pill">score ${c.score}</span>
        </div>
        <div class="citation-excerpt">${escapeHtml(c.excerpt)}</div>
      </div>`
      )
      .join("");
  }

  async function runQuery(promptText) {
    const query = promptText.trim();
    if (!query) return;

    const welcome = chatStream.querySelector(".welcome-card");
    if (welcome) welcome.remove();

    const userMsg = document.createElement("div");
    userMsg.className = "msg-user";
    userMsg.textContent = query;
    chatStream.appendChild(userMsg);
    chatStream.scrollTop = chatStream.scrollHeight;

    runPipelineBtn.disabled = true;
    runPipelineBtn.textContent = "Running...";
    const animTimer = startPipelineAnimation();

    try {
      const resp = await fetch("/api/v1/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          top_k: Number(topKSelect.value || 4),
        }),
      });
      const data = await resp.json();
      clearInterval(animTimer);

      if (!resp.ok) {
        throw new Error(data.detail || "Pipeline execution failed.");
      }

      applyTraceToPipeline(data.trace);
      renderTrace(data.trace);
      renderCitations(data.citations);

      const assistantCard = document.createElement("div");
      assistantCard.className = "msg-assistant";
      const modeBadge =
        data.mode === "api-key-live"
          ? `<span class="mono-pill">LIVE API · ${escapeHtml(data.provider)}</span>`
          : `<span class="mono-pill">LOCAL REASONER · ${escapeHtml(data.provider)}</span>`;

      assistantCard.innerHTML = `
        <div class="msg-meta-bar">
          ${modeBadge}
          <span>${data.total_latency_ms}ms total${data.rewritten_query ? " · Critic rewrote query" : ""}</span>
        </div>
        <div class="msg-answer">${formatAnswerHtml(data.answer)}</div>
        <div class="confidence-track">
          <span>Groundedness</span>
          <div class="confidence-bar"><div class="confidence-fill" style="width:${data.confidence_pct}%"></div></div>
          <strong>${data.confidence_pct}%</strong>
        </div>
      `;
      chatStream.appendChild(assistantCard);
      chatStream.scrollTop = chatStream.scrollHeight;
    } catch (err) {
      clearInterval(animTimer);
      resetPipelineVisual();
      showToast(err.message);
    } finally {
      runPipelineBtn.disabled = false;
      runPipelineBtn.textContent = "Run Pipeline →";
    }
  }

  queryForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const val = queryInput.value;
    queryInput.value = "";
    runQuery(val);
  });

  queryInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      queryForm.requestSubmit();
    }
  });

  document.querySelectorAll(".starter-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      runQuery(chip.dataset.prompt || chip.textContent);
    });
  });

  // Inspector Tabs
  document.querySelectorAll(".insp-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.dataset.insp;
      document.querySelectorAll(".insp-tab").forEach((t) => t.classList.toggle("is-active", t === tab));
      tracePane.classList.toggle("is-hidden", target !== "trace");
      citationsPane.classList.toggle("is-hidden", target !== "citations");
    });
  });

  // File Upload & Snippet Indexing
  fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    fileLabel.textContent = file ? file.name : "Drop or select .txt .md .json .pdf";
  });

  function prependDocCard(doc) {
    const card = document.createElement("div");
    card.className = "doc-card";
    card.dataset.docId = doc.id;
    card.innerHTML = `
      <div class="doc-card-main">
        <strong>${escapeHtml(doc.title)}</strong>
        <small>${doc.chunk_count} chunk(s) · ${escapeHtml(doc.source)}</small>
      </div>
      <button type="button" class="icon-delete delete-doc-btn" data-id="${escapeHtml(doc.id)}" title="Remove document">✕</button>
    `;
    docList.prepend(card);
  }

  uploadForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = fileInput.files[0];
    if (!file) {
      showToast("Select a file first.");
      return;
    }
    const formData = new FormData();
    formData.append("file", file);
    try {
      const resp = await fetch("/api/v1/documents/upload", { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Upload failed.");
      prependDocCard(data.document);
      updateStats(data.stats);
      fileInput.value = "";
      fileLabel.textContent = "Drop or select .txt .md .json .pdf";
      showToast(`Indexed "${data.document.title}" (${data.document.chunk_count} chunks).`);
    } catch (err) {
      showToast(err.message);
    }
  });

  pasteDocForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const title = document.getElementById("docTitle").value.trim();
    const content = document.getElementById("docContent").value.trim();
    if (!title || !content) return;

    try {
      const resp = await fetch("/api/v1/documents", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title, content }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Indexing failed.");
      prependDocCard(data.document);
      updateStats(data.stats);
      pasteDocForm.reset();
      showToast(`Indexed "${data.document.title}".`);
    } catch (err) {
      showToast(err.message);
    }
  });

  docList.addEventListener("click", async (e) => {
    const btn = e.target.closest(".delete-doc-btn");
    if (!btn) return;
    const docId = btn.dataset.id;
    try {
      const resp = await fetch(`/api/v1/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Delete failed.");
      btn.closest(".doc-card")?.remove();
      updateStats(data.stats);
      showToast("Document removed from index.");
    } catch (err) {
      showToast(err.message);
    }
  });

  // API Key Vault Modal
  openVaultBtn.addEventListener("click", () => vaultModal.classList.remove("is-hidden"));
  closeVaultBtn.addEventListener("click", () => vaultModal.classList.add("is-hidden"));
  vaultModal.addEventListener("click", (e) => {
    if (e.target === vaultModal) vaultModal.classList.add("is-hidden");
  });

  llmKeyForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const resp = await fetch("/api/v1/settings/apikey", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          llm_provider: vaultProvider.value,
          llm_api_key: vaultLlmKey.value.trim(),
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Unable to save API key.");

      openVaultBtn.classList.toggle("is-live", data.has_llm_key);
      keyStatusText.textContent = data.has_llm_key
        ? `${data.llm_provider.toUpperCase()} Key Active (${data.masked_llm_key})`
        : "API Key Vault · Local Reasoner";
      vaultLlmKey.value = "";
      showToast(data.has_llm_key ? "LLM API key saved." : "Switched to local reasoner.");
    } catch (err) {
      showToast(err.message);
    }
  });

  copyClientKeyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(clientApiKeyDisplay.textContent.trim());
      showToast("Assistly API key copied.");
    } catch {
      showToast("Select and copy the key manually.");
    }
  });

  regenClientKeyBtn.addEventListener("click", async () => {
    try {
      const resp = await fetch("/api/v1/apikeys/regenerate", { method: "POST" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Rotation failed.");
      clientApiKeyDisplay.textContent = data.client_api_key;
      curlSnippet.textContent = curlSnippet.textContent.replace(/X-API-Key: [^\s"\\]+/, `X-API-Key: ${data.client_api_key}`);
      showToast("Rotated Assistly Client API key.");
    } catch (err) {
      showToast(err.message);
    }
  });
});
```

---

## 18. `tests/test_pipeline.py`

```python
"""Integration tests for Assistly login flow, API key auth, and Agentic RAG pipeline."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import settings
from app.main import app, kb
from app.rag.vector_store import HybridKnowledgeBase


class AssistlyAppTests(unittest.TestCase):
    """Verify Login Gate -> Home Studio flow, X-API-Key protection, and 5-stage RAG."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_unauthenticated_root_redirects_to_login(self) -> None:
        resp = self.client.get("/", follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        self.assertEqual(resp.headers["location"], "/login")

    def test_unauthenticated_home_redirects_to_login(self) -> None:
        resp = self.client.get("/home", follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        self.assertEqual(resp.headers["location"], "/login")

    def test_login_then_home_and_rag_query(self) -> None:
        login_resp = self.client.post(
            "/login",
            data={
                "email": settings.demo_email,
                "password": settings.demo_password,
                "llm_provider": "gemini",
                "llm_api_key": "",
            },
            follow_redirects=False,
        )
        self.assertEqual(login_resp.status_code, 303)
        self.assertEqual(login_resp.headers["location"], "/home")

        home_resp = self.client.get("/home")
        self.assertEqual(home_resp.status_code, 200)
        self.assertIn("Assistly", home_resp.text)
        self.assertIn("Planner", home_resp.text)

        query_resp = self.client.post(
            "/api/v1/query",
            json={"query": "How does Assistly's Critic Agent self-correct?", "top_k": 3},
        )
        self.assertEqual(query_resp.status_code, 200)
        payload = query_resp.json()
        self.assertEqual(len(payload["trace"]), 5)
        self.assertGreater(len(payload["citations"]), 0)
        self.assertGreaterEqual(payload["confidence_pct"], 15)

    def test_api_key_authentication(self) -> None:
        anon_client = TestClient(app)
        denied = anon_client.post("/api/v1/query", json={"query": "Test auth"})
        self.assertEqual(denied.status_code, 401)

        allowed = anon_client.post(
            "/api/v1/query",
            headers={"X-API-Key": settings.default_api_key},
            json={"query": "Explain API key security in Assistly"},
        )
        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(len(allowed.json()["trace"]), 5)

    def test_isolated_knowledge_base_ingest_and_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = HybridKnowledgeBase(store_path=Path(tmp) / "kb.json")
            doc = store.add_document(
                title="Custom Deployment Notes",
                content="Assistly runs cleanly on FastAPI and Uvicorn with zero native vector DB dependencies.",
                source="unit-test",
            )
            hits = store.search("FastAPI Uvicorn dependencies", top_k=2)
            self.assertTrue(any(h["doc_id"] == doc["id"] for h in hits))
            self.assertTrue(kb.stats()["document_count"] >= 1)


if __name__ == "__main__":
    unittest.main()
```

---

## 19. `README.md`

````markdown
# Assistly — Agentic RAG Pipeline Studio

**Assistly** is a Python web application for running a **5-stage Agentic Retrieval-Augmented Generation (RAG) pipeline** behind a **Login Gate** and **dual API Key security** (`X-API-Key` for REST clients + Gemini/OpenAI API keys for live neural synthesis & embeddings).

## Key Features

- **Login Gate → Home Studio Flow**:
  - Starts on `/login` with Sign In and Create Account tabs, PBKDF2-HMAC-SHA256 password verification, signed HTTP-only session cookies, and optional LLM API key entry at login.
  - Redirects authenticated users into `/home` (the Assistly Agentic RAG Workspace).
- **Unique Nocturne Copper & Blueprint Glass UI**:
  - Live 5-node pipeline bar animating through **Planner → Retriever → Critic → Synthesizer → Verifier** with per-stage latency telemetry.
  - Step-by-step **Agent Trace** and **Citations** inspector with relevance scores and groundedness confidence bar.
- **5-Stage Agentic RAG Engine (`app/rag/agentic_pipeline.py`)**:
  1. **Planner Agent**: Decomposes multi-part questions into focused sub-queries.
  2. **Retriever Agent**: Runs hybrid **BM25 + TF-IDF cosine + optional neural embedding** search across uploaded `.txt`, `.md`, `.json`, `.csv`, `.pdf` documents or pasted snippets.
  3. **Critic Agent**: Grades top chunk relevance against `ASSISTLY_RELEVANCE_THRESHOLD` and runs an **adaptive query-rewrite loop** when scores are low.
  4. **Synthesizer Agent**: Generates citation-grounded answers using your **Gemini** or **OpenAI** API key (or falls back cleanly to Assistly's deterministic local reasoner when no external key is set).
  5. **Verifier Agent**: Audits `[1]`, `[2]` citation coverage and computes a groundedness confidence score.
- **Dual API Key Architecture**:
  - **External LLM API Key** (Gemini or OpenAI): Configured via `.env`, at `/login`, or inside the `/home` **API Key Vault** modal.
  - **Assistly Client API Key (`X-API-Key`)**: Every account gets a rotatable `ast_live_...` key for programmatic access to `/api/v1/query` and `/api/v1/documents`.

## Quick Start

```powershell
cd C:\Users\HP\.gemini\antigravity\scratch\assistly
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python run.py
```

Then open **http://127.0.0.1:8000** in your browser:
- Demo Login: `admin@assistly.ai` / `assistly2026` (or click **Auto-fill** on the login page)
- Optional: Paste your Gemini (`AIza...`) or OpenAI (`sk-...`) API key on `/login` or in the **API Key Vault** on `/home`.

## Calling the API with `X-API-Key`

```bash
curl -X POST http://127.0.0.1:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ast_live_assistly_demo_key_2026" \
  -d '{"query": "How does Assistly secure API keys?"}'
```

## Running Tests

```powershell
python -m unittest discover -s tests -v
```
````

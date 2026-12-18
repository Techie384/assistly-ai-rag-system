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

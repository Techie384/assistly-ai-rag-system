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

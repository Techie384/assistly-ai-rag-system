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

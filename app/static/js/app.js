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

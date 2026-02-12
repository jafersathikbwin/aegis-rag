(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const chatLog = $("chat-log"), chatForm = $("chat-form"), chatInput = $("chat-input");
  const sendBtn = $("send-btn"), ingestForm = $("ingest-form"), fileInput = $("file-input");
  const ingestBtn = $("ingest-btn"), ingestStatus = $("ingest-status"), docList = $("doc-list");
  let emptyCleared = false;

  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text; // textContent only: never innerHTML
    return e;
  };
  const scrollDown = () => { chatLog.scrollTop = chatLog.scrollHeight; };
  const clearEmpty = () => { if (!emptyCleared) { chatLog.textContent = ""; emptyCleared = true; } };
  const setStatus = (msg, kind) => { ingestStatus.textContent = msg; ingestStatus.className = "status " + (kind || ""); };
  const fmt = (n) => (typeof n === "number" ? n.toFixed(2) : "—");

  function addUser(text) {
    clearEmpty();
    const row = el("div", "row user");
    row.appendChild(el("div", "bubble user-bubble", text));
    chatLog.appendChild(row);
    scrollDown();
  }

  function addBot(data) {
    clearEmpty();
    const row = el("div", "row");
    const bubble = el("div", "bubble bot-bubble" + (data.confident === false ? " low" : ""));
    if (data.error) bubble.appendChild(el("div", "badge error", "Error"));
    else if (data.confident === false && (data.sources || []).length) bubble.appendChild(el("div", "badge", "Low confidence"));
    bubble.appendChild(el("div", "", data.answer || ""));

    if (!data.error) {
      const det = el("details", "sec");
      det.appendChild(el("summary", "", "🛡️ Sources & security"));
      const body = el("div", "sec-body");
      const srcs = data.sources || [];
      if (!srcs.length) body.appendChild(el("div", "", "No matching passages."));
      srcs.forEach((s) => {
        const box = el("div", "src" + (s.used ? " used" : ""));
        const meta = el("div", "meta");
        const name = el("b", "", s.source);
        meta.append(name, ` · chunk ${s.chunk_id ?? "?"} · similarity ${fmt(s.score)} · answer ${fmt(s.answer_score)}${s.used ? " · used for answer" : ""}`);
        box.append(meta, el("div", "excerpt", s.excerpt || ""));
        body.appendChild(box);
      });
      const guard = data.network_guard_active
        ? `Network guard: active · ${data.network_attempts_blocked} outbound attempt(s) blocked`
        : "Network guard: not needed (no query run)";
      body.appendChild(el("div", "", `PII redacted in your question: ${data.pii_redacted ?? 0} · ${guard}`));
      det.appendChild(body);
      bubble.appendChild(det);
    }
    row.appendChild(bubble);
    chatLog.appendChild(row);
    scrollDown();
  }

  function addLoading() {
    clearEmpty();
    const row = el("div", "row");
    row.id = "loading-row";
    const b = el("div", "bubble bot-bubble loading");
    b.append(el("div", "spinner"), document.createTextNode("Thinking…"));
    row.appendChild(b);
    chatLog.appendChild(row);
    scrollDown();
  }
  const removeLoading = () => $("loading-row")?.remove();

  async function errorText(res) {
    try { const j = await res.json(); return typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); }
    catch { return `Request failed (${res.status})`; }
  }

  async function getJson(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(await errorText(res));
    return res.json();
  }

  // For delete and clear: report failures instead of assuming success.
  async function sendAction(url, method) {
    try {
      const res = await fetch(url, { method });
      if (res.ok) return true;
      setStatus(await errorText(res), "err");
    } catch {
      setStatus("Could not reach the AegisRAG server.", "err");
    }
    return false;
  }

  async function refreshMetrics() {
    try {
      const m = await getJson("/metrics");
      $("m-pii").textContent = m.total_pii_redacted;
      $("m-net").textContent = m.total_network_blocks;
      $("m-inj").textContent = m.total_injection_blocks;
      $("m-docs").textContent = m.indexed_documents;
      $("m-chunks").textContent = m.indexed_chunks;
      const l = $("m-ledger");
      l.textContent = m.ledger_valid ? "✓ valid" : "✗ tampered";
      l.className = m.ledger_valid ? "ok" : "bad";
    } catch (e) { console.error(e); }
  }

  async function refreshDocs() {
    try {
      const { documents } = await getJson("/documents");
      docList.textContent = "";
      if (!documents.length) { docList.appendChild(el("li", "muted", "None yet")); return; }
      documents.forEach((d) => {
        const li = el("li");
        const del = el("button", "", "✕");
        del.title = "Remove from index";
        del.addEventListener("click", async () => {
          if (!confirm(`Remove "${d.source}" from the index?`)) return;
          await sendAction(`/documents/${encodeURIComponent(d.source)}`, "DELETE");
          refreshDocs(); refreshMetrics();
        });
        li.append(el("span", "name", d.source), el("span", "count", `${d.chunks}`), del);
        li.title = d.source;
        docList.appendChild(li);
      });
    } catch (e) { console.error(e); }
  }

  chatInput.addEventListener("input", () => {
    chatInput.style.height = "auto";
    chatInput.style.height = Math.min(chatInput.scrollHeight, 160) + "px";
  });
  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); chatForm.requestSubmit(); }
  });

  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const message = chatInput.value.trim();
    if (!message || sendBtn.disabled) return; // Enter must not queue a second request
    chatInput.value = ""; chatInput.style.height = "auto";
    sendBtn.disabled = true;
    addUser(message); addLoading();
    try {
      const res = await fetch("/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message }) });
      removeLoading();
      if (!res.ok) addBot({ answer: await errorText(res), error: true });
      else addBot(await res.json());
      refreshMetrics();
    } catch {
      removeLoading();
      addBot({ answer: "Could not reach the AegisRAG server.", error: true });
    } finally { sendBtn.disabled = false; chatInput.focus(); }
  });

  ingestForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = fileInput.files?.[0];
    if (!file) { setStatus("Choose a file first.", "warn"); return; }
    setStatus(`Ingesting ${file.name}… (images/video can take a while)`, "busy");
    ingestBtn.disabled = true;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch("/ingest", { method: "POST", body: fd });
      if (!res.ok) setStatus(await errorText(res), "err");
      else { const data = await res.json(); setStatus(data.message || "Done", "ok"); fileInput.value = ""; }
      refreshMetrics(); refreshDocs();
    } catch { setStatus("Upload error", "err"); }
    finally { ingestBtn.disabled = false; }
  });

  $("refresh-metrics").addEventListener("click", () => { refreshMetrics(); refreshDocs(); });
  $("clear-db").addEventListener("click", async () => {
    if (!confirm("Delete every indexed document? This cannot be undone.")) return;
    if (await sendAction("/clear", "POST")) setStatus("Knowledge base cleared.", "ok");
    refreshMetrics(); refreshDocs();
  });
  $("menu-btn").addEventListener("click", () => $("sidebar").classList.toggle("open"));
  document.querySelector(".main").addEventListener("click", () => $("sidebar").classList.remove("open"));

  refreshMetrics(); refreshDocs();
})();

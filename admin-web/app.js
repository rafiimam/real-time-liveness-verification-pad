(() => {
  const KEY = "securecheck_admin_key";
  const VIEW_KEY = "securecheck_admin_view";

  const $ = (id) => document.getElementById(id);
  const loginView = $("login-view");
  const appView = $("app-view");
  const detailPanel = $("detail-panel");
  const rowsEl = $("session-rows");
  const cardsEl = $("session-cards");

  let pageSize = Number($("page-size")?.value || 24);
  let offset = 0;
  let total = 0;
  let selectedPk = null;
  let selected = new Set();
  let currentItems = [];
  let searchTimer = null;
  let viewMode = sessionStorage.getItem(VIEW_KEY) || "cards";
  let prodOpen = false;

  function apiKey() {
    return sessionStorage.getItem(KEY) || "";
  }

  function apiBase() {
    let p = location.pathname || "";
    const marker = "/admin-ui";
    const idx = p.indexOf(marker);
    if (idx >= 0) p = p.slice(0, idx);
    return p.replace(/\/+$/, "") || "";
  }

  function apiUrl(path) {
    if (!path.startsWith("/")) path = `/${path}`;
    return `${apiBase()}${path}`;
  }

  function authHeaders() {
    const k = apiKey();
    return k ? { Authorization: `Bearer ${k}` } : {};
  }

  function mediaUrl(path) {
    const k = encodeURIComponent(apiKey());
    const sep = path.includes("?") ? "&" : "?";
    return `${apiUrl(path)}${sep}access_token=${k}`;
  }

  async function api(path, opts = {}) {
    const res = await fetch(apiUrl(path), {
      ...opts,
      headers: {
        ...(opts.body ? { "Content-Type": "application/json" } : {}),
        ...authHeaders(),
        ...(opts.headers || {}),
      },
    });
    if (res.status === 401 || res.status === 403) {
      sessionStorage.removeItem(KEY);
      showLogin("Unauthorized — check admin key.");
      throw new Error("unauthorized");
    }
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const j = await res.json();
        detail = j.detail || JSON.stringify(j);
      } catch (_) {}
      throw new Error(detail);
    }
    if (res.status === 204) return null;
    const ct = res.headers.get("content-type") || "";
    if (ct.includes("application/json")) return res.json();
    return res;
  }

  function showLogin(err) {
    loginView.classList.remove("hidden");
    appView.classList.add("hidden");
    const e = $("login-error");
    if (err) {
      e.hidden = false;
      e.textContent = err;
    } else {
      e.hidden = true;
    }
  }

  function showApp() {
    loginView.classList.add("hidden");
    appView.classList.remove("hidden");
  }

  function fmtTime(iso) {
    if (!iso) return "—";
    try {
      return new Date(iso).toLocaleString();
    } catch {
      return iso;
    }
  }

  function score(v) {
    if (v == null || v === "") return "—";
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(3) : String(v);
  }

  function badge(text, cls) {
    return `<span class="badge ${cls || ""}">${text}</span>`;
  }

  function decisionBadge(row) {
    if (row.is_approved === true) return badge("approved", "approved");
    if (row.is_approved === false) return badge("rejected", "rejected");
    return badge("n/a", "unknown");
  }

  function labelBadge(label) {
    if (label === "real") return badge("live", "real");
    if (label === "spoof") return badge("spoof", "spoof");
    return badge(label || "none", "null");
  }

  function batchBadge(batch) {
    return badge((batch || "unknown").replace("_", " "), batch || "unknown");
  }

  function statusBadge(status) {
    if (status === "pass") return badge("pass", "perfect");
    if (status === "fail") return badge("fail", "too_long");
    return badge("open", "acceptable");
  }

  function escapeHtml(s) {
    return String(s)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function syncViewButtons() {
    $("view-cards").classList.toggle("active", viewMode === "cards");
    $("view-table").classList.toggle("active", viewMode === "table");
    cardsEl.classList.toggle("hidden", viewMode !== "cards");
    $("table-wrap").classList.toggle("hidden", viewMode !== "table");
  }

  function updateBulkBar() {
    const n = selected.size;
    const bar = $("bulk-bar");
    bar.classList.toggle("hidden", n === 0);
    $("bulk-count").textContent = `${n} selected`;
    const pagePks = currentItems.map((r) => r.pk);
    const allOnPage = pagePks.length > 0 && pagePks.every((pk) => selected.has(pk));
    $("select-page").checked = allOnPage;
    $("select-page").indeterminate = !allOnPage && pagePks.some((pk) => selected.has(pk));
  }

  function bindTilt(card) {
    card.addEventListener("pointermove", (e) => {
      const r = card.getBoundingClientRect();
      const x = (e.clientX - r.left) / r.width;
      const y = (e.clientY - r.top) / r.height;
      card.style.setProperty("--ry", `${(x - 0.5) * 10}deg`);
      card.style.setProperty("--rx", `${(0.5 - y) * 8}deg`);
      card.style.setProperty("--gx", `${x * 100}%`);
      card.style.setProperty("--gy", `${y * 100}%`);
    });
    card.addEventListener("pointerleave", () => {
      card.style.setProperty("--ry", "0deg");
      card.style.setProperty("--rx", "0deg");
    });
  }

  async function loadProduction() {
    const data = await api("/admin/production-bar");
    const items = data.checklist || [];
    $("prod-panel").innerHTML = `
      <h2>Production bar ${data.ready ? badge("ready", "perfect") : badge("not ready", "too_long")}</h2>
      <p class="muted">Work these one by one. Open items stay blocking until evidence is recorded.</p>
      ${items
        .map(
          (c) => `<article class="prod-item">
            <div>${statusBadge(c.status)}</div>
            <div>
              <p class="title">${escapeHtml(c.title)}</p>
              <p class="detail">${escapeHtml(c.detail)}</p>
              <p class="evidence">${escapeHtml(c.evidence || "")}</p>
            </div>
          </article>`
        )
        .join("")}
    `;
    const logs = data.logs || [];
    $("verify-logs").textContent = logs.length
      ? logs.map((l) => l.line).join("\n")
      : "No recent sessions.";
  }

  async function loadStats() {
    const s = await api("/admin/dashboard");
    const by = s.by_label || {};
    const batches = s.timing_batches_recent || {};
    $("stats").innerHTML = [
      ["Sessions", s.sessions ?? "—"],
      ["Approved", s.approved ?? "—"],
      ["Rejected", s.rejected ?? "—"],
      ["Live labels", by.real ?? 0],
      ["Spoof labels", by.spoof ?? 0],
      ["Unused train", s.unused ?? "—"],
      ["Avg wall (200)", s.avg_wall_sec_recent != null ? `${s.avg_wall_sec_recent}s` : "—"],
      ["Perfect / long", `${batches.perfect ?? 0} / ${batches.too_long ?? 0}`],
    ]
      .map(
        ([label, value], i) =>
          `<div class="stat" style="animation-delay:${i * 0.03}s"><p class="label">${label}</p><p class="value">${value}</p></div>`
      )
      .join("");
  }

  function filters() {
    const label = $("filter-label").value;
    const approved = $("filter-approved").value;
    const batch = $("filter-batch").value;
    const q = $("search").value.trim();
    const params = new URLSearchParams({
      limit: String(pageSize),
      offset: String(offset),
    });
    if (label) params.set("label", label);
    if (approved) params.set("approved", approved);
    if (batch) params.set("batch", batch);
    if (q) params.set("q", q);
    return params;
  }

  function renderPager() {
    const pages = Math.max(1, Math.ceil(total / pageSize) || 1);
    const current = Math.floor(offset / pageSize) + 1;
    const nums = $("page-numbers");
    const window = 2;
    const start = Math.max(1, current - window);
    const end = Math.min(pages, current + window);
    let html = "";
    if (start > 1) {
      html += `<button type="button" data-page="1">1</button>`;
      if (start > 2) html += `<span class="muted">…</span>`;
    }
    for (let p = start; p <= end; p++) {
      html += `<button type="button" data-page="${p}" class="${p === current ? "current" : ""}">${p}</button>`;
    }
    if (end < pages) {
      if (end < pages - 1) html += `<span class="muted">…</span>`;
      html += `<button type="button" data-page="${pages}">${pages}</button>`;
    }
    nums.innerHTML = html;
  }

  function mediaLabel(row) {
    return (
      [
        row.image_count ? `${row.image_count} img` : null,
        row.has_video ? "video" : null,
      ]
        .filter(Boolean)
        .join(" · ") || "—"
    );
  }

  async function loadSessions() {
    const data = await api(`/admin/sessions?${filters()}`);
    total = data.total || 0;
    currentItems = data.items || [];
    const from = total ? offset + 1 : 0;
    const to = Math.min(offset + currentItems.length, total);
    $("page-info").textContent = total ? `${from}–${to} of ${total}` : "0 sessions";
    $("prev-btn").disabled = offset <= 0;
    $("next-btn").disabled = offset + pageSize >= total;
    renderPager();
    syncViewButtons();

    if (!currentItems.length) {
      cardsEl.innerHTML = `<p class="muted empty-hint">No sessions match filters.</p>`;
      rowsEl.innerHTML = `<tr><td colspan="9" class="muted">No sessions match filters.</td></tr>`;
      updateBulkBar();
      return;
    }

    cardsEl.innerHTML = currentItems
      .map((row, i) => {
        const active = row.pk === selectedPk ? "active" : "";
        const sel = selected.has(row.pk) ? "selected" : "";
        return `<article class="session-card ${active} ${sel}" data-pk="${row.pk}" style="animation-delay:${Math.min(i, 12) * 0.03}s">
          <div class="card-top">
            <label onclick="event.stopPropagation()">
              <input class="card-check" type="checkbox" data-pk="${row.pk}" ${selected.has(row.pk) ? "checked" : ""} />
            </label>
            <span class="card-id">#${row.pk}</span>
          </div>
          <p class="card-account">${escapeHtml(row.account_id || "—")}</p>
          <p class="card-meta">${escapeHtml(row.customer_name || "—")} · ${fmtTime(row.created_at)}</p>
          <div class="card-badges">${decisionBadge(row)} ${labelBadge(row.label)} ${batchBadge(row.timing_batch)}</div>
          <div class="card-footer">
            <span>${row.wall_sec != null ? row.wall_sec + "s" : "—"}</span>
            <span>${mediaLabel(row)}</span>
          </div>
        </article>`;
      })
      .join("");

    cardsEl.querySelectorAll(".session-card").forEach(bindTilt);

    rowsEl.innerHTML = currentItems
      .map((row) => {
        const active = row.pk === selectedPk ? "active" : "";
        const sel = selected.has(row.pk) ? "selected" : "";
        return `<tr data-pk="${row.pk}" class="${active} ${sel}">
          <td class="col-check" onclick="event.stopPropagation()">
            <input class="row-check" type="checkbox" data-pk="${row.pk}" ${selected.has(row.pk) ? "checked" : ""} />
          </td>
          <td>${row.pk}</td>
          <td>${fmtTime(row.created_at)}</td>
          <td>${escapeHtml(row.account_id || "—")}<div class="muted" style="font-size:0.75rem">${escapeHtml(row.customer_name || "")}</div></td>
          <td>${decisionBadge(row)}</td>
          <td>${labelBadge(row.label)}</td>
          <td>${row.wall_sec != null ? row.wall_sec + "s" : "—"}</td>
          <td>${batchBadge(row.timing_batch)}</td>
          <td>${mediaLabel(row)}</td>
        </tr>`;
      })
      .join("");

    updateBulkBar();
  }

  async function openSession(pk) {
    selectedPk = pk;
    [...cardsEl.querySelectorAll(".session-card")].forEach((el) => {
      el.classList.toggle("active", Number(el.dataset.pk) === pk);
    });
    [...rowsEl.querySelectorAll("tr")].forEach((tr) => {
      tr.classList.toggle("active", Number(tr.dataset.pk) === pk);
    });
    detailPanel.innerHTML = `<p class="muted">Loading session #${pk}…</p>`;
    const d = await api(`/admin/sessions/${pk}`);
    renderDetail(d);
  }

  function toggleSelect(pk, on) {
    if (on) selected.add(pk);
    else selected.delete(pk);
    updateBulkBar();
    const card = cardsEl.querySelector(`.session-card[data-pk="${pk}"]`);
    if (card) card.classList.toggle("selected", on);
    const row = rowsEl.querySelector(`tr[data-pk="${pk}"]`);
    if (row) row.classList.toggle("selected", on);
    const checks = document.querySelectorAll(`input[data-pk="${pk}"]`);
    checks.forEach((c) => {
      c.checked = on;
    });
  }

  function renderDetail(d) {
    const timing = d.timing || {};
    const reasons = (d.reason_codes || [])
      .map((r) => `<span class="chip">${escapeHtml(r)}</span>`)
      .join("") || `<span class="muted">none</span>`;

    const refs = (d.images || []).filter((i) => i.kind !== "frame");
    const frames = (d.images || []).filter((i) => i.kind === "frame");

    const imgCard = (img) => `
      <figure class="frame-card">
        <img src="${mediaUrl(`/admin/sessions/${d.pk}/images/${img.id}`)}" alt="${escapeHtml(img.kind)}" loading="lazy" />
        <figcaption>${escapeHtml(img.kind)}${img.frame_index != null ? " #" + img.frame_index : ""}</figcaption>
      </figure>`;

    const videoBlock =
      d.has_video || (d.videos && d.videos.length)
        ? `<div class="video-box">
             <img class="video-preview" alt="Capture preview" src="${mediaUrl(`/admin/sessions/${d.pk}/video?format=webp`)}" />
             <p class="muted video-note">Browser preview (animated). <a href="${mediaUrl(`/admin/sessions/${d.pk}/video?format=mp4`)}" download="session-${d.pk}.mp4">Download original MP4</a></p>
           </div>`
        : `<p class="muted">No capture video stored.</p>`;

    const isLiveLabel = d.label === "real";
    const isSpoofLabel = d.label === "spoof";

    const sid = d.session_id || "";
    const sidShort = sid.length > 22 ? `${sid.slice(0, 10)}…${sid.slice(-8)}` : sid;
    detailPanel.innerHTML = `
      <div class="detail-head">
        <div>
          <p class="brand">Session #${d.pk}</p>
          <h2 title="${escapeHtml(sid)}">${escapeHtml(sidShort)}</h2>
          <p class="muted" title="${escapeHtml(d.account_id || "")}">${escapeHtml(d.customer_name || "—")} · ${escapeHtml(d.account_id || "")}</p>
        </div>
        <div>${decisionBadge(d)} ${labelBadge(d.label)} ${batchBadge(d.timing_batch)}</div>
      </div>

      <div class="actions">
        <button type="button" class="ok" id="mark-live-btn" ${isLiveLabel ? "disabled" : ""}>Mark LIVE for training</button>
        <button type="button" class="danger" id="mark-spoof-btn" ${isSpoofLabel ? "disabled" : ""}>Mark SPOOF</button>
        <button type="button" class="danger ghost" id="delete-session-btn">Delete session</button>
        <button type="button" class="ghost" id="toggle-frames">Toggle frames</button>
      </div>

      <dl class="meta-grid">
        <div><dt>Wall time</dt><dd>${d.wall_sec != null ? d.wall_sec + "s" : "—"}</dd></div>
        <div><dt>Prep / stream / pipe</dt><dd>${[timing.prep_ms, timing.stream_ms, timing.pipeline_ms].map((x) => (x == null ? "—" : Math.round(x) + "ms")).join(" / ")}</dd></div>
        <div><dt>Spatial / temporal</dt><dd>${score(d.spatial_liveness_score)} / ${score(d.temporal_liveness_score)}</dd></div>
        <div><dt>Screen spoof</dt><dd>${score(d.screen_spoof_score)}</dd></div>
        <div><dt>Face match</dt><dd>${score(d.face_match)}</dd></div>
        <div><dt>NID / account photo</dt><dd>${score(d.nid_photo_match)} / ${score(d.account_photo_match)}</dd></div>
        <div><dt>Source</dt><dd>${escapeHtml(d.source || "—")}</dd></div>
        <div><dt>Created</dt><dd>${fmtTime(d.created_at)}</dd></div>
        <div><dt>Auto label</dt><dd>${escapeHtml(d.auto_label || "—")}</dd></div>
        <div><dt>Used in training</dt><dd>${d.used_in_training_at ? fmtTime(d.used_in_training_at) : "not yet"}</dd></div>
      </dl>

      <p class="section-title">Reason codes</p>
      <div class="reasons">${reasons}</div>

      <p class="section-title">Identity / reference media</p>
      <div class="frame-grid">${refs.length ? refs.map(imgCard).join("") : `<p class="muted">None</p>`}</div>

      <p class="section-title">Capture video</p>
      ${videoBlock}

      <div id="frames-section" hidden>
        <p class="section-title">Session frames (${frames.length})</p>
        <div class="frame-grid">${frames.length ? frames.map(imgCard).join("") : `<p class="muted">No frames stored.</p>`}</div>
      </div>
    `;

    const actionBtns = () =>
      ["mark-live-btn", "mark-spoof-btn", "delete-session-btn"]
        .map((id) => $(id))
        .filter(Boolean);
    const setBusy = (busy) => {
      for (const b of actionBtns()) b.disabled = busy || b.dataset.locked === "1";
    };
    if (isLiveLabel) $("mark-live-btn").dataset.locked = "1";
    if (isSpoofLabel) $("mark-spoof-btn").dataset.locked = "1";

    const setLabel = async (label) => {
      const title = label === "real" ? "LIVE for training (real)" : "SPOOF";
      if (!confirm(`Set label to ${title}? This resets used_in_training.`)) return;
      setBusy(true);
      try {
        await api(`/admin/sessions/${d.pk}/label`, {
          method: "POST",
          body: JSON.stringify({ label }),
        });
        await Promise.all([loadStats(), loadSessions(), openSession(d.pk)]);
      } catch (e) {
        alert(`Could not update label: ${e.message || e}`);
        setBusy(false);
      }
    };
    $("mark-live-btn").onclick = () => setLabel("real");
    $("mark-spoof-btn").onclick = () => setLabel("spoof");
    $("delete-session-btn").onclick = async () => {
      if (!confirm(`Delete session #${d.pk}? Cannot undo.`)) return;
      setBusy(true);
      try {
        await api(`/admin/sessions/${d.pk}`, { method: "DELETE" });
        selected.delete(d.pk);
        selectedPk = null;
        detailPanel.innerHTML = `<p class="muted empty-hint">Session deleted. Select another session.</p>`;
        await Promise.all([loadStats(), loadSessions()]);
      } catch (e) {
        alert(`Could not delete session: ${e.message || e}`);
        setBusy(false);
      }
    };
    $("toggle-frames").onclick = () => {
      const el = $("frames-section");
      el.hidden = !el.hidden;
    };
  }

  async function bulkLabel(label) {
    const pks = [...selected];
    if (!pks.length) return;
    const title = label === "real" ? "LIVE" : "SPOOF";
    if (!confirm(`Mark ${pks.length} session(s) as ${title} for training?`)) return;
    try {
      const res = await api("/admin/sessions/bulk-label", {
        method: "POST",
        body: JSON.stringify({ pks, label }),
      });
      selected.clear();
      await Promise.all([loadStats(), loadSessions()]);
      if (selectedPk) await openSession(selectedPk);
      alert(`Updated ${res.updated} session(s).`);
    } catch (e) {
      alert(`Bulk label failed: ${e.message || e}`);
    }
  }

  async function bulkDelete() {
    const pks = [...selected];
    if (!pks.length) return;
    if (!confirm(`Delete ${pks.length} session(s)? This cannot be undone.`)) return;
    try {
      const res = await api("/admin/sessions/bulk-delete", {
        method: "POST",
        body: JSON.stringify({ pks }),
      });
      if (selectedPk && selected.has(selectedPk)) {
        selectedPk = null;
        detailPanel.innerHTML = `<p class="muted empty-hint">Selection deleted.</p>`;
      }
      selected.clear();
      await Promise.all([loadStats(), loadSessions()]);
      alert(`Deleted ${res.deleted} session(s).`);
    } catch (e) {
      alert(`Bulk delete failed: ${e.message || e}`);
    }
  }

  async function boot() {
    if (!apiKey()) {
      showLogin();
      return;
    }
    showApp();
    syncViewButtons();
    try {
      await loadProduction();
    } catch (e) {
      if (e.message === "unauthorized") return;
    }
    try {
      await loadStats();
      await loadSessions();
    } catch (e) {
      if (e.message !== "unauthorized") showLogin(String(e.message || e));
    }
  }

  $("login-btn").onclick = async () => {
    const k = $("api-key").value.trim();
    if (!k) return;
    sessionStorage.setItem(KEY, k);
    await boot();
  };
  $("api-key").addEventListener("keydown", (e) => {
    if (e.key === "Enter") $("login-btn").click();
  });
  $("logout-btn").onclick = () => {
    sessionStorage.removeItem(KEY);
    selectedPk = null;
    selected.clear();
    showLogin();
  };
  $("toggle-prod").onclick = () => {
    prodOpen = !prodOpen;
    $("prod-panel").hidden = !prodOpen;
    $("logs-panel").hidden = !prodOpen;
  };
  $("refresh-btn").onclick = () => Promise.all([loadProduction(), loadStats(), loadSessions()]);
  $("reload-logs").onclick = () => loadProduction();
  $("prev-btn").onclick = () => {
    offset = Math.max(0, offset - pageSize);
    loadSessions();
  };
  $("next-btn").onclick = () => {
    offset += pageSize;
    loadSessions();
  };
  $("page-numbers").onclick = (e) => {
    const btn = e.target.closest("button[data-page]");
    if (!btn) return;
    const page = Number(btn.dataset.page);
    offset = (page - 1) * pageSize;
    loadSessions();
  };
  $("page-size").onchange = () => {
    pageSize = Number($("page-size").value) || 24;
    offset = 0;
    loadSessions();
  };
  $("view-cards").onclick = () => {
    viewMode = "cards";
    sessionStorage.setItem(VIEW_KEY, viewMode);
    syncViewButtons();
  };
  $("view-table").onclick = () => {
    viewMode = "table";
    sessionStorage.setItem(VIEW_KEY, viewMode);
    syncViewButtons();
  };
  ["filter-label", "filter-approved", "filter-batch"].forEach((id) => {
    $(id).onchange = () => {
      offset = 0;
      loadSessions();
    };
  });
  $("search").oninput = () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      offset = 0;
      loadSessions();
    }, 300);
  };

  $("select-page").onchange = (e) => {
    const on = e.target.checked;
    currentItems.forEach((row) => toggleSelect(row.pk, on));
  };
  $("bulk-clear").onclick = () => {
    selected.clear();
    loadSessions();
  };
  $("bulk-live").onclick = () => bulkLabel("real");
  $("bulk-spoof").onclick = () => bulkLabel("spoof");
  $("bulk-delete").onclick = () => bulkDelete();

  cardsEl.onclick = (e) => {
    const check = e.target.closest("input.card-check");
    if (check) {
      toggleSelect(Number(check.dataset.pk), check.checked);
      return;
    }
    const card = e.target.closest(".session-card[data-pk]");
    if (!card) return;
    openSession(Number(card.dataset.pk));
  };

  rowsEl.onclick = (e) => {
    const check = e.target.closest("input.row-check");
    if (check) {
      toggleSelect(Number(check.dataset.pk), check.checked);
      return;
    }
    const tr = e.target.closest("tr[data-pk]");
    if (!tr) return;
    openSession(Number(tr.dataset.pk));
  };

  boot();
})();

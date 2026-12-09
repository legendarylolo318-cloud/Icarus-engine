// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// serve/web/monitor-extras.js - Monitor tab additions (UI remake Phase 3, Part C).
//
// Four cards rendered into containers the shell adds inside #view-monitor (the
// History card creates its own container when the shell does not carry one):
//   #mon-role   this PC's role: a Main/Helper toggle (GET /helpers reads local_role,
//               POST /helpers/local-role writes it).  v1 is LOCAL only: every PC sets
//               its own role here; there is no remote control.
//   #mon-lb     the reverse proxy: an enable/disable toggle (POST /lb/enable) plus a
//               status card from GET /lb/status - listen address, each backend (host,
//               live connection count, ok/failover), the service's active state and
//               the pool ceiling.
//   #mon-slots  slot count x PC count = pool ceiling, so the user sees how many
//               parallel requests or sub-agents the setup supports (now 3 x 2 = 6).
//   #mon-history the router-level stats history (serve/stats_history.py): per-model
//               tok/s over time on a small canvas chart, the model-switch timeline
//               as dashed marks, and per-model totals, from GET /stats/history?hours=N.
//               A 404 (an older server without the route) keeps the panel hidden for
//               good; every other failure leaves the last good render in place.
//
// The endpoints do not exist yet: everything parses with defaults, every fetch is
// wrapped, and missing data renders a graceful "unavailable" state instead of throwing.
// Loaded after app.js, so its globals ($, tr, headers, toast, health) are available;
// local equivalents keep this file parseable and safe even if they are not.
// Registers IcarusViews.monitorExtras = {init, refresh}; the shell calls refresh() on
// boot, on tab switch and from the metrics poll.  Every container is optional: absent
// means no-op, and this file never touches app.js's renderMonitor/METRICS.
/* global health */
"use strict";
(() => {
  const V = (window.IcarusViews = window.IcarusViews || {});

  // app.js globals when present, local equivalents otherwise.  ($ and esc are app.js
  // lexical consts, not window properties, so they get plain local copies.)
  const $ = (id) => document.getElementById(id);
  const tr = typeof window.tr === "function" ? window.tr : (key, english) => english;
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const authHeaders = (json) => (typeof window.headers === "function" ? window.headers(json)
    : json ? { "Content-Type": "application/json" } : {});
  const notify = (kind, title, text) => {
    if (typeof window.toast === "function") window.toast(kind, title, text || "");
  };

  // Last known data.  null = unknown / endpoint unavailable.
  let role = null;                        // "main" | "helper" | null
  let lb = null;                          // the /lb/status object | null
  let busyRole = false, busyLb = false;   // a POST is in flight
  let hist = null;                        // the /stats/history object | null
  let histHours = 24;                     // the window the History card's buttons select
  let histGone = false;                   // the endpoint answered 404 (older server): stay hidden
  let histFetch = 0;                      // its own throttle: the file moves slowly, 15 s is plenty
  let histResize = 0;                     // debounce handle for the resize redraw
  let lastFetch = 0;                      // throttle: the shell may refresh() every metrics poll (~1 s)
  const rendered = { role: "", lb: "", slots: "", hist: "" };   // skip identical re-renders

  const num = (n) => (typeof n === "number" && Number.isFinite(n) ? n : null);
  const errMsg = (e) => String((e && e.message) || e || "") || tr("mon.unknownError", "Unknown error");

  async function getJSON(path) {
    const r = await fetch(path, { cache: "no-store", headers: authHeaders(false) });
    if (!r.ok) throw new Error("HTTP " + r.status);
    return r.json();
  }
  async function postJSON(path, body) {
    const r = await fetch(path, { method: "POST", cache: "no-store", headers: authHeaders(true), body: JSON.stringify(body || {}) });
    let j = {};
    try { j = await r.json(); } catch (e) { /* an error body that is not JSON */ }
    if (!r.ok) {
      const err = j && j.error;
      throw new Error((err && (err.message || err)) || ("HTTP " + r.status));
    }
    return j;
  }

  // ------------------------------------------------------------------ data
  async function loadRole() {
    try {
      const j = await getJSON("helpers");
      const r = j && j.local_role;
      if (r === "main" || r === "helper") { role = r; return; }
    } catch (e) { /* endpoint missing or the server is down: fall back to /health */ }
    try {
      if (typeof health !== "undefined" && health) {   // app.js keeps `health` fresh from GET /health
        const r = health.local_role;
        if (r === "main" || r === "helper") role = r;
      }
    } catch (e) { /* no health yet */ }
  }

  async function loadLb() {
    try {
      const j = await getJSON("lb/status");
      lb = j && typeof j === "object" && !Array.isArray(j) ? j : null;
    } catch (e) { lb = null; }
  }

  async function loadHistory() {
    if (histGone) return;                       // an older server answered 404 once: stop asking
    const now = Date.now();
    if (now - histFetch < 15000) return;
    histFetch = now;
    try {
      const r = await fetch("stats/history?hours=" + histHours,
        { cache: "no-store", headers: authHeaders(false) });
      if (r.status === 404) { histGone = true; hist = null; return; }   // older server: hide the panel
      if (!r.ok) return;                                            // keep the last good data
      const j = await r.json();
      if (j && typeof j === "object" && !Array.isArray(j) && Array.isArray(j.samples)) hist = j;
    } catch (e) { /* the server is down or the reply is not JSON: the last render stays */ }
  }

  // ------------------------------------------------------------------ actions
  async function setRole(next) {
    if (busyRole || (next !== "main" && next !== "helper") || next === role) return;
    busyRole = true; renderRole();
    try {
      await postJSON("helpers/local-role", { role: next });
      role = next;
      notify("success", tr("mon.role.saved", "Role updated"),
        tr("mon.role.savedText", "This PC now runs as {role}.", { role: next === "main" ? tr("mon.role.main", "Main") : tr("mon.role.helper", "Helper") }));
    } catch (e) {
      notify("error", tr("mon.role.failed", "Could not change the role"), errMsg(e));
    }
    busyRole = false;
    renderRole();
  }

  async function setLbEnabled(next) {
    if (busyLb) return;
    busyLb = true; renderLb();
    try {
      await postJSON("lb/enable", { enabled: next });
      notify("success", next ? tr("mon.lb.enabled", "Reverse proxy enabled") : tr("mon.lb.disabled", "Reverse proxy disabled"));
    } catch (e) {
      notify("error", tr("mon.lb.failed", "Could not change the reverse proxy"), errMsg(e));
    }
    busyLb = false;
    lastFetch = 0;                 // pull the fresh status right away, past the throttle
    await refresh();
  }

  // ------------------------------------------------------------------ render
  const row = (label, valueHtml) =>
    `<div class="bar-row"><span>${esc(label)}</span><span>${valueHtml}</span></div>`;
  const badge = (text, cls, style) =>
    `<span class="st-badge${cls ? " " + cls : ""}"${style ? ` style="${style}"` : ""}>${esc(text)}</span>`;
  // ok/active green once tokens.css carries --st-ready; the info tint until then
  const OK_STYLE = "background:var(--st-ready-tint,var(--st-info-tint));color:var(--st-ready,var(--st-info-text));border-color:transparent";

  function roleHtml() {
    const seg = (r, label) => {
      const on = role === r;
      return `<button type="button" class="st-btn ${on ? "st-btn--primary" : "st-btn--secondary"}" data-role="${r}" aria-pressed="${on ? "true" : "false"}"${busyRole ? " disabled" : ""}>${esc(label)}</button>`;
    };
    const state = busyRole ? badge(tr("mon.role.applying", "Applying…"))
      : role ? badge(role === "main" ? tr("mon.role.main", "Main") : tr("mon.role.helper", "Helper"))
             : badge(tr("mon.role.unknown", "Unknown"));
    return `<div class="req-head"><span class="card-title">${esc(tr("mon.role.title", "This PC"))}</span>${state}</div>`
      + `<div class="bar-row"><span>${esc(tr("mon.role.label", "Role"))}</span>`
      + `<span style="display:inline-flex;gap:var(--st-s-2)">${seg("main", tr("mon.role.main", "Main"))}${seg("helper", tr("mon.role.helper", "Helper"))}</span></div>`
      + `<div class="muted small">${esc(tr("mon.role.hint", "Each PC runs as main or helper and sets its own role here. This setting changes only this PC."))}</div>`;
  }

  function lbHtml() {
    const head = (toggle) =>
      `<div class="req-head"><span class="card-title">${esc(tr("mon.lb.title", "Reverse proxy"))}</span>${toggle}</div>`;
    if (!lb) {
      // no status yet (or the endpoint is missing): no toggle we could trust, so it stays disabled
      return head(`<button type="button" class="st-btn st-btn--secondary" disabled>${esc(tr("mon.lb.enable", "Enable"))}</button>`)
        + `<div class="muted small">${esc(tr("mon.lb.unavailable", "The load balancer has not reported yet, so the proxy cannot be changed here."))}</div>`;
    }
    const on = !!lb.enabled;
    const head2 = head(`<button type="button" class="st-btn st-btn--secondary" data-lb="${on ? "0" : "1"}"${busyLb ? " disabled" : ""}>${esc(busyLb ? tr("mon.role.applying", "Applying…") : (on ? tr("mon.lb.disable", "Disable") : tr("mon.lb.enable", "Enable")))}</button>`);
    const ceiling = num(lb.pool_ceiling) != null ? num(lb.pool_ceiling)
      : num(lb.slots) != null && num(lb.pcs) != null ? num(lb.slots) * num(lb.pcs) : null;
    const rows = [
      row(tr("mon.lb.listen", "Listen"), esc(lb.listen || "–")),
      row(tr("mon.lb.service", "Service"), lb.service === "active"
        ? badge(tr("mon.lb.active", "Active"), "", OK_STYLE)
        : badge(lb.service === "inactive" ? tr("mon.lb.inactive", "Inactive") : String(lb.service || tr("mon.role.unknown", "Unknown")))),
      row(tr("mon.lb.poolCeiling", "Pool ceiling"), esc(ceiling == null ? "–" : String(ceiling))),
    ];
    const backs = Array.isArray(lb.backends) ? lb.backends : [];
    if (backs.length) {
      rows.push(`<div class="bar-row"><span>${esc(tr("mon.lb.backends", "Backends"))}</span><span></span></div>`);
      for (const b of backs) {
        const host = b && b.host ? String(b.host) : "–";
        const conns = num(b && b.connections);
        const state = b && b.ok === true ? badge(tr("mon.lb.ok", "OK"), "", OK_STYLE)
          : b && b.ok === false ? badge(tr("mon.lb.failover", "Failover"), "st-badge--error")
                                : badge(tr("mon.role.unknown", "Unknown"));
        rows.push(`<div class="bar-row"><span>${esc(host)}</span>`
          + `<span style="display:inline-flex;align-items:center;gap:var(--st-s-2)">${esc(tr("mon.lb.conns", "{n} live connections", { n: conns == null ? "–" : conns }))} ${state}</span></div>`);
      }
    }
    return head2 + rows.join("")
      + `<div class="muted small">${esc(tr("mon.lb.hint", "Use when several PCs share one pool: clients connect here and each backend contributes its own parallel capacity, e.g. Hermes delegating sub-agents to every server started with --parallel 3."))}</div>`;
  }

  function slotsHtml() {
    const head = `<div class="req-head"><span class="card-title">${esc(tr("mon.slots.title", "Parallel capacity"))}</span></div>`;
    const slots = num(lb && lb.slots), pcs = num(lb && lb.pcs);
    if (slots == null || pcs == null) {
      return head + `<div class="muted small">${esc(tr("mon.slots.unknown", "Capacity is unknown until the load balancer reports."))}</div>`;
    }
    const ceiling = num(lb.pool_ceiling) != null ? num(lb.pool_ceiling) : slots * pcs;
    return head
      + `<div class="bar-row"><span>${esc(tr("mon.slots.formula", "{slots} slots × {pcs} PCs = {ceiling} parallel requests", { slots, pcs, ceiling }))}</span></div>`
      + `<div class="muted small">${esc(tr("mon.slots.hint", "How many requests or sub-agents the setup runs at once. The load balancer spreads them across the PCs."))}</div>`;
  }

  // ------------------------------------------------------------------ history card
  const fmtTime = (t) => {
    try { return new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }); }
    catch (e) { return ""; }
  };
  const fmtNum = (n) => (n >= 100 ? String(Math.round(n)) : n >= 10 ? String(Math.round(n * 10) / 10)
    : String(Math.round(n * 100) / 100));
  // the chart's palette, straight from tokens.css so the card follows the theme
  function histPalette() {
    let css = {};
    try { css = getComputedStyle(document.documentElement); } catch (e) { /* no theme: fallbacks */ }
    const v = (name, fb) => (((css && css.getPropertyValue) ? (css.getPropertyValue(name) || "").trim() : "") || fb);
    return [v("--st-accent", "#B8860B"), v("--st-info", "#a07d1e"), v("--st-ready", "#3FB950"),
            v("--st-warn", "#d4a017"), v("--st-danger", "#a8483a"), v("--st-ochre", "#D2B058")];
  }

  // the shell may not carry a #mon-history container (index.html is wired by another hand):
  // create one beside the other Part C containers, or as a last resort inside #view-monitor
  function ensureHistoryContainer() {
    let el = $("mon-history");
    if (el) return el;
    el = document.createElement("div");
    el.id = "mon-history";
    el.hidden = true;
    const slots = $("mon-slots");
    const monitor = document.querySelector("#view-monitor .monitor");
    if (slots && slots.parentNode) slots.parentNode.insertBefore(el, slots.nextSibling);
    else if (monitor) monitor.appendChild(el);
    else { const view = $("view-monitor"); if (view) view.appendChild(el); }
    return el;
  }

  function historyHtml() {
    const winBtn = (h, label) =>
      `<button type="button" class="st-btn ${histHours === h ? "st-btn--primary" : "st-btn--secondary"}" data-hist="${h}" aria-pressed="${histHours === h ? "true" : "false"}">${esc(label)}</button>`;
    const head = `<div class="req-head"><span class="card-title">${esc(tr("mon.history.title", "History"))}</span>`
      + `<span class="hist-windows">${winBtn(1, tr("mon.history.1h", "1 h"))}${winBtn(24, tr("mon.history.24h", "24 h"))}${winBtn(168, tr("mon.history.7d", "7 d"))}</span></div>`;
    if (!hist) return head;                       // nothing to show yet: the container stays hidden
    const totals = hist.totals && typeof hist.totals === "object" && !Array.isArray(hist.totals) ? hist.totals : {};
    const names = Object.keys(totals).sort();
    const samples = Array.isArray(hist.samples) ? hist.samples : [];
    const switches = Array.isArray(hist.switches) ? hist.switches : [];
    if (!samples.length && !switches.length) {
      return head + `<div class="muted small">${esc(tr("mon.history.empty", "No requests recorded yet."))}</div>`;
    }
    const palette = histPalette();
    const colorOf = (m) => palette[Math.max(0, names.indexOf(m)) % palette.length];
    const legend = names.map((m) =>
      `<span><span class="hist-legend__dot" style="background:${esc(colorOf(m))}"></span>${esc(m)}</span>`).join("");
    let body = (names.length ? `<div class="hist-legend">${legend}</div>` : "")
      + `<canvas class="hist-chart" role="img" aria-label="${esc(tr("mon.history.chartLabel", "Decode speed per model over time"))}"></canvas>`;
    if (names.length) {
      body += `<div class="bar-row"><span>${esc(tr("mon.history.perModel", "Per model"))}</span><span></span></div>`;
      for (const m of names) {
        const t = totals[m] || {};
        const tok = num(t.tok_s);
        body += row(m, esc(tr("mon.history.modelRow", "{requests} requests · {out} tokens out · {tok} tok/s",
          { requests: num(t.requests) == null ? "–" : num(t.requests),
            out: num(t.completion_tokens) == null ? "–" : num(t.completion_tokens),
            tok: tok == null ? "–" : fmtNum(tok) })));
      }
    }
    body += `<div class="bar-row"><span>${esc(tr("mon.history.switchTitle", "Model switches"))}</span><span></span></div>`;
    if (!switches.length) {
      body += `<div class="muted small">${esc(tr("mon.history.none", "None in this window."))}</div>`;
    } else {
      for (const s of switches.slice(-6).reverse()) {
        const at = num(s && s.at);
        const what = s && s.from
          ? tr("mon.history.switch", "{from} → {to}", { from: String(s.from), to: String(s.to) })
          : tr("mon.history.firstLoad", "First load: {to}", { to: String((s && s.to) || "") });
        body += row(esc(at == null ? "" : fmtTime(at)), esc(what));
      }
    }
    return head + body
      + `<div class="muted small">${esc(tr("mon.history.hint", "Throughput per model, kept across restarts and model switches. Vertical marks are the switches."))}</div>`;
  }

  // the chart: one polyline + dots per model (completion tokens over generation seconds, the
  // run average's formula), switch markers as dashed verticals, a friendly tok/s ceiling
  function drawHistChart() {
    const el = $("mon-history");
    const canvas = el ? el.querySelector("canvas.hist-chart") : null;
    if (!canvas || !hist) return;
    const samples = Array.isArray(hist.samples) ? hist.samples : [];
    const switches = Array.isArray(hist.switches) ? hist.switches : [];
    const totals = hist.totals && typeof hist.totals === "object" ? hist.totals : {};
    const names = Object.keys(totals).sort();
    const palette = histPalette();
    const colorOf = (m) => palette[Math.max(0, names.indexOf(m)) % palette.length];
    let muted = "#888888";
    try { muted = getComputedStyle(document.documentElement).getPropertyValue("--st-ink-muted").trim() || muted; }
    catch (e) { /* no theme: the fallback stands */ }
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 600, h = 140;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const padL = 38, padR = 10, padT = 16, padB = 20;
    const iw = Math.max(10, w - padL - padR), ih = Math.max(10, h - padT - padB);
    const now = num(hist.now) == null ? Date.now() / 1000 : num(hist.now);
    const since = num(hist.since) == null ? now - histHours * 3600 : num(hist.since);
    const span = Math.max(1, now - since);
    const x = (t) => padL + ((t - since) / span) * iw;
    let maxTok = 0;
    const series = new Map();
    for (const s of samples) {
      const sec = num(s && s.seconds), out = num(s && s.completion_tokens), at = num(s && s.at);
      if (!(sec > 0) || !(out > 0) || at == null || !s || !s.model) continue;
      const v = out / sec;
      if (v > maxTok) maxTok = v;
      const arr = series.get(s.model);
      if (arr) arr.push({ t: at, v }); else series.set(s.model, [{ t: at, v }]);
    }
    const raw = (maxTok > 0 ? maxTok : 10) * 1.15;
    const pow = Math.pow(10, Math.floor(Math.log10(raw || 1)));
    const top = ([1, 2, 2.5, 5, 10].find((m) => m * pow >= raw) || 10) * pow;
    const y = (v) => padT + ih - (Math.min(v, top) / top) * ih;
    ctx.font = "10px sans-serif";
    for (let i = 0; i <= 4; i++) {                       // grid + tok/s labels
      const v = (top / 4) * i, gy = y(v);
      ctx.strokeStyle = muted; ctx.globalAlpha = 0.25;
      ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + iw, gy); ctx.stroke();
      ctx.globalAlpha = 1; ctx.fillStyle = muted; ctx.textAlign = "right";
      ctx.fillText(fmtNum(v), padL - 5, gy + 3);
    }
    ctx.textAlign = "left"; ctx.fillStyle = muted;       // the window's edges
    ctx.fillText(fmtTime(since), padL, h - 6);
    ctx.textAlign = "right";
    ctx.fillText(fmtTime(now) || tr("mon.history.now", "now"), padL + iw, h - 6);
    for (const s of switches) {                          // switch markers: dashed verticals
      const at = num(s && s.at);
      if (at == null || at < since || at > now) continue;
      const sx = x(at);
      ctx.strokeStyle = muted; ctx.globalAlpha = 0.6; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(sx, padT); ctx.lineTo(sx, padT + ih); ctx.stroke();
      ctx.setLineDash([]); ctx.globalAlpha = 1;
      ctx.fillStyle = muted; ctx.textAlign = "center";
      const label = String((s && s.to) || "");
      ctx.fillText(label.length > 16 ? label.slice(0, 15) + "…" : label,
        Math.min(Math.max(sx, padL + 24), padL + iw - 24), padT - 5);
    }
    for (const [m, pts] of series) {                     // one line + dots per model
      pts.sort((a, b) => a.t - b.t);
      ctx.strokeStyle = colorOf(m); ctx.fillStyle = colorOf(m); ctx.lineWidth = 1.5;
      ctx.beginPath();
      pts.forEach((pt, i) => { const px = x(pt.t), py = y(pt.v); if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); });
      ctx.stroke();
      for (const pt of pts) { ctx.beginPath(); ctx.arc(x(pt.t), y(pt.v), 2, 0, Math.PI * 2); ctx.fill(); }
    }
    ctx.lineWidth = 1;
  }

  function renderHistory() {
    const el = ensureHistoryContainer();
    if (!el) return;
    if (histGone) { el.hidden = true; return; }          // an older server: the panel stays hidden
    const html = historyHtml();
    if (rendered.hist !== html) { rendered.hist = html; el.innerHTML = html; }
    el.hidden = hist == null;                            // shown once the endpoint has answered
    drawHistChart();
  }

  function renderRole() {
    const el = $("mon-role"); if (!el) return;
    const html = roleHtml();
    if (rendered.role !== html) { rendered.role = html; el.innerHTML = html; }
    if (role) el.hidden = false;            // the container ships hidden: show it once a real role is known
  }
  function renderLb() {
    const el = $("mon-lb"); if (!el) return;
    const html = lbHtml();
    if (rendered.lb !== html) { rendered.lb = html; el.innerHTML = html; }
    if (lb) el.hidden = false;              // a status object means there is something to show
  }
  function renderSlots() {
    const el = $("mon-slots"); if (!el) return;
    const html = slotsHtml();
    if (rendered.slots !== html) { rendered.slots = html; el.innerHTML = html; }
    if (lb) el.hidden = false;              // same source as the LB card: shown together or not at all
  }

  // ------------------------------------------------------------------ lifecycle
  async function refresh() {
    const view = $("view-monitor");
    if (view && view.hidden) return;              // nothing to see while the Monitor tab is closed
    const now = Date.now();
    if (now - lastFetch < 3000) return;           // the shell may call this on every metrics poll
    lastFetch = now;
    await Promise.all([loadRole(), loadLb(), loadHistory()]);
    renderRole(); renderLb(); renderSlots(); renderHistory();
  }

  function init() {
    ensureHistoryContainer();   // the shell may not carry #mon-history yet: this file creates it
    const roleEl = $("mon-role"), lbEl = $("mon-lb"), slotsEl = $("mon-slots"), histEl = $("mon-history");
    if (!roleEl && !lbEl && !slotsEl && !histEl) return;   // not even the Monitor view exists
    // delegated clicks: the cards re-render, so handlers live on the containers, not the buttons
    if (roleEl) roleEl.addEventListener("click", (ev) => {
      const b = ev.target && ev.target.closest ? ev.target.closest("button[data-role]") : null;
      if (b && !b.disabled) setRole(b.dataset.role);
    });
    if (lbEl) lbEl.addEventListener("click", (ev) => {
      const b = ev.target && ev.target.closest ? ev.target.closest("button[data-lb]") : null;
      if (b && !b.disabled) setLbEnabled(b.dataset.lb === "1");
    });
    if (histEl) histEl.addEventListener("click", (ev) => {   // the window buttons re-render the card
      const b = ev.target && ev.target.closest ? ev.target.closest("button[data-hist]") : null;
      if (!b || b.disabled) return;
      const h = Number(b.dataset.hist);
      if (h > 0 && h !== histHours) { histHours = h; lastFetch = 0; histFetch = 0; refresh(); }
    });
    window.addEventListener("resize", () => {               // the chart is a canvas: redraw on resize
      clearTimeout(histResize);
      histResize = setTimeout(() => { if (!histGone && hist) renderHistory(); }, 200);
    });
    // safety net: if the shell ever forgets the tab-switch hook, opening Monitor still loads data
    const tabBtn = $("tab-btn-monitor");
    if (tabBtn) tabBtn.addEventListener("click", () => setTimeout(refresh, 0));
    renderRole(); renderLb(); renderSlots(); renderHistory();   // paint the unknown/unavailable state right away
    refresh();
  }

  V.monitorExtras = { init, refresh };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();

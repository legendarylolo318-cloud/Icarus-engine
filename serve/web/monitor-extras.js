// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// serve/web/monitor-extras.js - Monitor tab additions (UI remake Phase 3, Part C).
//
// Three cards rendered into containers the shell adds inside #view-monitor:
//   #mon-role   this PC's role: a Main/Helper toggle (GET /helpers reads local_role,
//               POST /helpers/local-role writes it).  v1 is LOCAL only: every PC sets
//               its own role here; there is no remote control.
//   #mon-lb     the reverse proxy: an enable/disable toggle (POST /lb/enable) plus a
//               status card from GET /lb/status - listen address, each backend (host,
//               live connection count, ok/failover), the service's active state and
//               the pool ceiling.
//   #mon-slots  slot count x PC count = pool ceiling, so the user sees how many
//               parallel requests or sub-agents the setup supports (now 3 x 2 = 6).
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
  let lastFetch = 0;                      // throttle: the shell may refresh() every metrics poll (~1 s)
  const rendered = { role: "", lb: "", slots: "" };   // skip identical re-renders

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
    await Promise.all([loadRole(), loadLb()]);
    renderRole(); renderLb(); renderSlots();
  }

  function init() {
    const roleEl = $("mon-role"), lbEl = $("mon-lb"), slotsEl = $("mon-slots");
    if (!roleEl && !lbEl && !slotsEl) return;     // the shell has not added the containers yet
    // delegated clicks: the cards re-render, so handlers live on the containers, not the buttons
    if (roleEl) roleEl.addEventListener("click", (ev) => {
      const b = ev.target && ev.target.closest ? ev.target.closest("button[data-role]") : null;
      if (b && !b.disabled) setRole(b.dataset.role);
    });
    if (lbEl) lbEl.addEventListener("click", (ev) => {
      const b = ev.target && ev.target.closest ? ev.target.closest("button[data-lb]") : null;
      if (b && !b.disabled) setLbEnabled(b.dataset.lb === "1");
    });
    // safety net: if the shell ever forgets the tab-switch hook, opening Monitor still loads data
    const tabBtn = $("tab-btn-monitor");
    if (tabBtn) tabBtn.addEventListener("click", () => setTimeout(refresh, 0));
    renderRole(); renderLb(); renderSlots();      // paint the unknown/unavailable state right away
    refresh();
  }

  V.monitorExtras = { init, refresh };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();

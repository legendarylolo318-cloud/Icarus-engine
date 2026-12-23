// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// serve/web/modals.js - the two overlays the shell opens into #modal-root: the per-model Flags editor (the Models
// view's Flags button calls openFlags(id)) and the About modal (openAbout), which carries the content that left the
// About tab: overview, model terms and software licenses.  Vanilla JS, no build step; the app.js globals ($, tr,
// headers, health, toast) are available because this file loads after app.js.  Everything is defensive: #modal-root
// may not exist yet (no-op), the endpoints may not answer (graceful "unavailable"), and no element is assumed.
/* global tr, headers, toast, health, store, apiKey, $ */
(() => {
  "use strict";
  const V = (window.IcarusViews = window.IcarusViews || {});

  // ------------------------------------------------------------------ small local helpers (defensive copies)
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const byId = (id) => { try { return typeof $ === "function" ? $(id) : document.getElementById(id); } catch (e) { return document.getElementById(id); } };
  const t = (key, fallback, vars) => { try { return typeof tr === "function" ? tr(key, fallback, vars) : fallback; } catch (e) { return fallback; } };
  const hdrs = (json) => {
    try { if (typeof headers === "function") return headers(json); } catch (e) { /* fall through */ }
    return json ? { "Content-Type": "application/json" } : {};
  };
  const say = (kind, title, text, ms) => { try { if (typeof toast === "function") toast(kind, title, text || "", ms || 3500); } catch (e) { /* no toasts */ } };
  const liveHealth = () => { try { return (typeof health !== "undefined" && health) || {}; } catch (e) { return {}; } };
  const fmtN = (n, d = 0) => (n == null || Number.isNaN(Number(n)) ? "–" : Number(n).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }));
  const sget = (k, d) => {
    try { if (typeof store !== "undefined" && store && store.get) return store.get(k, d); } catch (e) { /* ignore */ }
    try { const v = localStorage.getItem("xestrata." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; }
  };
  const sset = (k, v) => {
    try { if (typeof store !== "undefined" && store && store.set) { if (store.set(k, v)) return true; } } catch (e) { /* ignore */ }
    try { localStorage.setItem("xestrata." + k, JSON.stringify(v)); return true; } catch (e) { return false; }
  };
  const sdel = (k) => {
    try { if (typeof store !== "undefined" && store && store.del) { store.del(k); return; } } catch (e) { /* ignore */ }
    try { localStorage.removeItem("xestrata." + k); } catch (e) { /* ignore */ }
  };
  async function getJson(url) {
    const r = await fetch(url, { headers: hdrs(false), cache: "no-store" });
    let j = null;
    try { j = await r.json(); } catch (e) { j = null; }
    if (!r.ok) throw new Error((j && j.error && (j.error.message || j.error)) || "HTTP " + r.status);
    return j;
  }
  async function postJson(url, body) {
    const r = await fetch(url, { method: "POST", headers: hdrs(true), body: JSON.stringify(body || {}) });
    let j = {};
    try { j = await r.json(); } catch (e) { j = {}; }
    if (!r.ok) throw new Error((j && j.error && (j.error.message || j.error)) || "HTTP " + r.status);
    return j;
  }

  // ------------------------------------------------------------------ the styles (injected once; only --st-* tokens)
  const CSS = `
dialog.icm-dialog { margin: auto; padding: 0; border: 1px solid var(--st-line); border-radius: var(--st-r-lg);
  background: var(--st-surface); color: var(--st-ink); box-shadow: var(--st-sh-pop);
  width: min(94vw, 760px); max-width: min(94vw, 760px); max-height: 88vh; overflow: hidden; }
dialog.icm-dialog--about { width: min(94vw, 880px); max-width: min(94vw, 880px); }
dialog.icm-dialog[open] { display: flex; flex-direction: column; }
dialog.icm-dialog::backdrop { background: color-mix(in srgb, var(--st-bg) 62%, transparent);
  -webkit-backdrop-filter: blur(6px); backdrop-filter: blur(6px); }
.icm-head { flex: none; display: flex; align-items: center; gap: var(--st-s-2); padding: 8px 8px 8px 16px; border-bottom: 1px solid var(--st-line); }
.icm-title { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.icm-body { flex: 1 1 auto; min-height: 0; overflow: auto; padding: var(--st-s-4); display: flex; flex-direction: column; gap: var(--st-s-4); }
.icm-foot { flex: none; display: flex; align-items: center; gap: var(--st-s-3); padding: 10px 16px; border-top: 1px solid var(--st-line); }
.icm-foot:empty { display: none; }
.icm-msg { flex: 1; margin: 0; min-width: 0; }
.icm-foot .icm-cancel { background: var(--st-danger); border: 1px solid var(--st-danger); color: var(--st-ink); }
.icm-foot .icm-cancel:hover { background: var(--st-danger-text); border-color: var(--st-danger-text); }
.icm-subtabs { flex: none; }
.icm-panel { display: flex; flex-direction: column; gap: var(--st-s-4); }
.icm-panel[hidden] { display: none; }
.icm-flags { display: flex; flex-direction: column; gap: var(--st-s-3); }
.icm-flag { display: flex; flex-direction: column; gap: var(--st-s-1); }
.icm-flag > label { display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px; font-size: var(--st-fs-sm); color: var(--st-ink-soft); }
.icm-flag code, .icm-readonly code { font: 400 var(--st-fs-xs) var(--st-font-mono); color: var(--st-ink-muted); }
.icm-flag .st-input { width: 100%; max-width: 420px; }
.icm-readonly { display: flex; flex-wrap: wrap; justify-content: space-between; gap: var(--st-s-2);
  padding: var(--st-s-2) 0; border-top: 1px solid var(--st-line-soft); font-size: var(--st-fs-sm); color: var(--st-ink-soft); }
.icm-argfield { display: flex; flex-direction: column; gap: var(--st-s-2); }
.icm-argfield textarea { width: 100%; min-height: 76px; resize: vertical; font: 400 var(--st-fs-sm) var(--st-font-mono); }
.icm-note { margin: 0; }
@media (max-width: 640px) {
  dialog.icm-dialog { width: 96vw; max-width: 96vw; max-height: 92vh; }
  .icm-body { padding: var(--st-s-3); }
}`;
  let cssDone = false;
  function ensureCss() {
    if (cssDone || byId("icarus-modals-css")) { cssDone = true; return; }
    const s = document.createElement("style");
    s.id = "icarus-modals-css";
    s.textContent = CSS;
    (document.head || document.documentElement).appendChild(s);
    cssDone = true;
  }

  // ------------------------------------------------------------------ the dialog shell (into #modal-root)
  const modalRoot = () => byId("modal-root");
  function showRoot(on) { const el = modalRoot(); if (el && "hidden" in el) el.hidden = !on; }
  function buildDialog(opts) {
    const d = document.createElement("dialog");
    d.className = "icm-dialog" + (opts.cls ? " " + opts.cls : "");
    d.setAttribute("aria-label", opts.label || "");
    d.innerHTML =
      '<div class="icm-head"><span class="card-title icm-title"></span>' +
      '<button type="button" class="st-btn st-btn--icon icm-x" data-icm-close aria-label="' + esc(t("close", "Close")) + '">' +
      '<svg class="st-icon" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M6 6L18 18M18 6L6 18" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg></button></div>' +
      '<div class="icm-body"></div><div class="icm-foot"></div>';
    d.querySelector("[data-icm-close]").onclick = () => { try { d.close(); } catch (e) { /* not open */ } };
    d.addEventListener("click", (e) => { if (e.target === d) { try { d.close(); } catch (e2) { /* ignore */ } } });   // the backdrop: outside the box
    d.addEventListener("close", () => {
      if (typeof d._icmCleanup === "function") { try { d._icmCleanup(); } catch (e) { /* ignore */ } }
      showRoot(false);
    });
    const el = modalRoot();
    if (!el) return null;
    el.appendChild(d);
    return d;
  }
  const setTitle = (d, text) => { const el = d.querySelector(".icm-title"); if (el) el.textContent = text; };
  const setMsg = (d, text) => { const el = d.querySelector(".icm-msg"); if (el) el.textContent = text || ""; };

  let flagsDlg = null, aboutDlg = null;
  let flags = null;          // {id, name, gen, rows, argsEl, argsKey, argsOriginal, dirty}
  let about = null;          // {sub, ovGen, termsTimer}
  let flagsGen = 0;
  let lastAboutSub = "overview";

  function close() {
    for (const d of [flagsDlg, aboutDlg]) { try { if (d && d.open) d.close(); } catch (e) { /* ignore */ } }
    showRoot(false);
  }

  // ------------------------------------------------------------------ Flags: the per-model config flags
  function buildFlagsShell() {
    const d = buildDialog({ cls: "icm-dialog--flags", label: t("flags.title", "Model flags") });
    if (!d) return null;
    const foot = d.querySelector(".icm-foot");
    foot.innerHTML =
      '<p class="icm-msg muted small" role="status"></p>' +
      '<button type="button" class="st-btn icm-cancel" data-icm-cancel></button>' +
      '<button type="button" class="st-btn st-btn--primary" data-icm-save></button>';
    foot.querySelector("[data-icm-cancel]").textContent = t("flags.cancel", "Cancel");
    foot.querySelector("[data-icm-save]").textContent = t("flags.save", "Save");
    foot.querySelector("[data-icm-cancel]").onclick = () => { try { d.close(); } catch (e) { /* ignore */ } };
    foot.querySelector("[data-icm-save]").onclick = saveFlags;
    return d;
  }

  async function openFlags(modelId) {
    const el = modalRoot();
    if (!el) return;                       // the shell has not added #modal-root: no-op
    ensureCss();
    try { if (aboutDlg && aboutDlg.open) aboutDlg.close(); } catch (e) { /* ignore */ }
    if (!flagsDlg) flagsDlg = buildFlagsShell();
    if (!flagsDlg) return;
    const d = flagsDlg;
    const id = String(modelId == null ? "" : modelId).trim() || String(liveHealth().model || "");
    flags = { id, name: id, gen: ++flagsGen, rows: [], argsEl: null, argsKey: "custom_args", argsOriginal: "", dirty: false };
    const name = () => flags.name || flags.id || t("flags.thisModel", "this model");
    setTitle(d, t("flags.titleFor", "Flags for {name}", { name: name() }));
    const body = d.querySelector(".icm-body");
    body.innerHTML = '<p class="muted small">' + esc(t("switch.loading", "Loading {name}…", { name: name() })) + "</p>";
    setMsg(d, "");
    showRoot(true);
    if (!d.open) { try { d.showModal(); } catch (e) { /* already open */ } }
    loadFlagsData(d, id);
  }

  async function loadFlagsData(d, id) {
    const gen = flags ? flags.gen : -1;
    const mine = () => !!flags && flags.gen === gen && d.open;
    let regModel = null;
    try {
      const reg = await getJson("models/registry");
      const list = reg && Array.isArray(reg.models) ? reg.models : [];
      regModel = list.find((m) => m && (m.id === id || m.title === id)) || null;
    } catch (e) { regModel = null; }       // the endpoint may not exist yet
    if (mine()) {
      if (regModel && regModel.title) {
        flags.name = String(regModel.title);
        setTitle(d, t("flags.titleFor", "Flags for {name}", { name: name0(flags) }));
      } else if (id) {
        try {
          const sw = await getJson("switcher");
          const ch = sw && sw.choices;
          if (ch && ch[id]) { flags.name = String(ch[id]); setTitle(d, t("flags.titleFor", "Flags for {name}", { name: name0(flags) })); }
        } catch (e) { /* keep the id as the name */ }
      }
    }
    let cfg = null, cfgErr = "";
    try { cfg = await getJson(id ? "config?model=" + encodeURIComponent(id) : "config"); } catch (e) {
      cfg = null;
      cfgErr = String((e && e.message) || e || "");
    }
    if (!mine()) return;
    renderFlags(cfg, regModel, cfgErr);
  }
  const name0 = (f) => (f && (f.name || f.id)) || "";

  function flagInput(k, idx, ph) {
    const id = "icm-flag-" + idx;
    const v = k.value;
    if (k.kind === "bool") {
      const sel = v === true ? "true" : v === false ? "false" : "";
      return '<select class="st-input" id="' + id + '">' +
        '<option value=""' + (sel === "" ? " selected" : "") + ">" + esc(ph) + "</option>" +
        '<option value="true"' + (sel === "true" ? " selected" : "") + ">true</option>" +
        '<option value="false"' + (sel === "false" ? " selected" : "") + ">false</option></select>";
    }
    if (k.kind === "secret") {
      return '<input class="st-input" id="' + id + '" type="password" value="" autocomplete="off" placeholder="' +
        esc(k.set ? t("about.cfgSecretSet", "set (type to replace)") : t("about.cfgSecretUnset", "not set")) + '">' +
        (k.set ? ' <button type="button" class="st-btn st-btn--secondary" data-flag-clear="' + idx + '">' + esc(t("about.cfgClear", "Clear")) + "</button>" : "");
    }
    const text = v == null ? "" : v === "" ? "off" : Array.isArray(v) ? v.join(", ") : String(v);
    const numAttrs = k.kind === "number"
      ? ' type="number" step="' + esc(k.step != null ? String(k.step) : "any") + '" min="' + esc(k.min != null ? String(k.min) : "0") + '"'
      : ' type="text"';
    const hint = k.default != null ? String(k.default) + " (" + ph + ")" : ph;
    return '<input class="st-input" id="' + id + '"' + numAttrs +
      ' value="' + esc(text) + '" placeholder="' + esc(hint) + '" autocomplete="off">';
  }

  function renderFlags(cfg, regModel, cfgErr) {
    const d = flagsDlg, f = flags;
    if (!d || !f) return;
    const saveBtn = d.querySelector("[data-icm-save]");
    if (saveBtn) saveBtn.disabled = !cfg;
    const keys = cfg && Array.isArray(cfg.keys) ? cfg.keys.filter((k) => k && k.key) : [];
    const argNames = ["custom_args", "args", "extra_args"];
    const argKey = keys.find((k) => argNames.indexOf(k.key) >= 0) || null;
    f.argsKey = argKey ? argKey.key : "custom_args";
    f.rows = [];
    const parts = [];
    if (cfg && cfg.file) parts.push('<p class="muted small icm-note">' + esc(cfg.file) + "</p>");
    if (!cfg) {
      parts.push('<p class="muted small">' + esc(cfgErr || t("flags.unavailable", "Flag list unavailable: the server did not answer.")) + "</p>");
      const body = d.querySelector(".icm-body");
      body.innerHTML = parts.join("");
      f.argsEl = null;
      setMsg(d, "");
      return;
    }
    const everyFile = (cfg && cfg.global_file) || "settings.json";
    const flagBox = [];
    for (const k of keys) {
      const scopes = k.scopes || ["model"];
      if (argKey && k.key === argKey.key) continue;
      if (scopes.indexOf("model") < 0) {
        const v = k.value == null || k.value === "" ? "–" : Array.isArray(k.value) ? k.value.join(", ") : String(k.value);
        flagBox.push('<div class="icm-readonly"><span>' + esc(k.help || k.key) + " <code>" + esc(k.key) + "</code></span>" +
          '<span class="muted small">' + esc(v) + " · " + esc(t("about.cfgEvery", "Every model ({file})", { file: everyFile })) + "</span></div>");
        continue;
      }
      const idx = f.rows.length;
      const ph = scopes.indexOf("global") >= 0 ? t("about.cfgAsEvery", "as for every model") : t("about.cfgDefault", "default");
      const inUse = k.effective != null && k.effective !== ""
        ? t("about.cfgInUse", "in use: {value} ({from})", { value: k.effective, from: k.from === "model" ? t("about.cfgThisModel", "this model") : t("about.cfgEveryModel", "every model") })
        : t("about.cfgInUseNone", "in use: none");
      flagBox.push('<div class="icm-flag"><label for="icm-flag-' + idx + '" title="' + esc(k.help || k.key) + '">' +
        esc(k.help || k.key) + " <code>" + esc(k.key) + "</code></label>" +
        flagInput(k, idx, ph) + '<span class="muted small">' + esc(inUse) + "</span></div>");
      f.rows.push({ k, original: k.value });
    }
    if (flagBox.length) parts.push('<div class="icm-flags">' + flagBox.join("") + "</div>");
    // the free-form engine arguments: stored custom_args wins; fall back to any registry args/flags
    const storedArgs = argKey && argKey.value != null ? (Array.isArray(argKey.value) ? argKey.value.join(" ") : String(argKey.value)) : "";
    let argsInit = storedArgs;
    if (!argsInit && regModel) {
      const a = regModel.args != null ? regModel.args : regModel.flags;
      if (Array.isArray(a)) argsInit = a.join(" ");
      else if (typeof a === "string") argsInit = a;
    }
    f.argsOriginal = storedArgs;
    parts.push('<div class="icm-argfield"><label class="st-label" for="icm-flag-args">' + esc(t("flags.args", "Custom engine arguments")) + "</label>" +
      '<textarea class="st-input" id="icm-flag-args" rows="3" spellcheck="false">' + esc(argsInit) + "</textarea>" +
      '<span class="muted small">' + esc(t("flags.argsNote", "Added to the model's engine command when it starts. Empty uses the defaults.")) + "</span></div>");
    const body = d.querySelector(".icm-body");
    body.innerHTML = parts.join("");
    f.argsEl = body.querySelector("#icm-flag-args");
    if (f.argsEl) f.argsEl.oninput = () => { f.dirty = true; };
    for (const el of body.querySelectorAll(".icm-flag .st-input, .icm-flag select")) el.oninput = () => { f.dirty = true; };
    for (const b of body.querySelectorAll("[data-flag-clear]")) {
      b.onclick = () => {
        const target = body.querySelector("#icm-flag-" + b.dataset.flagClear);
        if (target) { target.value = ""; f.dirty = true; target.focus(); }
      };
    }
    setMsg(d, "");
  }

  function parseFlag(k, raw) {
    const s = String(raw == null ? "" : raw).trim();
    if (s === "") return null;
    if (k.kind === "bool") return s === "true";
    if (k.kind === "enum") return s;
    if (s.toLowerCase() === "off") return "";
    if (k.kind === "number") return Number(s);
    return s;
  }
  const flagNorm = (x) => (x == null || x === "" ? null : Array.isArray(x) ? x.join(", ") : x);
  const flagSame = (a, b) => {
    const x = flagNorm(a), y = flagNorm(b);
    return x == null && y == null ? true : String(x) === String(y);
  };

  async function saveFlags() {
    const f = flags, d = flagsDlg;
    if (!f || !d || !d.open) return;
    const set = {};
    f.rows.forEach((row, i) => {
      const el = d.querySelector("#icm-flag-" + i);
      if (!el) return;
      const v = parseFlag(row.k, el.value);
      if (!flagSame(v, row.original)) set[row.k.key] = v;
    });
    if (f.argsEl) {
      const v = f.argsEl.value.trim() === "" ? null : f.argsEl.value.trim();
      if (!flagSame(v, f.argsOriginal)) set[f.argsKey] = v;
    }
    if (!Object.keys(set).length) { setMsg(d, t("about.cfgNothing", "Nothing changed.")); return; }
    const btn = d.querySelector("[data-icm-save]");
    if (btn) btn.disabled = true;
    try {
      const reqBody = f.id ? { set, scope: "model", model: f.id } : { set, scope: "model" };
      const b = await postJson("config", reqBody);
      const changed = b && Array.isArray(b.changed) ? b.changed : Object.keys(set);
      say("success", t("flags.saved", "Flags saved"),
          changed.length ? t("about.cfgSaved", "Saved ({keys}). Start the model again to use it.", { keys: changed.join(", ") }) : "", 6000);
      try { d.close(); } catch (e) { /* ignore */ }
    } catch (e) {
      const text = String((e && e.message) || e);
      setMsg(d, text);
      say("error", t("about.cfgNotSaved", "Not saved"), text, 6000);
    } finally {
      const btn2 = d.querySelector("[data-icm-save]");
      if (btn2) btn2.disabled = false;
    }
  }

  // ------------------------------------------------------------------ About: overview / model terms / licenses
  const TERM_ROLES = {
    model: () => t("terms.roleModel", "Text model"),
    mmproj: () => t("terms.roleMmproj", "Picture reader of the text model"),
    image: () => t("terms.roleImage", "Image model"),
    tool: () => t("terms.roleTool", "Image tool"),
    lora: () => t("terms.roleLora", "LoRA"),
    translation: () => t("terms.roleTranslation", "Translation model"),
    speed_projection: () => t("about.projection", "Experimental speed projection"),
  };
  function textBlockHtml(tx) {
    const x = tx || {};
    const link = x.url ? ` · <a href="${esc(x.url)}" target="_blank" rel="noopener noreferrer">${esc(t("terms.original", "original"))}</a>` : "";
    return x.text != null
      ? `<details><summary>${esc(x.name)}${x.source ? ` (${esc(x.source)})` : ""}</summary><pre>${esc(x.text)}</pre></details>${link ? `<p class="muted small">${link.slice(3)}</p>` : ""}`
      : `<p class="muted small">${esc(x.name)}: ${esc(t("terms.notHere", "not on this PC yet"))}${link}</p>`;
  }
  function factsHtml(rows) {
    return rows.filter((r) => r[1] != null && r[1] !== "").map(([k, v, copy]) =>
      `<dt>${esc(k)}</dt><dd>${copy ? `<code>${esc(v)}</code><button type="button" class="st-btn st-btn--icon" data-copy="${esc(v)}" aria-label="${esc(t("chat.copy", "Copy"))}"><svg class="st-icon" aria-hidden="true"><use href="web/sprite.svg#i-copy"/></svg></button>` : esc(v)}</dd>`).join("");
  }
  const card = (title, inner) => '<div class="st-card"><span class="card-title">' + esc(title) + "</span>" + inner + "</div>";
  function visionText(eng) {
    const v = eng.vision;
    if (v === undefined) return eng.images ? t("about.on", "on") : t("img.off", "off");
    if (!v) return t("img.off", "off");
    if (v.error) return t("about.visionOff", "off: {error}", { error: v.error });
    const vars = { n: fmtN(v.max_tokens), fallback: v.fallback ? t("about.visionFallback", " (the configured encoder did not start: {why})", { why: v.fallback }) : "" };
    return /GPU/.test(v.encoder || "") ? t("about.visionGpu", "on the GPU, up to {n} tokens a picture{fallback}", vars)
                                       : t("about.visionCpu", "on the CPU, up to {n} tokens a picture{fallback}", vars);
  }

  function buildAboutShell() {
    const d = aboutDlg;
    const subs = [["overview", t("about.tabOverview", "Overview")], ["terms", t("about.tabTerms", "Model terms")], ["licenses", t("about.tabLicenses", "Licenses")]];
    const body = d.querySelector(".icm-body");
    body.innerHTML =
      '<div class="st-tabs icm-subtabs" role="tablist" aria-label="' + esc(t("tab.about", "About")) + '">' +
      subs.map(([s, label]) => '<button type="button" role="tab" class="st-tab" id="icm-tab-' + s + '" data-icm-sub="' + s + '" aria-controls="icm-about-' + s + '" aria-selected="false">' + esc(label) + "</button>").join("") +
      "</div>" +
      subs.map(([s]) => '<div class="icm-panel" id="icm-about-' + s + '" role="tabpanel" aria-labelledby="icm-tab-' + s + '" hidden></div>').join("");
    for (const b of body.querySelectorAll("[data-icm-sub]")) b.onclick = () => aboutSub(b.dataset.icmSub);
    setTitle(d, t("tab.about", "About"));
  }

  async function openAbout() {
    const el = modalRoot();
    if (!el) return;                       // the shell has not added #modal-root: no-op
    ensureCss();
    try { if (flagsDlg && flagsDlg.open) flagsDlg.close(); } catch (e) { /* ignore */ }
    if (!aboutDlg) {
      aboutDlg = buildDialog({ cls: "icm-dialog--about", label: t("tab.about", "About") });
      if (!aboutDlg) return;
      buildAboutShell();
    }
    about = { sub: lastAboutSub, ovGen: 0, termsTimer: null };
    aboutDlg._icmCleanup = () => { if (about && about.termsTimer) { clearTimeout(about.termsTimer); about.termsTimer = null; } };
    showRoot(true);
    if (!aboutDlg.open) { try { aboutDlg.showModal(); } catch (e) { /* already open */ } }
    aboutSub(about.sub);
  }

  function aboutSub(sub) {
    if (!about || !aboutDlg) return;
    about.sub = ["overview", "terms", "licenses"].indexOf(sub) >= 0 ? sub : "overview";
    lastAboutSub = about.sub;
    const d = aboutDlg;
    for (const b of d.querySelectorAll("[data-icm-sub]")) b.setAttribute("aria-selected", String(b.dataset.icmSub === about.sub));
    for (const k of ["overview", "terms", "licenses"]) { const p = byId("icm-about-" + k); if (p) p.hidden = k !== about.sub; }
    if (about.termsTimer) { clearTimeout(about.termsTimer); about.termsTimer = null; }
    if (about.sub === "overview") renderOverview();
    else if (about.sub === "terms") renderTerms();
    else renderLicenses();
  }

  async function renderOverview() {
    if (!about) return;
    const gen = ++about.ovGen;
    const panel = byId("icm-about-overview");
    if (!panel) return;
    panel.innerHTML = '<p class="muted small">' + esc(t("modals.loading", "Loading…")) + "</p>";
    const modelNow = String(liveHealth().model || "");
    const [m, u, pr] = await Promise.all([
      getJson("metrics").catch(() => null),
      getJson("update").catch(() => null),
      getJson(modelNow ? "props?model=" + encodeURIComponent(modelNow) : "props").catch(() => null),
    ]);
    if (!about || about.ovGen !== gen || about.sub !== "overview" || !aboutDlg || !aboutDlg.open) return;
    const eng = (m && m.engine) || {};
    const hw = (m && m.hardware) || {};
    const stx = (m && m.hardware_static) || {};
    const model = eng.model || (pr && pr.model_alias) || modelNow;
    const kvNames = { int8: t("about.kv8", "8-bit"), q4_0: t("about.kv4", "4-bit (Hadamard-rotated)"), fp16: t("about.kv16", "16-bit") };
    const kv = kvNames[eng.kv] || eng.kv;
    const drafts = Math.max(0, (eng.mtp_max || eng.spec || 0) - 1);
    const ctx = eng.max_context || (pr && pr.default_generation_settings && pr.default_generation_settings.n_ctx) || 0;
    const engineRows = [
      [t("switch.model", "Model"), model || null],
      [t("about.engine", "Engine"), eng.version ? "v" + eng.version : (pr && pr.build_info) || t("about.fromSource", "built from source")],
      [t("about.context", "Context"), ctx ? t("chat.tokens", "{n} tokens", { n: fmtN(ctx) }) : null],
      [t("about.kv", "KV cache"), !kv ? null : eng.kv_resident ? t("about.kvStreamed", "{kv}, streamed: {n} positions per layer in VRAM, the rest in RAM", { kv, n: fmtN(eng.kv_resident) }) : t("about.kvAll", "{kv}, all in VRAM", { kv })],
      [t("mon.expertsVram", "Experts in VRAM"), eng.expert_slots ? fmtN(eng.expert_slots) + " (" + fmtN(((eng.expert_cache_mib || 0) * 1048576) / 1073741824, 1) + " GB)" : null],
      [t("about.spec", "Speculation"), !eng.spec ? null : eng.lookup ? t("about.specLookup", "MTP drafts up to {n} tokens, prompt lookup on", { n: drafts }) : t("about.specMtp", "MTP drafts up to {n} tokens", { n: drafts })],
      [t("about.vision", "Reading images"), visionText(eng)],
      [t("igc.label", "Intel compiler"), eng.igc_workaround && eng.igc_workaround !== "none" ? t("igc.about", "IGC {version} has a bug (2.27 to 2.30 miscompile some reads for Xe2 and later GPUs); Icarus works around it, the decode of short prompts up to 10% slower. For full speed, use Fedora 44 or 45 (their IGC is 2.32 or later), or install with Podman (Fedora 45 inside).", { version: eng.igc_workaround }) : null],
      [t("xekernel.label", "Linux kernel"), m && m.xe_kernel ? t("xekernel.about", "Linux {version} lacks the fix of the xe driver's CVE-2026-68264 (a GPU memory bind that is retried can crash the driver). Update the kernel; a container (Podman, incus) runs on the host's kernel.", { version: m.xe_kernel }) : null],
      [t("svm.label", "xe driver's SVM"), eng.svm_workaround && eng.svm_workaround !== "none" ? t("svm.about", "Linux {version} has the xe driver's drm/pagemap bug (Ubuntu's 7.0.0 from ABI 40 on): a page its SVM moves can oops the kernel or leak memory silently. Icarus works around nothing here; use Fedora 44 or 45, or a kernel without the error (Ubuntu's 7.0.0-38 or earlier, or the build with the fix).", { version: eng.svm_workaround }) : null],
    ];
    const hwRows = [
      ["GPU", stx.gpu_name ? stx.gpu_name + (hw.gpu_mem_total ? ", " + fmtN(hw.gpu_mem_total / 1073741824, 0) + " GB" : "") : t("about.gpuUnreadable", "not readable (xe driver)")],
      ["CPU", !stx.cpu_name ? null : stx.threads ? t("about.cpuThreads", "{name}, {threads} threads", { name: stx.cpu_name, threads: stx.threads }) : stx.cpu_name],
      ["RAM", hw.ram_total ? fmtN(hw.ram_total / 1073741824, 0) + " GB" : null],
    ];
    let updateInner;
    if (u) {
      const when = u.checked_at ? new Date(u.checked_at * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : null;
      const checked = when ? when + (u.automatic ? "" : " " + t("update.autoOffNote", "(automatic checks off)"))
                           : (u.automatic ? t("update.notYet", "not yet") : t("update.autoOff", "automatic checks off"));
      updateInner = '<dl class="facts">' + factsHtml([
        [t("update.version", "This version"), u.current != null ? "xe" + u.current : null],
        [t("update.latest", "Latest release"), u.tag ? u.tag + " " + (u.newer ? t("update.newer", "(newer)") : t("update.isLatest", "(up to date)")) : null],
        [t("update.checked", "Checked"), checked],
      ]) + "</dl>" +
        (u.newer ? '<p class="small">' + (u.url ? '<a href="' + esc(u.url) + '" target="_blank" rel="noopener noreferrer">' + esc(t("update.notes", "Release notes of {tag}", { tag: u.tag })) + "</a>. " : "") + esc(t("update.how", "To update: {how}.", { how: u.how })) + "</p>" : "") +
        (u.error ? '<p class="msg-error small">' + esc(u.error) + "</p>" : "");
    } else {
      updateInner = '<p class="muted small">' + esc(t("modals.unavailable", "Unavailable")) + "</p>";
    }
    updateInner += '<div class="cfg-actions"><button type="button" class="st-btn st-btn--secondary" data-icm-update></button></div>';
    const base = location.origin;
    const apiRows = [
      [t("about.openaiUrl", "OpenAI base URL"), base + "/v1", true],
      [t("about.anthropicUrl", "Anthropic base URL"), base, true],
      [t("about.modelName", "Model name"), model || null, true],
    ];
    panel.innerHTML =
      card(t("about.engineTitle", "Model and engine"), '<dl class="facts">' + factsHtml(engineRows) + "</dl>") +
      card(t("about.pc", "This PC"), '<dl class="facts">' + factsHtml(hwRows) + "</dl>") +
      card(t("update.title", "Updates"), updateInner) +
      card(t("about.connect", "Connect your tools"),
        '<p class="muted">' + esc(t("about.connectNote", "Any OpenAI- or Anthropic-compatible client works with these addresses.")) + "</p>" +
        '<dl class="facts">' + factsHtml(apiRows) + "</dl>") +
      settingsCardHtml();
    wireOverview(panel);
  }

  function settingsCardHtml() {
    return '<div class="st-card"><span class="card-title">' + esc(t("drawer.short", "Settings")) + "</span>" +
      '<div class="st-field"><label class="st-label" for="icm-apikey"><span>' + esc(t("about.apiKey", "API key")) + '</span> <output>' + esc(t("about.apiKeyNote", "only if the server was started with one")) + '</output></label>' +
      '<input class="st-input" id="icm-apikey" type="password" autocomplete="off" placeholder="' + esc(t("about.apiKeyNone", "Not needed")) + '"></div>' +
      '<div class="st-field"><label class="st-label" for="icm-lang">' + esc(t("settings.language", "Language")) + '</label><select class="st-input" id="icm-lang"></select>' +
      '<span class="muted small">' + esc(t("settings.languageNote", "Messages from the server and the engine (errors, the stages of an image job) stay in English.")) + "</span></div>" +
      '<div class="toggle-row"><span>' + esc(t("about.dark", "Dark theme")) + '</span>' +
      '<button type="button" class="st-toggle" id="icm-dark" role="switch" aria-checked="false" aria-label="' + esc(t("about.dark", "Dark theme")) + '"></button></div>' +
      '<p class="muted small"><a href="/api-monitor">' + esc(t("about.monitorLink", "API request monitor (last 100 requests and answers)")) + "</a></p>" +
      '<p class="muted small"><span>' + esc(t("about.kept", "Chats, settings and the key are kept in this browser only.")) + "</span> " +
      '<a href="https://github.com/legendarylolo318-cloud/Icarus-engine" target="_blank" rel="noopener noreferrer">' + esc(t("about.github", "Icarus on GitHub")) + "</a></p></div>";
  }

  function wireOverview(panel) {
    const chk = panel.querySelector("[data-icm-update]");
    if (chk) {
      chk.textContent = t("update.check", "Check now");
      chk.onclick = async () => {
        chk.disabled = true;
        try { await postJson("update", {}); } catch (e) { /* an older server: no check */ }
        if (about && aboutDlg && aboutDlg.open && about.sub === "overview") renderOverview();
      };
    }
    const keyEl = panel.querySelector("#icm-apikey");
    if (keyEl) {
      keyEl.value = String(sget("apikey", "") || "");
      const save = (notify) => {
        const v = keyEl.value.trim();
        try { apiKey = v; } catch (e) { /* no app.js key binding to update */ }
        const saved = sset("apikey", v);
        if (notify) {
          if (saved) say("success", t("about.keySaved", "API key saved"), t("about.keySavedText", "Kept in this browser only."));
          else say("warn", t("about.keyPageOnly", "API key used for this page only"), t("about.keyPageOnlyText", "Browser storage is unavailable. Enter it again after reloading."));
        }
      };
      keyEl.oninput = () => save(false);
      keyEl.onchange = () => save(true);
    }
    const langEl = panel.querySelector("#icm-lang");
    if (langEl) {
      const I = window.StrataI18n;
      const langs = I && Array.isArray(I.LANGUAGES) ? I.LANGUAGES : [];
      const savedLang = String(sget("lang", "") || "");
      let html = '<option value="auto">' + esc(t("settings.languageAuto", "Automatic (browser language)")) + "</option>";
      for (const entry of langs) html += '<option value="' + esc(entry[0]) + '"' + (entry[0] === savedLang ? " selected" : "") + ">" + esc(entry[1]) + "</option>";
      langEl.innerHTML = html;
      langEl.onchange = async () => {
        if (!I) return;
        const v = langEl.value;
        if (v === "auto") sdel("lang"); else sset("lang", v);
        try { await I.setLanguage(v === "auto" ? I.choose(null, null, navigator.languages || [navigator.language]) : v); } catch (e) { /* keep what is there */ }
        if (about && aboutDlg && aboutDlg.open) aboutSub(about.sub);   // the modal's own labels in the new language
      };
    }
    const darkEl = panel.querySelector("#icm-dark");
    if (darkEl) {
      const sync = () => {
        const on = String(document.documentElement.dataset.theme === "dark");
        darkEl.setAttribute("aria-checked", on);
        const old = byId("dark-toggle");
        if (old) old.setAttribute("aria-checked", on);
      };
      sync();
      darkEl.onclick = () => {
        const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
        document.documentElement.dataset.theme = next;
        try { localStorage.setItem("xestrata.theme", next); } catch (e) { /* ignore */ }
        try { if (typeof window.refreshPreviews === "function") window.refreshPreviews(); } catch (e) { /* ignore */ }
        try { if (typeof window.redrawCharts === "function") queueMicrotask(window.redrawCharts); } catch (e) { /* ignore */ }
        sync();
      };
    }
  }

  async function renderTerms() {
    const panel = byId("icm-about-terms");
    if (!panel) return;
    let got = null;
    try {
      const r = await fetch("v1/licenses/models", { headers: hdrs(false) });
      if (r.ok) got = await r.json();
    } catch (e) { got = null; }
    if (!about || about.sub !== "terms" || !aboutDlg || !aboutDlg.open) return;
    let inner;
    if (!got) {
      inner = '<p class="muted">' + esc(t("modals.unavailable", "Unavailable")) + "</p>";
    } else {
      const cardsHtml = (got.models || []).map(termCardHtml).join("");
      inner = cardsHtml || '<p class="muted">' + esc(t("terms.none", "No model is set up.")) + "</p>";
    }
    panel.innerHTML = '<p class="muted small">' + esc(t("terms.note", "The terms of the models this server runs now, each as its makers wrote it. The texts are kept on this PC (setup fetched them with the models).")) + "</p>" +
      '<div class="terms-list">' + inner + "</div>";
    if (got && got.fetching && about && about.sub === "terms" && aboutDlg.open) about.termsTimer = setTimeout(renderTerms, 5000);
  }

  function termCardHtml(m) {
    const mm = m || {};
    const roleFn = TERM_ROLES[mm.role];
    const role = roleFn ? roleFn() : String(mm.role || "");
    if (mm.own) {
      return '<div class="st-card"><span class="card-title">' + esc(role) + " · " + esc(mm.name) + (mm.model ? " (" + esc(mm.model) + ")" : "") + "</span>" +
        '<p class="muted">' + esc(t("terms.own", "A file of your own: its terms are those of whoever made it.")) + "</p>" +
        (mm.source ? '<p class="small">' + esc(t("terms.fetchedFrom", "Fetched from")) + ' <a href="' + esc(mm.source) + '" target="_blank" rel="noopener noreferrer">' + esc(mm.source) + "</a></p>" : "") + "</div>";
    }
    const head = [mm.title, mm.tool, mm.model].filter(Boolean).join(" · ");
    const rows = [
      [t("terms.repo", "Published as"), mm.repo],
      [t("terms.by", "By"), mm.maker || mm.by],
      [t("terms.revision", "Revision"), mm.revision ? String(mm.revision).slice(0, 12) : null],
      [t("terms.license", "License"), mm.license],
      [t("terms.cardLicense", "The model card's license field"), mm.card_license],
      [t("terms.agreed", "You agreed to it"), mm.agreed],
    ];
    return '<div class="st-card"><span class="card-title">' + esc(role) + (head ? " · " + esc(head) : "") + "</span>" +
      '<dl class="facts">' + factsHtml(rows) + "</dl>" +
      (mm.card ? '<p class="small"><a href="' + esc(mm.card) + '" target="_blank" rel="noopener noreferrer">' + esc(t("terms.card", "The model card")) + "</a></p>" : "") +
      ((mm.texts || []).map(textBlockHtml).join("") || '<p class="muted small">' + esc(t("terms.noText", "Its publisher gives no text of the license beside the name above.")) + "</p>") + "</div>";
  }

  async function renderLicenses() {
    const panel = byId("icm-about-licenses");
    if (!panel) return;
    let got = null;
    try {
      const r = await fetch("v1/licenses/software", { headers: hdrs(false) });
      if (r.ok) got = await r.json();
    } catch (e) { got = null; }
    if (!about || about.sub !== "licenses" || !aboutDlg || !aboutDlg.open) return;
    let inner;
    if (!got) {
      inner = '<p class="muted">' + esc(t("modals.unavailable", "Unavailable")) + "</p>";
    } else {
      const part = (p) => {
        const pp = p || {};
        const rows = [
          [t("terms.version", "Version"), pp.version],
          [t("terms.license", "License"), pp.license],
          [t("lic.carried", "In this build"), pp.bundled === false ? t("lic.notCarried", "not carried: opened where you installed it, under its maker's terms") : null],
        ];
        return '<div class="st-card"><span class="card-title">' + esc(pp.name) + "</span>" +
          '<dl class="facts">' + factsHtml(rows) + "</dl>" +
          (pp.source ? '<p class="small"><a href="' + esc(pp.source) + '" target="_blank" rel="noopener noreferrer">' + esc(pp.source) + "</a></p>" : "") +
          (pp.texts || []).map(textBlockHtml).join("") + "</div>";
      };
      inner = part(got.xestrata) + "<h3>" + esc(t("lic.free", "Free software")) + "</h3>" + (got.free || []).map(part).join("") +
        ((got.nonfree || []).length ? "<h3>" + esc(t("lic.nonfree", "Not free software")) + "</h3>" + got.nonfree.map(part).join("") : "");
    }
    panel.innerHTML = '<p class="muted small">' + esc(t("lic.note", "Icarus and the parts from other projects this build carries or is built with, each with its license's full text.")) + "</p>" +
      '<div class="terms-list">' + inner + "</div>";
  }

  // ------------------------------------------------------------------ registration (contract §1/§3)
  function init() {
    if (!modalRoot()) return;              // the shell has not added #modal-root: no-op
    ensureCss();
  }
  function refresh() {
    // The modals are event-driven: they fetch when they open and when a sub-section is chosen, so a poll-driven
    // refresh has nothing to redo.  Kept so the shell can call IcarusViews.modals.refresh?.() like the other parts.
  }
  V.modals = { init, refresh, openFlags, openAbout, close };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();

// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// serve/web/models-view.js - the Models tab: every model on the server's registry (GET /models/registry) as one row —
// name, quant, context, whether it fits this machine and why, the tok/s it is predicted to reach alone and with
// helpers, and a status square — with Load / Unload / Switch / Flags per model, and install from a GGUF file or a
// Hugging Face repo with progress. The registry endpoints are new: everything is parsed with defaults, every fetch
// is guarded, and a server that does not answer (yet) shows a calm "unavailable" card instead of breaking the page.
//
// Registered as IcarusViews.models ({init, refresh}) for the shell; index.html loads this file after app.js, so $,
// tr, esc, toast, headers, icon, fmt and ctxfmt are the app's own. It renders into #view-models, which the shell
// provides (with no such container it stays idle). The few styles it needs are injected here, scoped to
// #view-models, from tokens.css's --st-* custom properties (with fallbacks), so no other file is touched.
/* global tr, $, esc, toast, headers, icon, fmt, ctxfmt, store */
"use strict";
(() => {
  const V = (window.IcarusViews = window.IcarusViews || {});
  const STATUSES = ["loaded", "loading", "unloaded", "unavailable"];
  const TERMINAL = ["done", "error", "cancelled"];
  const state = {
    built: false,        // the DOM skeleton is in #view-models
    loaded: false,       // at least one registry fetch succeeded
    error: "",           // the last fetch error's text ("" = none)
    fails: 0,            // consecutive fetch failures: a flaky poll must not flicker the error card
    active: null,        // the registry's active model id
    collapsed: loadCollapsed(),   // folder headers the user folded away (kept across reloads)
    models: [],          // the registry's models (objects only)
    query: "",           // the search box, lowercased
    pending: new Set(),  // model ids with a load/unload POST in flight
    swapping: null,      // {id, name, model, since} while the server re-execs into a just-loaded model (router mode)
    jobs: [],            // install jobs: {id, source, st, progress, gb, speed, error, notified}
    setupFor: null,      // model id whose "Set up" card is open (null = closed)
    setupVision: {},     // id -> bool: desired vision toggle for unconfigured models before Set up
    setupPlan: null,     // GET models/setup/plan's answer for the open card (null = plain form / older server)
    setupMode: "",       // "" = fresh setup, "overwrite" = run setup.py fresh over a colliding config
    setupContext: "",    // the card's context choice ("" = Auto); carried from a colliding config's own
    fetching: false,     // a registry GET is in flight
    sig: "",             // the table's last-rendered signature (a poll must not rebuild it needlessly)
    jobSig: "",
    engine: null,        // GET engine/status: {built, version, building, job} - the "engine is not built" notice
    engineJob: null,     // the engine build job's id while one runs (null = none); polled at wizard/build/<id>
    engineJobData: null, // that job's last job_view: {state, progress, error, lines}
    shapeJob: null,      // {id, job} - a model of another shape's engine build (id + its wizard/build job)
  };
  let pollTimer = null, jobTimer = null, jobsFetching = false, swapTimer = null, engineTimer = null, shapeTimer = null;

  const has = (o) => o != null && typeof o === "object" && !Array.isArray(o);
  const num = (v) => (typeof v === "number" && isFinite(v) ? v : null);
  const errText = (e) => String((e && e.message) || e || "error");
  // the server's error body can be a plain string, an {error:{message,…}} object or a top-level {message,…};
  // a raw object must never reach new Error() — String({…}) would print "[object Object]"
  const dataErr = (data, fallback = "") => {
    const e = data && data.error;
    if (typeof e === "string" && e) return e;
    if (e && typeof e.message === "string" && e.message) return e.message;
    if (data && typeof data.message === "string" && data.message) return data.message;
    return fallback;
  };

  // ------------------------------------------------------------------ server access (every call guarded)
  async function api(path, opts) {
    const r = await fetch(path, opts);
    let data = null;
    try { data = await r.json(); } catch (e) { data = null; }   // an empty or non-JSON body is fine
    if (!r.ok) { const err = new Error(dataErr(data, "HTTP " + r.status)); err.status = r.status; throw err; }
    return has(data) ? data : {};
  }
  // a POST with the app's auth headers; {ok:false} bodies (the contract's error shape) become throws
  async function post(path, body) {
    const data = await api(path, {method: "POST", headers: headers(true), body: JSON.stringify(body || {})});
    if (data && data.ok === false) throw new Error(dataErr(data, tr("models.action.failed", "Action failed")));
    return data;
  }

  async function refresh(rescan) {
    if (!ensure() || state.fetching || document.hidden) return;
    state.fetching = true;
    try {
      const r = await api("models/registry" + (rescan ? "?rescan" : ""), {headers: headers()});
      state.models = Array.isArray(r.models) ? r.models.filter(has) : [];
      state.active = r.active == null ? null : r.active;
      state.loaded = true; state.error = ""; state.fails = 0;
    } catch (e) {
      state.fails += 1;
      state.error = errText(e);
      if (!state.loaded) state.models = [];
    } finally { state.fetching = false; }
    fetchEngine();
    render();
  }

  // the container may appear after this file runs: build lazily the first time it is there
  function ensure() {
    if (state.built) return !!$("view-models");
    if ($("view-models")) init();
    return state.built;
  }

  function init() {
    const el = $("view-models");
    if (!el || state.built) return;
    state.built = true;
    injectCss();
    el.appendChild(buildDom());
    wire();
    if (!pollTimer) pollTimer = setInterval(() => refresh(), 5000);   // the shell also calls refresh(); this is the fallback
    refresh();
  }

  // ------------------------------------------------------------------ the styles it needs (scoped, --st-* tokens)
  const CSS = `
#view-models .mv{display:flex;flex-direction:column;gap:var(--st-s-4,16px);flex:1 1 auto;min-height:0;overflow-y:auto;box-sizing:border-box;padding:var(--st-s-5,20px)}
#view-models .mv-head{display:flex;align-items:center;gap:var(--st-s-3,12px);flex-wrap:wrap}
#view-models .mv-spacer{flex:1 1 auto}
#view-models .mv-search{width:240px;max-width:100%;height:38px}
#view-models .mv-install{display:flex;flex-direction:column;gap:var(--st-s-3,12px)}
#view-models .mv-install__row{display:flex;align-items:center;gap:var(--st-s-3,12px);flex-wrap:wrap}
#view-models .mv-install__in{flex:1 1 220px;min-width:0;height:40px}
#view-models .mv-jobs{display:flex;flex-direction:column;gap:var(--st-s-3,12px)}
#view-models .mv-job{background:var(--st-surface);border:1px solid var(--st-line);border-radius:var(--st-r-lg);padding:var(--st-s-3,12px) var(--st-s-4,16px);display:flex;flex-direction:column;gap:var(--st-s-2,8px)}
#view-models .mv-job--done{border-color:var(--st-ready,#3FB950)}
#view-models .mv-job--cancelled{opacity:.72}
#view-models .mv-swap{display:flex;align-items:center;gap:var(--st-s-3,12px);border-color:var(--st-info,#58a6ff)}
#view-models .mv-job__row{display:flex;align-items:center;gap:var(--st-s-3,12px)}
#view-models .mv-job__name{font-weight:600;color:var(--st-ink);max-width:40%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#view-models .mv-job__detail{flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:var(--st-fs-sm)}
#view-models .mv-sq{display:inline-block;width:12px;height:12px;border-radius:var(--st-r-sm);background:var(--st-ink-muted)}
#view-models .mv-sq[data-status="loaded"]{background:var(--st-ready,#3FB950)}
#view-models .mv-sq[data-status="loading"]{background:var(--st-loading,#F5C81A);animation:mv-pulse 1.2s ease-in-out infinite}
#view-models .mv-sq[data-status="unavailable"]{background:var(--st-danger,#A8483A)}
@keyframes mv-pulse{50%{opacity:.35}}
#view-models .st-table{min-width:880px}
#view-models tr.mv-active td{background:var(--st-accent-tint,rgba(255,210,58,.12))}
#view-models .mv-active-badge{height:20px;padding:0 8px;background:var(--st-accent-tint,rgba(255,210,58,.12));color:var(--st-accent-text,#FFD23A);border-color:transparent}
#view-models .mv-fit-ok{background:color-mix(in srgb,var(--st-ready,#3FB950) 14%,transparent);color:var(--st-ready,#3FB950);border-color:transparent}
#view-models .mv-fit-no{background:var(--st-danger-tint,rgba(168,72,58,.14));color:var(--st-danger-text,#C86A56);border-color:transparent}
#view-models .mv-why{font-size:var(--st-fs-xs);max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#view-models .mv-sub{font-size:var(--st-fs-xs);max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#view-models .mv-name{display:flex;align-items:center;gap:var(--st-s-2,8px);font-weight:600;color:var(--st-ink)}
#view-models .mv-btn{height:30px;padding:0 10px;font-size:var(--st-fs-sm);border-radius:var(--st-r-sm);font-weight:600}
#view-models .mv-vis-on{border-color:var(--st-ready,#3FB950);color:var(--st-ready,#3FB950);background:color-mix(in srgb,var(--st-ready,#3FB950) 12%,transparent)}
#view-models .mv-actions{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
#view-models .mv-install-btn{height:38px}
#view-models .mv-dir td{padding:10px 10px 4px;font-size:var(--st-fs-xs);letter-spacing:.03em;color:var(--st-ink-muted);border-top:1px solid var(--st-line-soft);background:var(--st-surface-2);font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#view-models .mv-dir{cursor:pointer;user-select:none}
#view-models .mv-dir:hover td{color:var(--st-ink-soft)}
#view-models .mv-dir:focus-visible{outline:2px solid var(--st-focus);outline-offset:-2px}
#view-models .mv-caret{display:inline-block;width:1.3em;color:var(--st-ink-muted)}
#view-models .mv-setup{display:flex;flex-direction:column;gap:var(--st-s-2,8px)}
#view-models .mv-setup__vis{display:flex;align-items:center;gap:8px;font-size:var(--st-fs-sm);color:var(--st-ink);cursor:pointer;user-select:none}
#view-models .mv-setup__cmd{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:var(--st-fs-xs);background:var(--st-surface-2);border:1px solid var(--st-line-soft);border-radius:var(--st-r-sm);padding:8px 10px;overflow-x:auto;white-space:pre-wrap;word-break:break-all;color:var(--st-ink-soft)}
#view-models .mv-setup__row{display:flex;align-items:center;gap:6px}
#view-models .mv-engine{display:flex;flex-direction:column;gap:var(--st-s-3,12px);border-color:var(--st-loading,#F5C81A)}
#view-models .mv-engine__row{display:flex;align-items:center;gap:var(--st-s-3,12px);flex-wrap:wrap}
#view-models .mv-engine__text{flex:1 1 240px;min-width:0;font-size:var(--st-fs-sm)}
#view-models .mv-engine__prog{height:6px;border-radius:var(--st-r-pill);background:var(--st-surface-2);overflow:hidden}
#view-models .mv-engine__fill{height:100%;width:0%;background:var(--st-accent);transition:width .3s var(--st-ease,ease)}
#view-models .mv-engine__log{max-height:180px;overflow-y:auto;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:var(--st-fs-xs);background:var(--st-surface-2);border:1px solid var(--st-line-soft);border-radius:var(--st-r-sm);padding:8px 10px;white-space:pre-wrap;word-break:break-all;color:var(--st-ink-soft);margin:0}
`;
  function injectCss() {
    if (document.getElementById("models-view-css")) return;
    const st = document.createElement("style");
    st.id = "models-view-css";
    st.textContent = CSS;
    (document.head || document.documentElement).appendChild(st);
  }

  // ------------------------------------------------------------------ the skeleton (built once; refresh only updates it)
  function buildDom() {
    const root = document.createElement("div");
    root.className = "mv";
    root.innerHTML =
      `<div class="mv-head">` +
      `<span class="card-title" data-i18n="models.title">${esc(tr("models.title", "Models"))}</span>` +
      `<span class="muted" id="models-count"></span>` +
      `<span class="mv-spacer"></span>` +
      `<input class="st-input mv-search" id="models-search" type="search" autocomplete="off"` +
      ` placeholder="${esc(tr("models.search", "Search models"))}" aria-label="${esc(tr("models.search", "Search models"))}" data-i18n-placeholder="models.search">` +
      `<button type="button" class="st-btn st-btn--secondary mv-install-btn" id="models-install-btn" aria-expanded="false" aria-controls="models-install">` +
      `${icon("download", "st-icon")}<span data-i18n="models.install">${esc(tr("models.install", "Install"))}</span></button>` +
      `</div>` +
      `<div class="st-card mv-engine" id="models-engine" hidden>` +
      `<div class="mv-engine__row">` +
      `${icon("warning", "st-icon")}<span class="mv-engine__text" id="models-engine-text"></span>` +
      `<button type="button" class="st-btn st-btn--primary mv-btn" id="models-engine-build">${esc(tr("models.engine.build", "Build engine"))}</button>` +
      `<button type="button" class="st-btn st-btn--secondary mv-btn" id="models-engine-cancel" hidden>${esc(tr("models.engine.cancel", "Cancel"))}</button>` +
      `</div>` +
      `<div class="mv-engine__prog" id="models-engine-prog" hidden><div class="mv-engine__fill" id="models-engine-fill"></div></div>` +
      `<pre class="mv-engine__log" id="models-engine-log" hidden></pre>` +
      `</div>` +
      `<div class="st-card mv-install" id="models-install" hidden>` +
      `<div class="mv-install__row">` +
      `<input class="st-input mv-install__in" id="models-install-gguf" type="text" spellcheck="false"` +
      ` placeholder="${esc(tr("models.install.gguf", "GGUF file path (/path/to/model.gguf)"))}" aria-label="${esc(tr("models.install.gguf", "GGUF file path"))}" data-i18n-placeholder="models.install.gguf">` +
      `<span class="muted">${esc(tr("models.install.or", "or"))}</span>` +
      `<input class="st-input mv-install__in" id="models-install-hf" type="text" spellcheck="false"` +
      ` placeholder="${esc(tr("models.install.hf", "Hugging Face repo (org/model)"))}" aria-label="${esc(tr("models.install.hf", "Hugging Face repository"))}" data-i18n-placeholder="models.install.hf">` +
      `<button type="button" class="st-btn st-btn--primary mv-btn" id="models-install-go">${esc(tr("models.install", "Install"))}</button>` +
      `</div>` +
      `<div class="muted" data-i18n="models.install.hint">${esc(tr("models.install.hint", "Install a model from a local GGUF file or a Hugging Face repository."))}</div>` +
      `</div>` +
      `<div class="st-card mv-setup" id="models-setup" hidden>` +
      `<div class="mv-name" id="models-setup-title"></div>` +
      `<div class="muted" data-i18n="models.setup.what">${esc(tr("models.setup.what", "Setup reads the model's files, checks the engine can run it and writes its run config. Nothing is loaded or stopped - afterwards the model can be loaded from the table."))}</div>` +
      `<label class="mv-setup__vis" id="models-setup-vis-wrap" hidden>` +
      `<input type="checkbox" id="models-setup-vis">` +
      `<span id="models-setup-vis-text"></span></label>` +
      `<div id="models-setup-existing" hidden>` +
      `<div class="muted" id="models-setup-existing-text"></div>` +
      `<div class="mv-setup__row">` +
      `<button type="button" class="st-btn st-btn--primary mv-btn" id="models-setup-adopt" data-i18n="models.setup.existing.adopt">${esc(tr("models.setup.existing.adopt", "Use existing configuration"))}</button>` +
      `<button type="button" class="st-btn st-btn--secondary mv-btn" id="models-setup-overwrite" data-i18n="models.setup.existing.overwrite">${esc(tr("models.setup.existing.overwrite", "Overwrite…"))}</button>` +
      `</div></div>` +
      `<div class="mv-setup__row" id="models-setup-ctx-wrap" hidden>` +
      `<span class="muted" data-i18n="models.setup.context">${esc(tr("models.setup.context", "Context"))}</span>` +
      `<select class="st-input" id="models-setup-context" aria-label="${esc(tr("models.setup.context", "Context"))}"></select>` +
      `</div>` +
      `<code class="mv-setup__cmd" id="models-setup-cmd"></code>` +
      `<div class="mv-setup__row">` +
      `<button type="button" class="st-btn st-btn--primary mv-btn" id="models-setup-go">${esc(tr("models.setup.go", "Run setup"))}</button>` +
      `<button type="button" class="st-btn st-btn--secondary mv-btn" id="models-setup-cancel" data-i18n="models.setup.cancel">${esc(tr("models.setup.cancel", "Cancel"))}</button>` +
      `</div></div>` +
      `<div class="mv-jobs" id="models-jobs"></div>` +
      `<div class="st-card mv-swap" id="models-swap" hidden>` +
      `${icon("refresh", "st-icon")}<span id="models-swap-text"></span></div>` +
      `<div class="muted" id="models-state-loading" hidden>${esc(tr("models.loading", "Loading models…"))}</div>` +
      `<div class="st-card" id="models-state-error" hidden>` +
      `${icon("warning", "st-icon")}<span id="models-error-text"></span>` +
      `<button type="button" class="st-btn st-btn--secondary mv-btn" id="models-retry">${esc(tr("models.retry", "Retry"))}</button></div>` +
      `<div class="st-card" id="models-state-empty" hidden>` +
      `<span>${esc(tr("models.empty", "No models installed"))}</span>` +
      `<span class="muted">${esc(tr("models.empty.hint", "Install a model from a GGUF file or a Hugging Face repository."))}</span>` +
      `<button type="button" class="st-btn st-btn--primary mv-btn" id="models-empty-install">${esc(tr("models.empty.install", "Install a model"))}</button></div>` +
      `<div class="table-wrap" id="models-tablewrap" hidden>` +
      `<table class="st-table">` +
      `<thead><tr>` +
      `<th data-i18n="models.col.status">${esc(tr("models.col.status", "Status"))}</th>` +
      `<th data-i18n="models.col.model">${esc(tr("models.col.model", "Model"))}</th>` +
      `<th data-i18n="models.col.quant">${esc(tr("models.col.quant", "Quant"))}</th>` +
      `<th class="num" data-i18n="models.col.context">${esc(tr("models.col.context", "Context"))}</th>` +
      `<th data-i18n="models.col.fits">${esc(tr("models.col.fits", "Fits"))}</th>` +
      `<th class="num" title="${esc(tr("models.col.tpsSolo.tip", "Predicted tokens per second on this PC alone"))}" data-i18n="models.col.tpsSolo">${esc(tr("models.col.tpsSolo", "tok/s solo"))}</th>` +
      `<th class="num" title="${esc(tr("models.col.tpsHelper.tip", "Predicted tokens per second with the helper PCs"))}" data-i18n="models.col.tpsHelper">${esc(tr("models.col.tpsHelper", "tok/s helper"))}</th>` +
      `<th data-i18n="models.col.actions">${esc(tr("models.col.actions", "Actions"))}</th>` +
      `</tr></thead>` +
      `<tbody id="models-tbody"></tbody>` +
      `</table></div>`;
    return root;
  }

  function wire() {
    $("models-search").oninput = (e) => { state.query = String(e.target.value || "").trim().toLowerCase(); render(); };
    $("models-install-btn").onclick = () => toggleInstall();
    $("models-install-go").onclick = submitInstall;
    for (const id of ["models-install-gguf", "models-install-hf"]) {
      $(id).onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); submitInstall(); } };
    }
    $("models-retry").onclick = () => refresh();
    $("models-empty-install").onclick = () => toggleInstall(true);
    $("models-setup-go").onclick = () => submitSetup();
    $("models-setup-cancel").onclick = () => closeSetup();
    $("models-setup-vis").onchange = (e) => {
      if (!state.setupFor) return;
      state.setupVision[state.setupFor] = !!e.target.checked;
      const m = state.models.find((x) => String(x.id) === String(state.setupFor));
      if (m) syncSetupCmd(m);
      renderTable();
    };
    $("models-setup-adopt").onclick = () => adoptSetup();
    $("models-setup-overwrite").onclick = () => chooseOverwrite();
    $("models-setup-context").onchange = () => {
      const m = state.models.find((x) => String(x.id) === String(state.setupFor));
      if (m) syncSetupCmd(m);
    };
    $("models-engine-build").onclick = () => buildEngine();
    $("models-engine-cancel").onclick = () => cancelEngineBuild();
    $("models-tbody").onclick = (e) => {
      const hd = e.target.closest("tr.mv-dir");
      if (hd) { toggleDir(hd.dataset.dir || ""); return; }
      const b = e.target.closest("button[data-act]");
      if (b && !b.disabled) doAction(b.dataset.act, b.dataset.id);
    };
    $("models-tbody").onkeydown = (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      const hd = e.target.closest("tr.mv-dir");
      if (!hd) return;
      e.preventDefault();
      toggleDir(hd.dataset.dir || "");
    };
    $("models-jobs").onclick = (e) => {
      const c = e.target.closest("button[data-cancel]");
      if (c) { cancelJob(c.dataset.cancel); return; }
      const b = e.target.closest("button[data-dismiss]");
      if (!b) return;
      state.jobs = state.jobs.filter((j) => j.id !== b.dataset.dismiss);
      renderJobs();
    };
  }

  function toggleInstall(show) {
    const panel = $("models-install"), btn = $("models-install-btn");
    const open = show == null ? panel.hidden : !!show;
    panel.hidden = !open;
    btn.setAttribute("aria-expanded", String(open));
    if (open) $("models-install-gguf").focus();
  }

  // The Set up card: the model's run config does not exist yet, so POST /models/load would answer the 501
  // that names setup.py.  The card shows the exact command the server will run (setup.py --setup --gguf
  // <the row's first shard, or its folder - a pack is a folder> --yes --no-start --json) and waits for the
  // user's confirmation first - a model is only ever set up when the user says so, and setup.py never
  // starts or stops anything here.
  function syncSetupCmd(m) {
    const id = m && m.id != null ? String(m.id) : "";
    const hasMm = !!(m && m.mmproj);
    const visOn = state.setupVision[id] !== false;
    const visArg = hasMm ? (visOn ? " --vision yes" : " --vision no") : "";
    const ctxSel = $("models-setup-context");
    const ctxArg = ctxSel && ctxSel.value ? ` --context ${ctxSel.value}` : "";
    $("models-setup-cmd").textContent =
      `icarus add ${(m && m.path) || "?"} --yes --no-start${ctxArg}${visArg}`;
  }

  function openSetup(m) {
    const id = m && m.id != null ? String(m.id) : "";
    if (!id) return;
    state.setupFor = id;
    state.setupPlan = null;
    state.setupMode = "";
    state.setupContext = "";
    const name = m.title || m.id || id;
    $("models-setup-title").textContent = tr("models.setup.title", "Set up {name}", {name});
    const visWrap = $("models-setup-vis-wrap"), visBox = $("models-setup-vis"), visTxt = $("models-setup-vis-text");
    if (m.mmproj) {
      const mmName = m.mmproj_name || String(m.mmproj).split("/").pop();
      visWrap.hidden = false;
      visBox.checked = state.setupVision[id] !== false;
      visTxt.textContent = tr("models.setup.vision", "Enable vision (detected {file})", {file: mmName});
    } else {
      visWrap.hidden = true;
    }
    syncSetupCmd(m);
    $("models-setup").hidden = false;
    $("models-setup-go").focus();
    applySetupPlan();            // the plain form until the plan arrives (an older server keeps it)
    fetchSetupPlan(id);
  }

  function closeSetup() {
    state.setupFor = null;
    state.setupPlan = null;
    state.setupMode = "";
    const card = $("models-setup");
    if (card) card.hidden = true;
  }

  // The Set up card's plan (GET /models/setup/plan, serve/model_adopt.py): an existing configuration for
  // this model that the registry no longer matches - a moved drive: its recorded files are gone - the
  // engine the model needs, and the context steps the model's trained length allows.  An older server
  // has no such route: the card keeps its plain form and Run setup works as it always did.
  async function fetchSetupPlan(id) {
    let p = null;
    try { p = await api("models/setup/plan?id=" + encodeURIComponent(id), {headers: headers()}); }
    catch (e) { p = null; }
    if (state.setupFor !== id) return;          // the card moved on while the plan was in flight
    state.setupPlan = p && p.ok ? p : null;
    applySetupPlan();
  }

  function applySetupPlan() {
    const p = state.setupPlan;
    const ex = p && p.existing ? p.existing : null;
    const exWrap = $("models-setup-existing"), ctxWrap = $("models-setup-ctx-wrap");
    const goBtn = $("models-setup-go"), cmd = $("models-setup-cmd");
    if (!exWrap || !ctxWrap || !goBtn || !cmd) return;
    if (ex && state.setupMode !== "overwrite") {
      const n = Number(ex.files_missing) || 0;
      exWrap.hidden = false;
      $("models-setup-existing-text").textContent =
        tr("models.setup.existing.found",
           "An existing configuration was found, but the files it records are no longer at those paths{missing}. Its tuning choices (context, GPUs, vision) are kept.",
           {missing: n ? tr("models.setup.existing.missing", " ({n} files missing)", {n}) : ""});
      ctxWrap.hidden = true;
      goBtn.hidden = true;
      cmd.hidden = true;
    } else {
      exWrap.hidden = true;
      goBtn.hidden = false;
      cmd.hidden = false;
      fillSetupContexts(p);
    }
  }

  function fillSetupContexts(p) {
    const sel = $("models-setup-context"), wrap = $("models-setup-ctx-wrap");
    if (!sel || !wrap) return;
    sel.textContent = "";
    sel.add(new Option(tr("models.setup.context.auto", "Auto (setup.py recommends)"), ""));
    const list = p && Array.isArray(p.contexts) ? p.contexts : [];
    for (const c of list) sel.add(new Option(`${Math.round(c / 1024)}K`, String(c)));
    const def = state.setupContext || (p && p.default_context != null ? String(p.default_context) : "");
    if (def && list.map(String).includes(def)) sel.value = def;
    wrap.hidden = false;
  }

  // "Overwrite…": run setup.py fresh.  The server moves the old configuration aside
  // (<name>.json.replaced-<stamp>); the form starts from the old config's context choice.
  function chooseOverwrite() {
    const p = state.setupPlan;
    const ex = p && p.existing ? p.existing : null;
    state.setupMode = "overwrite";
    state.setupContext = ex && ex.context != null ? String(ex.context) : "";
    applySetupPlan();
    const sel = $("models-setup-context");
    if (sel) sel.focus();
  }

  // "Use existing configuration": POST /models/setup {mode: "adopt"} - the server repairs the config's
  // paths in place (no setup job), and starts the engine's compile as a build job when it is missing.
  async function adoptSetup() {
    const id = state.setupFor;
    if (!id) return;
    const btn = $("models-setup-adopt");
    btn.disabled = true;
    try {
      const r = await post("models/setup", {id, mode: "adopt"});
      const n = r && Array.isArray(r.repaired) ? r.repaired.length : 0;
      const miss = r && Array.isArray(r.missing) ? r.missing.length : 0;
      toast("success", tr("models.setup.adopted", "Reused the existing configuration ({n} paths repaired)", {n}));
      if (miss) toast("info", tr("models.setup.adopted.missing", "{n} recorded paths are still missing on this PC", {n}));
      const eng = r && r.engine ? r.engine : null;
      const job = r && r.build_job != null ? String(r.build_job) : "";
      if (job) {
        if (eng && eng.geometry) { state.shapeJob = {id, job}; startShapePoll(); }
        else { state.engineJob = job; startEnginePoll(); }
        toast("info", tr("models.setup.engine.building", "The engine this model needs is not built - a build job is running"));
      } else if (eng && !eng.built) {
        toast("info", tr("models.setup.engine.unbuilt", "The engine this model needs is not built - use the Build button on the engine notice"));
      }
      closeSetup();
      refresh(true);
    } catch (e) {
      toast("error", tr("models.setup.failed", "Setup failed"), errText(e));
    } finally { btn.disabled = false; }
  }

  // ------------------------------------------------------------------ rendering
  function render() {
    if (!$("view-models")) return;
    renderNotes();
    renderTable();
    renderJobs();
  }

  function filtered() {
    const q = state.query;
    if (!q) return state.models;
    return state.models.filter((m) =>
      [m.id, m.title, m.family, m.quant].filter((x) => x != null && x !== "").join(" ").toLowerCase().includes(q));
  }

  function renderNotes() {
    // the error card only for a registry that never loaded, or after repeated failures: a flaky poll must not flicker.
    // while a swap runs the fetch gap is expected (the server re-execs): no error card, the swap banner speaks instead
    const showErr = !!state.error && (!state.loaded || state.fails >= 3) && !state.swapping;
    const showEmpty = state.loaded && !showErr && state.models.length === 0;
    $("models-state-loading").hidden = state.loaded || !!state.error;
    $("models-state-error").hidden = !showErr;
    $("models-state-empty").hidden = !showEmpty;
    $("models-tablewrap").hidden = !(state.loaded && !showErr && state.models.length > 0);
    if (showErr) $("models-error-text").textContent = state.error;
    $("models-swap").hidden = !state.swapping;
    if (state.swapping) {
      $("models-swap-text").textContent = tr("models.swapping.banner",
        "The server is restarting with {name} — this page reconnects in a few seconds.",
        {name: state.swapping.name});
    }
    // the engine notice: at the top of the tab while this PC's engine is not built (GET engine/status)
    const engBanner = $("models-engine");
    if (engBanner) {
      const showEng = !!state.engine && state.engine.built === false;
      engBanner.hidden = !showEng;
      if (showEng) renderEngineJob();
    }
    const n = state.models.length;
    $("models-count").textContent = state.query
      ? tr("models.count.shown", "{shown} of {n} shown", {shown: filtered().length, n})
      : tr("models.count", "{n} installed", {n});
  }

  // ------------------------------------------------------------------ the engine notice's build job
  // The compile runs as a wizard build job (POST engine/build -> serve/engine_build.py -> setup.py
  // --engine-only); its log is polled at wizard/build/<id> exactly like the wizard's Build step's.
  function startEnginePoll() {
    stopEnginePoll();
    engineTimer = setInterval(async () => {
      if (!state.engineJob) { stopEnginePoll(); return; }
      try {
        const j = await api("wizard/build/" + state.engineJob, {headers: headers()});
        state.engineJobData = j;
        if (j.state === "done" || j.state === "failed") {
          stopEnginePoll();
          state.engineJob = null;
          await fetchEngine();               // re-read the disk: is the engine built now?
          return;
        }
        renderNotes();
      } catch (e) { /* the job view is cheap; keep polling until the server says otherwise */ }
    }, 1600);
  }

  function stopEnginePoll() {
    if (engineTimer) { clearInterval(engineTimer); engineTimer = null; }
  }

  // a PC whose engine is not built cannot run any model.  Its own fetch, so a server that does not answer it
  // never fails the registry poll (and vice versa); a build already running - the wizard's or an earlier one
  // here - is adopted and polled like one started from this tab.
  async function fetchEngine() {
    try {
      const s = await api("engine/status", {headers: headers()});
      state.engine = has(s) ? s : null;
      if (s && s.building && s.job && !state.engineJob) { state.engineJob = s.job; startEnginePoll(); }
    } catch (e) { /* the notice is a notice: keep the last known state */ }
    renderNotes();
  }

  async function buildEngine() {
    if (state.engineJob) return;
    state.engineJobData = null;
    try {
      const r = await post("engine/build", {});
      state.engineJob = r.job || null;
      renderNotes();
      if (state.engineJob) startEnginePoll();
    } catch (e) {
      if (e.status === 409) {
        // a build already runs (the wizard's, or an earlier one here): adopt it and poll it
        try {
          const s = await api("engine/status", {headers: headers()});
          if (s && s.job) { state.engineJob = s.job; startEnginePoll(); renderNotes(); return; }
        } catch (e2) { /* fall through to the error text */ }
      }
      $("models-engine-text").textContent = errText(e);
      $("models-engine-prog").hidden = true;
      $("models-engine-cancel").hidden = true;
      $("models-engine-build").hidden = false;
    }
  }

  async function cancelEngineBuild() {
    try { await post("engine/build/cancel", {}); } catch (e) { /* the poll reports the job's end */ }
  }

  // ------------------------------------------------------------------ a model of another shape's engine build
  // A Qwen4-35B-A3B (or any model whose run config names a shape of its own) needs engine-<geometry>/, which
  // --engine-only does not compile.  POST models/build-engine -> serve/engine_build.py -> setup.py
  // --engine-shape <geometry>; its job is polled at wizard/build/<id> like the engine notice's, and the row's
  // Build button drives it.  Only one build runs at a time (wizard_build's guard), so one job is tracked.
  function shapeModelName(id) {
    const m = state.models.find((x) => String(x.id) === String(id));
    return (m && m.title) || id || tr("models.engine-shape.thisModel", "this model");
  }

  function startShapePoll() {
    stopShapePoll();
    shapeTimer = setInterval(async () => {
      if (!state.shapeJob) { stopShapePoll(); return; }
      try {
        const j = await api("wizard/build/" + encodeURIComponent(state.shapeJob.job), {headers: headers()});
        if (!state.shapeJob) return;
        if (j.state === "done" || j.state === "failed") {
          const name = shapeModelName(state.shapeJob.id);
          const okDone = j.state === "done";
          state.shapeJob = null;
          stopShapePoll();
          await refresh(true);                       // rescan: the row's engine_built flips at once
          if (okDone) toast("success", tr("models.engine-shape.done", "Built the engine for {name}", {name}));
          else toast("error", tr("models.engine-shape.failed", "The engine for {name} could not be built", {name}), errText(j && j.error));
        }
      } catch (e) { /* a flaky poll keeps the last state; the next tick tries again */ }
    }, 1600);
  }

  function stopShapePoll() {
    if (shapeTimer) { clearInterval(shapeTimer); shapeTimer = null; }
  }

  async function buildShapeEngine(id) {
    if (state.shapeJob || state.engineJob) {
      toast("warn", tr("models.engine-shape.busy", "A build is already running; wait for it to finish"));
      return;
    }
    try {
      const r = await post("models/build-engine", {id});
      state.shapeJob = {id: String(id), job: r.job || null};
      renderTable();
      if (state.shapeJob.job) startShapePoll();
      else state.shapeJob = null;
    } catch (e) {
      state.shapeJob = null;
      toast("error", tr("models.engine-shape.failed.start", "The engine build could not start"), errText(e));
    }
  }

  function renderEngineJob() {
    const eng = state.engine || {};
    const j = state.engineJobData;
    const building = !!(state.engineJob && j && j.state === "building") || (!state.engineJob && !!eng.building);
    const failed = !!(j && j.state === "failed" && !building);
    $("models-engine-build").hidden = building || !!(j && j.state === "done");
    $("models-engine-cancel").hidden = !building;
    const prog = $("models-engine-prog"), fill = $("models-engine-fill"), logEl = $("models-engine-log");
    prog.hidden = !building;
    if (building) {
      const p = j && typeof j.progress === "number" ? j.progress : null;
      fill.style.width = p == null ? "0%" : Math.max(0, Math.min(100, p)) + "%";
      $("models-engine-text").textContent = p == null
        ? tr("models.engine.building", "Building the engine for this PC…")
        : tr("models.engine.building.pct", "Building the engine for this PC… {p}%", {p: String(Math.round(p))});
      if (j && Array.isArray(j.lines) && j.lines.length) {
        logEl.hidden = false;
        logEl.textContent = j.lines.slice(-40).join("\n");
      }
    } else {
      logEl.hidden = true;
      if (failed) {
        $("models-engine-text").textContent = tr("models.engine.failed", "The engine build failed: {why}",
          {why: String((j && j.error) || "unknown")});
      } else {
        $("models-engine-text").textContent = tr("models.engine.text",
          "The engine is not built on this PC yet - models cannot run until it is.");
      }
    }
  }

  const statusLabel = (s) => {
    const labels = {
      loaded: tr("models.status.loaded", "Loaded"),
      loading: tr("models.status.loading", "Loading"),
      unloaded: tr("models.status.unloaded", "Unloaded"),
      unavailable: tr("models.status.unavailable", "Unavailable"),
    };
    return labels[s] || tr("models.status.unknown", "Unknown");
  };

  function rowHtml(m) {
    const id = m.id == null ? "" : String(m.id);
    const isActive = id !== "" && state.active != null && String(state.active) === id;
    const status = STATUSES.includes(m.status) ? m.status : "";
    const fit = has(m.fit) ? m.fit : null;
    const tpsSolo = num(fit && fit.predicted_tps);
    const tpsHelper = num(fit && fit.predicted_tps_helper);
    const busy = state.pending.has(id);
    const label = esc(statusLabel(m.status));

    let fitCell;
    if (fit && fit.fits === true) {
      fitCell = `<span class="st-badge mv-fit-ok">${esc(tr("models.fit", "Fits"))}</span>`;
    } else if (fit && fit.fits === false) {
      const why = fit.why == null ? "" : String(fit.why);
      fitCell = `<span class="st-badge mv-fit-no"${why ? ` title="${esc(why)}"` : ""}>${esc(tr("models.nofit", "Doesn't fit"))}</span>` +
                (why ? `<div class="muted mv-why" title="${esc(why)}">${esc(why)}</div>` : "");
    } else {
      fitCell = `<span class="muted">–</span>`;
    }

    const sizeParts = [];
    if (num(m.model_gb) != null) sizeParts.push(`${tr("models.size.model", "model")} ${fmt(m.model_gb, 1)} GB`);
    if (num(m.experts_gb) != null) sizeParts.push(`${tr("models.size.experts", "experts")} ${fmt(m.experts_gb, 1)} GB`);
    if (num(m.ram_gb) != null) sizeParts.push(`${tr("models.size.ram", "RAM")} ${fmt(m.ram_gb, 1)} GB`);
    const sizeMain = num(m.model_gb) != null ? `${fmt(m.model_gb, 1)} GB` : "";

    const subParts = [m.id, m.family].filter((x) => x != null && x !== "").map(String);
    const nameCell =
      `<div class="mv-name">${esc(m.title || m.id || "–")}` +
      (isActive ? ` <span class="st-badge mv-active-badge">${esc(tr("models.active", "Active"))}</span>` : "") +
      `</div>` +
      (subParts.length ? `<div class="muted mv-sub" title="${esc(subParts.join(" · "))}">${esc(subParts.join(" · "))}</div>` : "");
    const quantCell =
      `<div>${esc(m.quant || "–")}</div>` +
      (sizeParts.length ? `<div class="muted mv-sub" title="${esc(sizeParts.join(" · "))}">${esc(sizeMain)}</div>` : "");

    const act = (kind, text, tip, off) =>
      `<button type="button" class="st-btn st-btn--secondary mv-btn" data-act="${kind}" data-id="${esc(id)}"` +
      `${busy || off ? " disabled" : ""} title="${esc(tip)}">${esc(text)}</button>`;
    const btns = [];
    const unconfigured = m.configured === false && status !== "loaded" && status !== "loading";
    // a model of another shape (a Qwen4-35B-A3B) whose text engine is not on this PC yet: the row offers its
    // build, and Load stays disabled until it is - loading would only answer the swap's "engine does not exist"
    const needsEngine = m.configured === true && m.engine_built === false && !!m.geometry && m.geometry !== "flash_next";
    const buildingEngine = !!(state.shapeJob && String(state.shapeJob.id) === id);
    if (unconfigured) {
      // no run config exists yet: Load and Switch would both answer the 501 naming setup.py, so the row
      // offers the one action that can succeed - building the config (the server re-checks before running)
      btns.push(act("setup", tr("models.setup", "Set up"), tr("models.setup.tip", "Create this model's run config so it can be loaded - runs setup.py with --yes --no-start")));
    } else {
      if (status !== "loaded" && status !== "loading") {
        if (needsEngine) {
          btns.push(act("engine-shape",
            buildingEngine ? tr("models.engine-shape.building", "Building…") : tr("models.engine-shape.build", "Build engine"),
            tr("models.engine-shape.tip", "Compile the engine for this model's shape - no model is downloaded or started"),
            buildingEngine));
          btns.push(act("load", tr("models.load", "Load"), tr("models.load.needEngine", "Load is unavailable until this model's engine is built"), true));
        } else {
          btns.push(act("load", tr("models.load", "Load"), tr("models.load.tip", "Load this model into memory")));
        }
      }
      if (status === "loaded" || status === "loading") btns.push(act("unload", tr("models.unload", "Unload"), tr("models.unload.tip", "Unload the running model")));
      if (!isActive) btns.push(act("switch", tr("models.switch", "Switch"), tr("models.switch.tip", "Make this the active model")));
    }
    if (m.mmproj || m.vision_enabled === true) {
      const visOn = unconfigured ? state.setupVision[id] !== false : !!m.vision_enabled;
      const mmName = m.mmproj_name || (m.mmproj ? String(m.mmproj).split("/").pop() : "");
      const visLabel = visOn ? tr("models.vision.on", "Vision: On") : tr("models.vision.off", "Vision: Off");
      const visTip = unconfigured
        ? (visOn
          ? tr("models.vision.setupOnTip", "Vision will be enabled during setup ({file}) - click to disable", {file: mmName})
          : tr("models.vision.setupOffTip", "Vision will be disabled during setup ({file}) - click to enable", {file: mmName}))
        : (visOn
          ? tr("models.vision.onTip", "Vision enabled ({file}) - click to disable", {file: mmName})
          : tr("models.vision.offTip", "Vision disabled (detected {file}) - click to enable", {file: mmName}));
      btns.push(`<button type="button" class="st-btn st-btn--secondary mv-btn${visOn ? " mv-vis-on" : ""}"` +
        ` data-act="vision" data-id="${esc(id)}" aria-pressed="${visOn ? "true" : "false"}"${busy ? " disabled" : ""}` +
        ` title="${esc(visTip)}">${esc(visLabel)}</button>`);
    }
    btns.push(`<button type="button" class="st-btn st-btn--secondary mv-btn" data-act="flags" data-id="${esc(id)}"${busy ? " disabled" : ""}` +
      ` title="${esc(tr("models.flags.tip", "Model config flags"))}">${icon("settings", "st-icon")}<span>${esc(tr("models.flags", "Flags"))}</span></button>`);

    return (
      `<tr${isActive ? ' class="mv-active"' : ""}>` +
      `<td><span class="mv-sq" data-status="${esc(status)}" role="img" aria-label="${label}" title="${label}"></span></td>` +
      `<td>${nameCell}</td>` +
      `<td>${quantCell}</td>` +
      `<td class="num">${m.context == null ? "–" : esc(ctxfmt(m.context))}</td>` +
      `<td>${fitCell}</td>` +
      `<td class="num">${tpsSolo == null ? "–" : fmt(tpsSolo, 1)}</td>` +
      `<td class="num">${tpsHelper == null ? "–" : fmt(tpsHelper, 1)}</td>` +
      `<td><div class="mv-actions">${btns.join("")}</div></td>` +
      `</tr>`
    );
  }

  // The folder each model came from: the GGUF's directory (a pack's row groups with its packs folder, so
  // sibling packs sit together).  Empty when the row has no path (its files moved away).
  const dirOf = (m) => {
    const p = String(m.path || "");
    const i = p.lastIndexOf("/");
    return i > 0 ? p.slice(0, i) : "";
  };

  // Folded-away folder headers survive a reload (store prefixes the key with "xestrata."); a corrupt or
  // missing value simply starts with everything expanded.
  function loadCollapsed() {
    const v = store.get("models.collapsedDirs", []);
    return new Set(Array.isArray(v) ? v.filter((x) => typeof x === "string") : []);
  }
  function saveCollapsed() {
    store.set("models.collapsedDirs", [...state.collapsed].sort());
  }
  function toggleDir(d) {
    if (state.collapsed.has(d)) state.collapsed.delete(d);
    else state.collapsed.add(d);
    saveCollapsed();
    renderTable();
  }
  const dirHeader = (d, closed) =>
    `<tr class="mv-dir${closed ? " mv-dir--closed" : ""}" data-dir="${esc(d)}" role="button" tabindex="0"` +
    ` aria-expanded="${closed ? "false" : "true"}"` +
    ` title="${esc(closed ? tr("models.dir.expand", "Show the models of this folder") : tr("models.dir.collapse", "Hide the models of this folder"))}">` +
    `<td colspan="8"><span class="mv-caret" aria-hidden="true">${closed ? "▸" : "▾"}</span>${esc(d || tr("models.dir.unknown", "Unknown location"))}</td></tr>`;

  function renderTable() {
    const rows = filtered().slice().sort((a, b) => {
      const da = dirOf(a), db = dirOf(b);
      if (da !== db) return da < db ? -1 : 1;
      const la = a.status === "loaded" || a.status === "loading" ? 0 : 1;
      const lb = b.status === "loaded" || b.status === "loading" ? 0 : 1;
      if (la !== lb) return la - lb;
      return String(a.title || a.id).localeCompare(String(b.title || b.id));
    });
    // rebuild only when something a row shows actually changed (the shell refreshes about every second)
    const sig = JSON.stringify([
      state.active, state.loaded, state.error, state.query, [...state.collapsed].sort(),
      rows.map((m) => [String(m.id), m.status, has(m.fit) ? m.fit.fits : null,
                       m.fit ? m.fit.predicted_tps : null, m.fit ? m.fit.predicted_tps_helper : null,
                       state.pending.has(String(m.id)), m.configured === false,
                       m.configured === true && m.engine_built === false && !!m.geometry && m.geometry !== "flash_next",
                       !!(state.shapeJob && String(state.shapeJob.id) === String(m.id)),
                       m.mmproj || null, m.vision_enabled === true,
                       state.setupVision[String(m.id)] !== false]),
    ]);
    if (sig === state.sig) return;
    state.sig = sig;
    let html = "", last = null;
    for (const m of rows) {
      const d = dirOf(m);
      const closed = state.collapsed.has(d);
      if (d !== last) {
        last = d;
        html += dirHeader(d, closed);
      }
      if (!closed) html += rowHtml(m);   // a folded folder keeps its header and hides its models
    }
    $("models-tbody").innerHTML = html ||
      `<tr><td colspan="8" class="muted">${esc(tr("models.noMatch", "No models match your search"))}</td></tr>`;
  }

  // ------------------------------------------------------------------ install jobs
  const jobLabel = (s) => {
    const labels = {
      downloading: tr("models.job.downloading", "Downloading"),
      configuring: tr("models.job.configuring", "Configuring"),
      setting: tr("models.job.setting", "Setting up"),
      done: tr("models.job.done", "Done"),
      error: tr("models.job.error", "Failed"),
      cancelling: tr("models.job.cancelling", "Cancelling…"),
      cancelled: tr("models.job.cancelled", "Cancelled"),
    };
    return labels[s] || String(s == null ? "" : s);
  };

  function jobHtml(j) {
    const pct = Math.max(0, Math.min(100, num(j.progress) == null ? 0 : j.progress));
    const bits = [jobLabel(j.st)];
    // a setup job reports no percentage - its line-by-line `message` is the progress;
    // a job being cancelled keeps its last percentage out of the label too
    if (!TERMINAL.includes(j.st) && j.st !== "cancelling" && j.kind !== "setup") bits.push(`${Math.round(pct)}%`);
    if (num(j.gb) != null) bits.push(`${fmt(j.gb, 1)} GB`);
    if (num(j.speed) != null) bits.push(`${fmt(j.speed, 0)} MB/s`);
    if (j.message) bits.push(String(j.message));
    if (j.st === "error" && j.error) bits.push(String(j.error));
    const tone = j.st === "error" ? ' data-tone="danger"' : "";
    const bar = j.kind === "setup" ? "" :
      `<div class="st-progress"${tone}><div class="st-progress__bar" style="width:${pct}%"></div></div>`;
    // a job the user can still stop: everything that is not finished (and not mid-cancel)
    const cancellable = !TERMINAL.includes(j.st) && j.st !== "cancelling";
    return (
      `<div class="mv-job${j.st === "done" ? " mv-job--done" : ""}${j.st === "cancelled" ? " mv-job--cancelled" : ""}">` +
      `<div class="mv-job__row">` +
      `<span class="mv-job__name" title="${esc(j.source || j.id)}">${esc(j.source || j.id)}</span>` +
      `<span class="muted mv-job__detail" title="${esc(bits.join(" · "))}">${esc(bits.join(" · "))}</span>` +
      (cancellable
        ? `<button type="button" class="st-btn st-btn--secondary mv-btn" data-cancel="${esc(j.id)}"` +
          ` title="${esc(tr("models.job.cancel.tip", "Stop this job"))}">${esc(tr("models.job.cancel", "Cancel"))}</button>`
        : "") +
      `<button type="button" class="st-btn st-btn--icon" data-dismiss="${esc(j.id)}"` +
      ` aria-label="${esc(tr("models.job.dismiss", "Dismiss"))}" title="${esc(tr("models.job.dismiss", "Dismiss"))}">` +
      `<svg class="st-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6L18 18M18 6L6 18" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>` +
      `</button></div>` +
      bar +
      `</div>`
    );
  }

  function renderJobs() {
    const box = $("models-jobs");
    if (!box) return;
    const sig = JSON.stringify(state.jobs.map((j) => [j.id, j.st, j.progress, j.gb, j.speed, j.error, j.message]));
    if (sig === state.jobSig) return;
    state.jobSig = sig;
    box.innerHTML = state.jobs.map(jobHtml).join("");
    if (!state.jobs.some((j) => !TERMINAL.includes(j.st)) && jobTimer) { clearInterval(jobTimer); jobTimer = null; }
  }

  async function submitInstall() {
    const gguf = $("models-install-gguf").value.trim();
    const hf = $("models-install-hf").value.trim();
    if (!gguf && !hf) { toast("warn", tr("models.install.need", "Enter a GGUF path or a Hugging Face repository")); return; }
    const source = gguf || hf;
    const btn = $("models-install-go");
    btn.disabled = true;
    try {
      const r = await post("models/install", gguf ? {gguf} : {hf});
      const job = r.job == null ? "" : String(r.job);
      if (!job) throw new Error(tr("models.install.noJob", "The server did not return a job id"));
      state.jobs.unshift({id: job, source, st: "downloading", progress: 0, gb: null, speed: null, error: "", notified: false});
      $("models-install-gguf").value = ""; $("models-install-hf").value = "";
      toggleInstall(false);
      renderJobs();
      if (!jobTimer) jobTimer = setInterval(pollJobs, 1200);
      toast("info", tr("models.install.started", "Installing {name}…", {name: source}));
    } catch (e) {
      toast("error", tr("models.install.failed", "Install failed"), errText(e));
    } finally { btn.disabled = false; }
  }

  // The Set up card's confirm: POST /models/setup for the model the card is open for.  The server answers
  // 200 {"job": …} (a setting job the same poller watches), or {"status": "configured"} when the config
  // appeared in the meantime - both end with the card closed and the table refreshed.
  async function submitSetup() {
    const id = state.setupFor;
    if (!id) return;
    const m = state.models.find((x) => String(x.id) === String(id)) || {};
    const name = m.title || m.id || id;
    const btn = $("models-setup-go");
    btn.disabled = true;
    try {
      const payload = m.mmproj ? {id, vision: state.setupVision[id] !== false} : {id};
      if (state.setupMode === "overwrite") payload.mode = "overwrite";
      const ctxSel = $("models-setup-context");
      if (ctxSel && ctxSel.value) payload.context = Number(ctxSel.value);
      const r = await post("models/setup", payload);
      closeSetup();
      if (r && r.status === "configured") {
        toast("info", tr("models.setup.already", "{name} is already set up - load it any time", {name}));
        refresh();
        return;
      }
      if (r && r.moved_aside) {
        toast("info", tr("models.setup.moved", "The old configuration is kept at {path}", {path: r.moved_aside}));
      }
      const job = r && r.job != null ? String(r.job) : "";
      if (!job) throw new Error(tr("models.setup.noJob", "The server did not return a job id"));
      state.jobs.unshift({id: job, source: name, kind: "setup", st: "setting",
                          progress: null, gb: null, speed: null, error: "", message: "", notified: false});
      renderJobs();
      if (!jobTimer) jobTimer = setInterval(pollJobs, 1200);
      toast("info", tr("models.setup.started", "Setting up {name}…", {name}));
    } catch (e) {
      toast("error", tr("models.setup.failed", "Setup failed"), errText(e));
    } finally { btn.disabled = false; }
  }

  // The job card's Cancel: POST /models/install/cancel {job}.  The server flips the job to
  // "cancelled" (a setup's setup.py is killed; a download's thread stops at its next check) and
  // the poller picks the new state up.  404 = the server no longer knows the job (restarted or
  // trimmed): the card is dropped; 409 = it already finished or was cancelled: the next poll
  // shows the truth.  Like every job call here, a failure never breaks the page.
  async function cancelJob(jid) {
    const j = state.jobs.find((x) => x.id === jid);
    if (!j || TERMINAL.includes(j.st) || j.st === "cancelling") return;
    const prev = j.st;
    j.st = "cancelling";                       // optimistic: the Cancel button goes away at once
    renderJobs();
    try {
      await post("models/install/cancel", {job: jid});
      toast("info", tr("models.job.cancel.sent", "Cancelling {name}…", {name: j.source}));
    } catch (e) {
      j.st = prev;
      if (e && e.status === 404) {
        state.jobs = state.jobs.filter((x) => x.id !== jid);
        toast("warn", tr("models.job.cancel.gone", "{name} is no longer on the server", {name: j.source}));
      } else if (e && e.status === 409) {
        toast("info", tr("models.job.cancel.conflict", "{name} already finished or was cancelled", {name: j.source}));
      } else {
        toast("error", tr("models.job.cancel.failed", "Could not cancel {name}", {name: j.source}), errText(e));
      }
    }
    renderJobs();
    pollJobs();                                // pick the new state up without waiting for the timer
  }

  async function pollJobs() {
    if (jobsFetching) return;
    const active = state.jobs.filter((j) => !TERMINAL.includes(j.st));
    if (!active.length) { clearInterval(jobTimer); jobTimer = null; return; }
    jobsFetching = true;
    try {
      for (const j of active) {
        try {
          const r = await api(`models/install/${encodeURIComponent(j.id)}`, {headers: headers()});
          if (typeof r.state === "string" && r.state) j.st = r.state;
          if (num(r.progress) != null) j.progress = r.progress;
          if (num(r.gb) != null) j.gb = r.gb;
          if (num(r.speed_mbps) != null) j.speed = r.speed_mbps;
          if (typeof r.message === "string") j.message = r.message;
          const je = dataErr(r); if (je) j.error = je;
        } catch (e) {
          // a flaky poll keeps the last known state; the next tick tries again - but a 404 means
          // the server no longer knows the job (restarted or trimmed), so the card is dropped
          if (e && e.status === 404) state.jobs = state.jobs.filter((x) => x.id !== j.id);
        }
        if (!j.notified && TERMINAL.includes(j.st)) {
          j.notified = true;
          const setup = j.kind === "setup";
          if (j.st === "done") {
            toast("success", setup
              ? tr("models.job.doneToastSetup", "{name} is set up - load it any time", {name: j.source})
              : tr("models.job.doneToast", "{name} is installed", {name: j.source}));
            refresh();                                   // the table reflects it (a set-up model gains Load)
          } else if (j.st === "cancelled") {
            toast("info", tr("models.job.cancelledToast", "{name} was cancelled", {name: j.source}));
          } else {
            toast("error", setup
              ? tr("models.job.failToastSetup", "Setup of {name} failed", {name: j.source})
              : tr("models.job.failToast", "Install of {name} failed", {name: j.source}), j.error || "");
          }
        }
      }
    } finally { jobsFetching = false; renderJobs(); }
  }

  // ------------------------------------------------------------------ per-model actions
  async function doAction(kind, id) {
    if (!id || state.pending.has(id)) return;
    const m = state.models.find((x) => String(x.id) === String(id)) || {};
    const name = m.title || m.id || id;
    if (kind === "flags") {
      const modals = window.IcarusViews && window.IcarusViews.modals;   // Part E; keep the receiver for its method
      if (modals && typeof modals.openFlags === "function") modals.openFlags(id);
      else toast("info", tr("models.flags.unavailable", "The flags editor is not available yet"));
      return;
    }
    if (kind === "setup") { openSetup(m); return; }   // the card's confirm POSTs; nothing runs before that
    if (kind === "engine-shape") { buildShapeEngine(id); return; }   // a polled background job, not a pending action
    if (kind === "vision") {
      if (m.configured === false) {
        state.setupVision[id] = state.setupVision[id] === false;
        if (state.setupFor === String(id)) {
          $("models-setup-vis").checked = state.setupVision[id] !== false;
          syncSetupCmd(m);
        }
        renderTable();
        return;
      }
      const next = !m.vision_enabled;
      state.pending.add(id);
      render();
      try {
        const data = await post("models/vision", {id, enabled: next});
        const file = (data && data.mmproj_name) || m.mmproj_name || "";
        const note = data && data.reload ? tr("models.vision.reload", "Reload the model to apply.") : "";
        toast("success", next
          ? (file ? tr("models.vision.enabledFile", "Vision enabled for {name} ({file})", {name, file})
                  : tr("models.vision.enabled", "Vision enabled for {name}", {name}))
          : tr("models.vision.disabled", "Vision disabled for {name}", {name}), note);
      } catch (e) {
        toast("error", tr("models.vision.failed", "Could not update vision"), errText(e));
      } finally {
        state.pending.delete(id);
        refresh(true);
      }
      return;
    }
    if (state.swapping) {   // the server is re-execing into another model: these POSTs would answer 409
      toast("info", tr("models.swapping.wait", "The server is already restarting; wait for it to come back."));
      return;
    }
    state.pending.add(id);
    render();
    try {
      if (kind === "unload") {
        await post("models/unload", {});
        toast("success", tr("models.unload.done", "{name} unloaded", {name}));
      } else {   // "load" and "switch" both ask the router to bring this model up (POST /models/load {id})
        const data = await post("models/load", {id});
        if (data && data.status === "swapping") { beginSwap(data, name); return; }   // the finally still runs
        toast("info", kind === "switch"
          ? tr("models.switch.started", "Switching to {name}…", {name})
          : tr("models.load.started", "Loading {name}…", {name}));
      }
    } catch (e) {
      const msg = errText(e);
      if (/no run config/i.test(msg)) {
        // an older server (or a config deleted between scans) answers the 501 that names setup.py:
        // offer the Set up card for this model instead of a bare error
        openSetup(m);
        return;
      }
      toast("error", tr("models.action.failed", "Action failed"), msg);
    } finally {
      state.pending.delete(id);
      refresh();
    }
  }

  // ------------------------------------------------------------------ the swap watch (router mode)
  // POST /models/load answered {"status":"swapping"}: the server drains in-flight requests, then re-executes into
  // the target's run config. For a few seconds nothing answers - that gap is expected, not an error. The response
  // carries the target's model_name, so the watch matches /v1/status against that exact string; the registry poll
  // keeps running through the gap and its failures must not surface as the error card while the swap is active.
  const SWAP_POLL_MS = 2000, SWAP_CAP_MS = 90000;

  function beginSwap(data, name) {
    state.swapping = {id: String(data.model || ""), name, model: String(data.model_name || ""), since: Date.now()};
    toast("info", tr("models.swapping", "Restarting with {name}…", {name}));
    if (!state.swapping.model) return;   // an older server without model_name: no exact watch, the polls take over
    if (swapTimer) clearInterval(swapTimer);
    swapTimer = setInterval(swapTick, SWAP_POLL_MS);
  }

  async function swapTick() {
    const s = state.swapping;
    if (!s) { if (swapTimer) { clearInterval(swapTimer); swapTimer = null; } return; }
    if (Date.now() - s.since > SWAP_CAP_MS) {   // still not back: stop watching, keep the registry poll, say so
      clearInterval(swapTimer); swapTimer = null; state.swapping = null;
      toast("info", tr("models.swapping.slow",
        "The server is taking longer than expected — the table updates when it is back."));
      refresh(); render();
      return;
    }
    let data = null;
    try { data = await api("v1/status", {headers: headers()}); } catch (e) { return; }   // the gap: expected
    if (!data || data.router || data.model !== s.model) return;   // the old process still answers, or not the new one yet
    clearInterval(swapTimer); swapTimer = null; state.swapping = null;
    toast("success", tr("models.swapping.done", "Restarted with {name}", {name: s.name}));
    refresh(); render();
  }

  // ------------------------------------------------------------------ registration (contract §1)
  V.models = {init, refresh};
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();

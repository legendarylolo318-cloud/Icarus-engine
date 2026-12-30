// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// serve/web/wizard.js - the first-run wizard: sudo gate -> splash -> PC role -> model folder -> Build (the model
// set up through POST /models/setup, its progress live) -> the optional two-PC reverse-proxy (icarus-lb) step.  Renders into #wizard-root,
// which the shell (Part F) adds; every container and fetch here is guarded, so the file is a no-op when
// the shell has not added the overlay yet or the /wizard endpoints do not exist (yet).
/* global tr, toast, headers */
"use strict";
(() => {
  const V = (window.IcarusViews = window.IcarusViews || {});

  // ---- defensive wrappers around the app.js globals (app.js loads before this file, but never assume)
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  const fill = (s, vars) => String(s).replace(/\{(\w+)\}/g, (m, k) => (vars && k in vars ? String(vars[k]) : m));
  const trf = (key, fb, vars) => {
    try { return typeof tr === "function" ? tr(key, fb, vars) : fill(fb, vars); } catch (e) { return fill(fb, vars); }
  };
  const hdrs = (json) => {
    try { return typeof headers === "function" ? headers(json) : (json ? {"Content-Type": "application/json"} : {}); }
    catch (e) { return json ? {"Content-Type": "application/json"} : {}; }
  };
  const say = (kind, title, text) => { try { if (typeof toast === "function") toast(kind, title, text || ""); } catch (e) { /* no toasts */ } };
  const LS = "xestrata.wizard.";
  const remember = (k, v) => { try { if (v === undefined) return localStorage.getItem(LS + k); localStorage.setItem(LS + k, v); } catch (e) { /* private mode */ } return null; };

  // ---- the server, defensively: POST /wizard/<action> first, then fall back to POST /settings, and
  // report 404/405/501 as "missing" so each step can degrade to a manual instruction instead of failing.
  async function api(method, path, body) {
    try {
      const init = {method};
      const h = hdrs(body != null);
      if (body != null) { init.headers = h; init.body = JSON.stringify(body); } else { init.headers = h; }
      const r = await fetch(path, init);
      let data = null;
      try { const ct = r.headers.get("content-type") || ""; if (ct.includes("json")) data = await r.json(); } catch (e) { /* not json */ }
      if (!r.ok) {
        const missing = r.status === 404 || r.status === 405 || r.status === 501;
        return {ok: false, missing, status: r.status, error: (data && (data.error || data.message)) || ("HTTP " + r.status)};
      }
      return {ok: true, status: r.status, data: data == null ? {} : data};
    } catch (e) {
      return {ok: false, missing: false, status: 0, error: String((e && e.message) || e)};
    }
  }
  // POST a wizard action; if the server has no /wizard routes, try the shared-settings route instead.
  async function postWizard(action, body) {
    const r = await api("POST", "wizard/" + action, body || {});
    if (r.ok || !r.missing) return r;
    const r2 = await api("POST", "settings", Object.assign({wizard_action: action}, body || {}));
    if (r2.ok) return r2;
    return {ok: false, missing: r2.missing || r.missing, status: r2.status, error: r2.error};
  }

  // ---- the step list.  The helper branch skips the model-folder step (contract §4 Part D).
  const STEPS = [
    {id: "sudo", label: () => trf("wiz.step.sudo", "Permissions")},
    {id: "splash", label: () => trf("wiz.step.splash", "Welcome")},
    {id: "role", label: () => trf("wiz.step.role", "This PC")},
    {id: "models", label: () => trf("wiz.step.models", "Model folder"), mainOnly: true},
    {id: "build", label: () => trf("wiz.step.build", "Build")},
    {id: "lb", label: () => trf("wiz.step.lb", "Two-PC pool"), optional: true},
    {id: "done", label: () => trf("wiz.step.done", "Finish")},
  ];
  const activeSteps = () => STEPS.filter((s) => !(s.mainOnly && state.role === "helper"));
  const stepIndex = (id) => activeSteps().findIndex((s) => s.id === id);

  const state = {
    open: false, idx: 0, role: null, sudo: null,          // sudo: null = unchecked, "ok" | "fail" | "missing"
    modelsDir: "", models: [], hf: "", hfPath: "", model: "",   // the folder's models (POST /wizard/model-dir), the one to set up
    lb: {deploy: true, hermes: false, a: "", b: "", slots: 3, sentKey: ""}, build: {job: null, phase: "idle", error: "", logPath: "", kind: ""},
  };
  let buildTimer = null, autoOpened = false, built = false, busy = false;

  // ---- the overlay shell: header (title + close), stepper, body, footer (back / primary / skip)
  function buildShell(root) {
    root.innerHTML = `
      <div class="wz-scrim" id="wz-scrim"></div>
      <div class="wz-panel" role="dialog" aria-modal="true" aria-labelledby="wz-title">
        <div class="wz-head">
          <div>
            <div class="wz-kicker">Icarus</div>
            <h1 class="wz-title" id="wz-title">${esc(trf("wiz.title", "Set up Icarus"))}</h1>
          </div>
          <button type="button" class="st-btn st-btn--icon" id="wz-close" aria-label="${esc(trf("close", "Close"))}">
            <svg class="st-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6L18 18M18 6L6 18" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>
          </button>
        </div>
        <nav class="wz-steps" id="wz-steps" aria-label="${esc(trf("wiz.title", "Set up Icarus"))}"></nav>
        <div class="wz-body" id="wz-body"></div>
        <div class="wz-foot">
          <button type="button" class="st-btn st-btn--secondary" id="wz-back">${esc(trf("wiz.back", "Back"))}</button>
          <span class="spacer"></span>
          <button type="button" class="wz-skip" id="wz-skip">${esc(trf("wiz.skip", "Skip for now"))}</button>
          <button type="button" class="st-btn st-btn--primary" id="wz-next">${esc(trf("wiz.continue", "Continue"))}</button>
        </div>
      </div>`;
    $("wz-close").onclick = () => close();
    $("wz-skip").onclick = () => {
      const cur = activeSteps()[state.idx];
      if (cur && cur.optional) { go(state.idx + 1); return; }         // "Not now": this step only
      remember("skipped", "1"); close();
    };
    $("wz-back").onclick = () => go(state.idx - 1);
    $("wz-next").onclick = () => next();
    $("wz-scrim").onclick = () => close();
    document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && state.open) close(); });
  }

  function renderStepper() {
    const el = $("wz-steps");
    if (!el) return;
    el.innerHTML = activeSteps().map((s, i) => {
      const cls = i < state.idx ? "is-done" : i === state.idx ? "is-current" : "is-todo";
      return `<span class="wz-step ${cls}" ${i === state.idx ? 'aria-current="step"' : ""}>` +
        `<span class="wz-step__dot">${i < state.idx ? "✓" : i + 1}</span><span class="wz-step__label">${esc(s.label())}</span></span>`;
    }).join("");
  }

  function setFooter(primaryLabel, opts = {}) {
    const back = $("wz-back"), next = $("wz-next"), skip = $("wz-skip");
    if (back) back.hidden = state.idx === 0;
    if (skip) {
      const cur = activeSteps()[state.idx];
      skip.hidden = !!opts.hideSkip || state.idx === activeSteps().length - 1;
      skip.textContent = cur && cur.optional ? trf("wiz.notNow", "Not now") : trf("wiz.skip", "Skip for now");
    }
    if (next) {
      next.hidden = !!opts.hideNext;
      next.textContent = primaryLabel || trf("wiz.continue", "Continue");
      next.disabled = !!opts.disabled;
    }
  }

  function go(i) {
    const steps = activeSteps();
    if (i < 0 || i >= steps.length) return;
    stopBuildPoll();
    state.idx = i;
    renderStepper();
    renderStep(steps[i].id);
  }
  function next() {
    if (busy) return;                       // one action at a time: the async steps await below
    busy = true;
    const id = activeSteps()[state.idx].id;
    const done = (p) => Promise.resolve(p).then(() => { busy = false; }, () => { busy = false; });
    if (id === "role") return done(saveRole());
    if (id === "models") return done(saveModelDir());
    if (id === "lb") {
      const key = JSON.stringify([normAddr(state.lb.a), normAddr(state.lb.b), state.lb.deploy, state.lb.hermes, state.lb.slots]);
      if (state.lb.sentKey === key) { busy = false; go(state.idx + 1); return; }   // the pool step is done (or the server can't do it): move on
      return done(runLb());
    }
    if (id === "build") {
      const ph = state.build.phase;
      if (ph === "idle" || ph === "failed") return done(startBuild());   // the footer's primary button is Start/Retry here
      busy = false;
      if (ph === "running") return;                                      // the button is disabled while building
    }
    if (id === "done") return done(finish());
    go(state.idx + 1);
    busy = false;
  }

  // ---- each step: renders into #wz-body and sets the footer
  function renderStep(id) {
    const body = $("wz-body");
    if (!body) return;
    if (id === "sudo") renderSudo(body);
    else if (id === "splash") renderSplash(body);
    else if (id === "role") renderRole(body);
    else if (id === "models") renderModels(body);
    else if (id === "lb") renderLb(body);
    else if (id === "build") renderBuild(body);
    else renderDone(body);
  }

  function renderSudo(body) {
    body.innerHTML = `
      <h2>${esc(trf("wiz.sudo.title", "System permissions"))}</h2>
      <p>${esc(trf("wiz.sudo.text", "Icarus may need administrator rights (sudo) to install packages, services or drivers while setting up this PC. Every change it makes is shown here as it happens."))}</p>
      <div class="wz-note" id="wz-sudo-note" hidden></div>
      <button type="button" class="st-btn st-btn--secondary" id="wz-sudo-check">${esc(trf("wiz.sudo.check", "Check permissions"))}</button>`;
    setFooter(trf("wiz.continue", "Continue"));
    $("wz-sudo-check").onclick = async () => {
      const btn = $("wz-sudo-check");
      if (btn) { btn.disabled = true; }
      const r = await postWizard("sudo", {action: "check"});
      const note = $("wz-sudo-note");
      const said = r.ok && r.data ? r.data.sudo : "";
      state.sudo = !r.ok ? (r.missing ? "missing" : "fail") : said === "password" ? "password" : said === "none" ? "none" : "ok";
      if (note) {
        note.hidden = false;
        if (state.sudo === "password") { note.className = "wz-note wz-note--info"; note.textContent = trf("wiz.sudo.password", "sudo works here and will ask for your password in the terminal where Icarus runs when a step needs it."); }
        else if (state.sudo === "none") { note.className = "wz-note wz-note--warn"; note.textContent = trf("wiz.sudo.none", "There is no sudo on this PC: a step that needs administrator rights says what to run as root."); }
        else if (state.sudo === "ok") { note.className = "wz-note wz-note--ok"; note.textContent = trf("wiz.sudo.ok", "Permissions look good."); }
        else if (state.sudo === "missing") { note.className = "wz-note wz-note--warn"; note.textContent = trf("wiz.sudo.missing", "This server cannot check permissions from the browser; sudo may be asked for on the PC itself during later steps."); }
        else { note.className = "wz-note wz-note--danger"; note.textContent = trf("wiz.sudo.fail", "Could not check permissions: {error}", {error: r.error || ""}); }
      }
      if (btn) btn.disabled = false;
    };
  }

  function renderSplash(body) {
    body.innerHTML = `
      <div class="wz-splash">
        <div class="wz-splash__word">Icarus</div>
        <div class="wz-splash__tag">${esc(trf("wiz.splash.tagline", "Big models on two PCs"))}</div>
        <p>${esc(trf("wiz.splash.text", "This wizard sets up Icarus on this PC: its role, the model folder and the first build, then (if you have one) the second PC."))}</p>
      </div>`;
    setFooter(trf("wiz.continue", "Continue"));
  }

  function renderRole(body) {
    const cur = state.role || (typeof health !== "undefined" && health && health.local_role) || "main";
    state.role = cur === "helper" ? "helper" : "main";
    renderStepper();   // the pre-selected role already decides whether the model-folder step is in the branch
    body.innerHTML = `
      <h2>${esc(trf("wiz.role.title", "What does this PC do?"))}</h2>
      <div class="wz-choices" role="radiogroup" aria-label="${esc(trf("wiz.role.title", "What does this PC do?"))}">
        <label class="wz-choice" data-role="main">
          <input type="radio" name="wz-role" value="main" ${state.role === "main" ? "checked" : ""}>
          <span class="wz-choice__body">
            <span class="wz-choice__title">${esc(trf("wiz.role.main", "Main PC"))}</span>
            <span class="wz-choice__text">${esc(trf("wiz.role.mainText", "Runs models on this PC."))}</span>
          </span>
        </label>
        <label class="wz-choice" data-role="helper">
          <input type="radio" name="wz-role" value="helper" ${state.role === "helper" ? "checked" : ""}>
          <span class="wz-choice__body">
            <span class="wz-choice__title">${esc(trf("wiz.role.helper", "Helper PC"))}</span>
            <span class="wz-choice__text">${esc(trf("wiz.role.helperText", "Lends its compute to the main PC and skips the model-folder steps."))}</span>
          </span>
        </label>
      </div>
      <div class="wz-note" id="wz-role-note" hidden></div>`;
    setFooter(trf("wiz.continue", "Continue"));
    body.querySelectorAll('input[name="wz-role"]').forEach((inp) => {
      inp.onchange = () => { state.role = inp.value; renderStepper(); };   // the stepper drops/adds the model-folder step
    });
  }

  async function saveRole() {
    const note = $("wz-role-note");
    const r = await api("POST", "helpers/local-role", {role: state.role});
    if (note) {
      note.hidden = false;
      if (r.ok) { note.className = "wz-note wz-note--ok"; note.textContent = trf("wiz.role.saved", "Role saved: {role}", {role: state.role}); }
      else { note.className = "wz-note wz-note--warn"; note.textContent = trf("wiz.role.saveFail", "Could not save the role on the server: {error}", {error: r.error || ""}); }
    }
    go(state.idx + 1);   // the helper branch skips the model-folder step via activeSteps()
  }

  function renderModels(body) {
    body.innerHTML = `
      <h2>${esc(trf("wiz.models.title", "Where are the models?"))}</h2>
      <p>${esc(trf("wiz.models.text", "The folder that holds this PC's model files (GGUF), or a Hugging Face repo to download from."))}</p>
      <div class="wz-field">
        <label for="wz-models-dir">${esc(trf("wiz.models.dirLabel", "Model folder"))}</label>
        <input class="st-input" id="wz-models-dir" type="text" autocomplete="off" spellcheck="false"
               placeholder="${esc(trf("wiz.models.dirPlaceholder", "/home/you/Icarus/data"))}" value="${esc(state.modelsDir)}">
      </div>
      <div class="wz-note" id="wz-models-note" hidden></div>`;
    setFooter(trf("wiz.continue", "Continue"));
    const inp = $("wz-models-dir");
    if (inp) inp.oninput = () => { state.modelsDir = inp.value.trim(); };
  }

  async function saveModelDir() {
    const note = $("wz-models-note");
    if (!state.modelsDir) {
      if (note) { note.hidden = false; note.className = "wz-note wz-note--danger"; note.textContent = trf("wiz.models.required", "Enter a folder path or a Hugging Face repo first."); }
      return;
    }
    const looksLikeRepo = !/^[/~.]/.test(state.modelsDir) && !state.modelsDir.includes(".gguf");
    const r = await postWizard("model-dir", looksLikeRepo ? {hf: state.modelsDir} : {path: state.modelsDir});
    const show = (cls, text) => { if (note) { note.hidden = false; note.className = "wz-note " + cls; note.textContent = text; } };
    if (!r.ok) {                                             // stay here: without a model there is nothing to build
      const err = r.error && r.error.message ? r.error.message : r.error;
      show("wz-note--danger", trf("wiz.models.saveFail", "Could not save the model folder: {error}", {error: err || ""}));
      return;
    }
    const d = r.data || {};
    state.hf = d.hf || "";
    state.hfPath = d.hf ? d.path || "" : "";
    state.models = Array.isArray(d.models) ? d.models : [];
    if (!state.hf && !state.models.length) {
      show("wz-note--danger", trf("wiz.models.none", "No model (GGUF file or pack) was found in {path}.", {path: d.path || state.modelsDir}));
      return;
    }
    const pick = state.models.find((m) => !m.configured && !m.pack) || state.models.find((m) => !m.pack) || state.models[0];
    state.model = pick ? pick.id : "";
    state.build = {job: null, phase: "idle", error: "", logPath: "", kind: ""};
    go(state.idx + 1);
  }

  // ---- the reverse-proxy step (plan §10.2): two :8095 addresses -> generate/deploy icarus-lb.py ->
  // install icarus-lb.service (systemd user, Restart=always) -> optionally the Hermes delegation block.
  function renderLb(body) {
    const host = (typeof location !== "undefined" && location.hostname) || "127.0.0.1";
    if (!state.lb.a) state.lb.a = host + ":8095";
    const model = (typeof health !== "undefined" && health && health.model) || "";
    body.innerHTML = `
      <h2>${esc(trf("wiz.lb.title", "Pool two PCs (reverse proxy)"))}</h2>
      <p>${esc(trf("wiz.lb.text", "icarus-lb.py listens on this PC at :8096 and spreads requests over both PCs' :8095 engines. Optional - you can set this up later from the Monitor tab."))}</p>
      <div class="wz-row">
        <div class="wz-field">
          <label for="wz-lb-a">${esc(trf("wiz.lb.thisPc", "This PC's address"))}</label>
          <input class="st-input" id="wz-lb-a" type="text" autocomplete="off" spellcheck="false" placeholder="192.168.1.174:8095" value="${esc(state.lb.a)}">
        </div>
        <div class="wz-field">
          <label for="wz-lb-b">${esc(trf("wiz.lb.otherPc", "The other PC's address"))}</label>
          <input class="st-input" id="wz-lb-b" type="text" autocomplete="off" spellcheck="false" placeholder="192.168.1.101:8095" value="${esc(state.lb.b)}">
        </div>
      </div>
      <label class="wz-check"><input type="checkbox" id="wz-lb-deploy" ${state.lb.deploy ? "checked" : ""}>
        <span>${esc(trf("wiz.lb.deploy", "Generate icarus-lb.py and install icarus-lb.service"))}</span></label>
      <details class="wz-unit" id="wz-lb-unit">
        <summary>${esc(trf("wiz.lb.unitPreview", "Show the service file"))}</summary>
        <pre class="wz-log wz-log--small">${esc(serviceUnitPreview())}</pre>
      </details>
      <label class="wz-check"><input type="checkbox" id="wz-lb-hermes" ${state.lb.hermes ? "checked" : ""}>
        <span>${esc(trf("wiz.lb.hermes", "Also write the Hermes delegation block"))}</span></label>
      <div id="wz-lb-hermes-box" ${state.lb.hermes ? "" : "hidden"}>
        <div class="wz-row">
          <div class="wz-field">
            <label for="wz-lb-base">${esc(trf("wiz.lb.baseUrl", "Hermes base_url"))}</label>
            <input class="st-input" id="wz-lb-base" type="text" autocomplete="off" spellcheck="false" value="http://127.0.0.1:8096">
          </div>
          <div class="wz-field">
            <label for="wz-lb-model">${esc(trf("wiz.lb.model", "Hermes model"))}</label>
            <input class="st-input" id="wz-lb-model" type="text" autocomplete="off" spellcheck="false" placeholder="${esc(model || "model id")}" value="${esc(model)}">
          </div>
          <div class="wz-field wz-field--narrow">
            <label for="wz-lb-slots">${esc(trf("wiz.lb.slots", "Batch slots per PC"))}</label>
            <input class="st-input" id="wz-lb-slots" type="number" min="1" max="64" value="${esc(state.lb.slots)}">
          </div>
        </div>
        <div class="wz-note wz-note--info" id="wz-lb-ceiling"></div>
      </div>
      <div class="wz-note" id="wz-lb-note" hidden></div>`;
    setFooter(trf("wiz.lb.deployBtn", "Set up the pool"), {});
    const bind = (id, fn) => { const el = $(id); if (el) el.oninput = fn; };
    bind("wz-lb-a", (ev) => { state.lb.a = ev.target.value.trim(); });
    bind("wz-lb-b", (ev) => { state.lb.b = ev.target.value.trim(); });
    bind("wz-lb-slots", (ev) => { state.lb.slots = Math.max(1, parseInt(ev.target.value, 10) || 3); paintCeiling(); });
    const dep = $("wz-lb-deploy"), her = $("wz-lb-hermes");
    if (dep) dep.onchange = () => { state.lb.deploy = dep.checked; };
    if (her) her.onchange = () => {
      state.lb.hermes = her.checked;
      const box = $("wz-lb-hermes-box");
      if (box) box.hidden = !her.checked;
    };
    paintCeiling();
  }

  function paintCeiling() {
    const el = $("wz-lb-ceiling");
    if (!el) return;
    const pcs = 2, n = state.lb.slots * pcs;
    el.textContent = trf("wiz.lb.ceiling", "{slots} slots × {pcs} PCs = {n} parallel children", {slots: state.lb.slots, pcs, n});
  }

  // what the wizard asks the server to write; shown as a preview so a missing endpoint is not a dead end
  function serviceUnitPreview() {
    return [
      "[Unit]",
      "Description=Icarus load balancer (two-PC pool)",
      "",
      "[Service]",
      "ExecStart=/usr/bin/env python3 %h/icarus-lb.py",
      "Restart=always",
      "RestartSec=2",
      "",
      "[Install]",
      "WantedBy=default.target",
    ].join("\n");
  }

  function normAddr(v) {
    v = String(v || "").trim().replace(/^https?:\/\//i, "").replace(/\/.*$/, "");
    if (!v) return "";
    if (!v.includes(":")) v += ":8095";                    // no port given: Icarus engines listen on :8095
    return v;
  }
  const addrOk = (v) => /^(\[[0-9a-fA-F:.]+\]|[a-zA-Z0-9._-]+):\d{1,5}$/.test(v);

  async function runLb() {
    const note = $("wz-lb-note");
    const a = normAddr(state.lb.a), b = normAddr(state.lb.b);
    state.lb.a = a; state.lb.b = b;
    // what this step has already done: unchanged inputs + a finished (or server-less) attempt -> Continue moves on
    const key = JSON.stringify([a, b, state.lb.deploy, state.lb.hermes, state.lb.slots]);
    const settled = () => { state.lb.sentKey = key; setFooter(trf("wiz.continue", "Continue")); };
    const setNote = (cls, text) => { if (note) { note.hidden = false; note.className = "wz-note " + cls; note.textContent = text; } };
    if (!a || !b || !addrOk(a) || !addrOk(b)) {
      setNote("wz-note--danger", trf("wiz.lb.invalid", "Enter both addresses as host or host:port (for example 192.168.1.174:8095)."));
      return;
    }
    const backends = [a, b];
    setNote("wz-note--info", trf("wiz.lb.deploying", "Writing icarus-lb.py…"));
    let r = await postWizard("lb/generate", {backends, listen: "127.0.0.1:8096"});
    if (!r.ok && r.missing) {
      setNote("wz-note--warn", trf("wiz.lb.missing", "This server does not offer the pool setup endpoints yet - skip this step and use the Monitor tab later, or set up icarus-lb.py by hand."));
      settled();
      return;
    }
    if (!r.ok) { setNote("wz-note--danger", trf("wiz.lb.fail", "{what} failed: {error}", {what: trf("wiz.lb.deploy", "Generate icarus-lb.py and install icarus-lb.service"), error: r.error || ""})); return; }
    if (state.lb.deploy) {
      setNote("wz-note--info", trf("wiz.lb.installing", "Installing icarus-lb.service…"));
      const r2 = await postWizard("lb/install", {backends, service: "icarus-lb", restart: "always", start: true});
      if (!r2.ok) {
        if (r2.missing) {
          setNote("wz-note--warn", trf("wiz.lb.missing", "This server does not offer the pool setup endpoints yet - skip this step and use the Monitor tab later, or set up icarus-lb.py by hand."));
          settled();
        } else {
          setNote("wz-note--danger", trf("wiz.lb.fail", "{what} failed: {error}", {what: trf("wiz.lb.install", "Install icarus-lb.service"), error: r2.error || ""}));
        }
        return;
      }
    }
    if (state.lb.hermes) {
      const base = ($("wz-lb-base") && $("wz-lb-base").value.trim()) || "http://127.0.0.1:8096";
      const model = ($("wz-lb-model") && $("wz-lb-model").value.trim()) || (typeof health !== "undefined" && health && health.model) || "";
      const slots = state.lb.slots, pcs = backends.length;
      const r3 = await postWizard("lb/hermes", {
        base_url: base, model, slots, pcs,
        max_concurrent_children: slots * pcs,               // the pool ceiling (plan §10.3)
        block: hermesBlock(base, model, slots * pcs),
      });
      if (!r3.ok && !r3.missing) {
        setNote("wz-note--danger", trf("wiz.lb.fail", "{what} failed: {error}", {what: trf("wiz.lb.hermes", "Also write the Hermes delegation block"), error: r3.error || ""}));
        return;
      }
      if (!r3.ok && r3.missing) {
        setNote("wz-note--warn", hermesBlock(base, model, slots * pcs) + "\n\n" + trf("wiz.lb.missing", "This server does not offer the pool setup endpoints yet - skip this step and use the Monitor tab later, or set up icarus-lb.py by hand."));
        settled();
        return;
      }
    }
    setNote("wz-note--ok", trf("wiz.lb.done", "Two-PC pool is set up."));
    settled();
    say("success", trf("wiz.lb.title", "Pool two PCs (reverse proxy)"), trf("wiz.lb.done", "Two-PC pool is set up."));
  }

  function hermesBlock(base, model, children) {
    return [
      "# Hermes delegation - written by the Icarus wizard",
      `base_url = "${base}"`,
      `model = "${model || ""}"`,
      `max_concurrent_children = ${children}`,
    ].join("\n");
  }

  // ---- the Build step: start a build job, tail its log live, and show a Build Failed state with the
  // log path and a troubleshooting hint.  Uses /wizard/build when it exists, else /models/install.
  function renderBuild(body) {
    const ph = state.build.phase;
    body.innerHTML = `
      <h2>${esc(trf("wiz.build.title", "Build"))}</h2>
      <p>${esc(state.role === "helper"
        ? trf("wiz.build.helperText", "A helper PC needs the worker compiled and its service started: run icarus helper (or ./setup.sh helper from source) on that PC, then pair it from the main PC's Monitor tab.")
        : trf("wiz.build.text", "Sets the model up for this PC: the engine is compiled the first time (20-40 minutes), then the model is prepared. Progress shows below."))}</p>
      ${state.role !== "helper" ? `<p class="wz-hint"><a href="https://github.com/legendarylolo318-cloud/Icarus-engine/blob/main/docs/COMPILE.md#build-dependencies" target="_blank" rel="noopener noreferrer">${esc(trf("wiz.build.deps", "Build dependencies: install these packages before building."))}</a></p>` : ""}
      ${state.role !== "helper" && state.models.length > 1 ? `<div class="wz-field">
        <label for="wz-build-model">${esc(trf("wiz.build.model", "Model"))}</label>
        <select class="st-input" id="wz-build-model" ${ph === "running" ? "disabled" : ""}>${state.models.map((m) =>
          `<option value="${esc(m.id)}" ${m.id === state.model ? "selected" : ""}>${esc(m.title)}${m.quant ? " · " + esc(m.quant) : ""}${m.gb ? " · " + esc(m.gb) + " GB" : ""}${m.pack ? " · " + esc(trf("wiz.build.pack", "pack")) : ""}${m.configured ? " ✓" : ""}</option>`).join("")}</select>
      </div>` : ""}
      <div id="wz-build-status" class="wz-note" hidden></div>
      <pre class="wz-log" id="wz-build-log" hidden aria-label="${esc(trf("wiz.build.title", "Build"))}"></pre>
      <div class="st-progress" id="wz-build-progress" hidden><div class="wz-progress__bar" id="wz-build-bar" style="width:0%"></div></div>
      <div id="wz-build-failed" hidden>
        <div class="wz-note wz-note--danger" id="wz-build-failed-title">${esc(trf("wiz.build.failed", "Build failed"))}</div>
        <div class="wz-note" id="wz-build-logpath" hidden></div>
        <p class="wz-hint">${esc(trf("wiz.build.hint", "Troubleshooting: make sure cmake and ninja are installed, check the free disk space, then run ./setup.sh from the Icarus folder - or press Retry."))}</p>
        <button type="button" class="st-btn st-btn--secondary" id="wz-build-retry">${esc(trf("wiz.build.retry", "Retry"))}</button>
      </div>`;
    const retry = $("wz-build-retry");
    if (retry) retry.onclick = () => startBuild();
    const sel = $("wz-build-model");
    if (sel) sel.onchange = () => { state.model = sel.value; };
    if (state.role === "helper") { setFooter(trf("wiz.continue", "Continue")); state.build.phase = "skipped"; return; }
    setFooter(ph === "idle" ? trf("wiz.build.start", "Start build") : trf("wiz.continue", "Continue"),
              {disabled: ph === "running"});
    if (ph === "running") { setBuildStatus("running"); startBuildPoll(); }
    else if (ph === "done") setBuildStatus("done");
    else if (ph === "failed") showBuildFailed(state.build.error, state.build.logPath);
  }

  function setBuildStatus(kind) {
    const el = $("wz-build-status");
    if (!el) return;
    el.hidden = false;
    if (kind === "running") { el.className = "wz-note wz-note--info"; el.textContent = trf("wiz.build.running", "Building…"); }
    else if (kind === "done") { el.className = "wz-note wz-note--ok"; el.textContent = trf("wiz.build.done", "Build finished."); }
  }

  async function startBuild() {
    const model = (typeof health !== "undefined" && health && health.model) || "";
    state.build = {job: null, phase: "running", error: "", logPath: ""};
    renderBuild($("wz-body"));
    let r = await postWizard("build", {model: state.model || model});
    if (r.ok) {
      state.build.job = (r.data && r.data.job) || null;
      state.build.kind = "build";
      startBuildPoll();
      return;
    }
    if (!r.missing) { showBuildFailed(r.error, ""); return; }
    // no build command configured (the usual case): a Hugging Face repo is downloaded first (POST /models/install),
    // then the chosen model is set up by setup.py itself (POST /models/setup), both polled at /models/install/<job>
    if (state.hf && !state.models.length) {
      const r2 = await api("POST", "models/install", {hf: state.hf});
      if (!r2.ok || !r2.data || !r2.data.job) { showBuildFailed(errText(r2), ""); return; }
      state.build.job = r2.data.job;
      state.build.kind = "download";
      startBuildPoll();
      return;
    }
    await setupModel();
  }
  const errText = (r) => (r.error && r.error.message) || (typeof r.error === "string" ? r.error : "") || ("HTTP " + r.status);
  // a download that finished: the folder's models, then the setup of the first of them
  async function afterDownload() {
    const r = await postWizard("model-dir", {path: state.hfPath});
    state.models = r.ok && r.data && Array.isArray(r.data.models) ? r.data.models : [];
    if (!state.models.length) { showBuildFailed(trf("wiz.build.noModel", "The download holds no model this PC can run."), ""); return; }
    state.model = state.models[0].id;
    renderBuild($("wz-body"));
    setBuildStatus("running");
    await setupModel();
  }
  async function setupModel() {
    if (!state.model) { showBuildUnavailable(); return; }
    const r = await api("POST", "models/setup", {id: state.model});
    if (!r.ok) { showBuildFailed(errText(r), ""); return; }
    if (r.data && r.data.job) {
      state.build.job = r.data.job;
      state.build.kind = "setup";
      startBuildPoll();
      return;
    }
    // already configured: nothing to run
    state.build.phase = "done";
    renderBuild($("wz-body"));
    setBuildStatus("done");
    if (r.data && r.data.note) appendLog(r.data.note);
  }

  function showBuildUnavailable() {
    state.build.phase = "unavailable";
    const el = $("wz-build-status");
    if (el) { el.hidden = false; el.className = "wz-note wz-note--warn"; el.textContent = trf("wiz.build.unavailable", "No build service on this server yet. You can run ./setup.sh on the PC instead, and continue."); }
    setFooter(trf("wiz.continue", "Continue"));
  }

  function showBuildFailed(error, logPath) {
    state.build.phase = "failed";
    state.build.error = error || "";
    state.build.logPath = logPath || "";
    const fail = $("wz-build-failed");
    if (fail) fail.hidden = false;
    const title = $("wz-build-failed-title");
    if (title) title.textContent = error ? trf("wiz.build.failedWith", "Build failed: {error}", {error}) : trf("wiz.build.failed", "Build failed");
    const lp = $("wz-build-logpath");
    if (lp) {
      lp.hidden = !logPath;
      lp.className = "wz-note wz-note--warn";
      lp.textContent = logPath ? trf("wiz.build.logAt", "Full log: {path}", {path: logPath}) : "";
    }
    setFooter(trf("wiz.build.retry", "Retry"));
  }

  // the live log tail: poll the build log (or the install job) every 1.6 s while the step is open
  function startBuildPoll() {
    stopBuildPoll();
    if (built) return;
    built = true;
    const log = $("wz-build-log");
    if (log) { log.hidden = false; log.textContent = ""; }
    let misses = 0, lastMsg = "";
    const tick = async () => {
      const cur = activeSteps()[state.idx];
      if (!state.open || !cur || cur.id !== "build") { stopBuildPoll(); return; }
      const job = state.build.job;
      let r = {ok: false};
      if (state.build.kind === "build") {
        r = await api("GET", "wizard/build/log?tail=120");
        if (!r.ok && job) r = await api("GET", "wizard/build/" + encodeURIComponent(job));
      } else if (job) {
        r = await api("GET", "models/install/" + encodeURIComponent(job));
      }
      if (!r.ok) {
        misses += 1;
        if (misses >= 3) { stopBuildPoll(); showBuildUnavailable(); }
        buildTimer = setTimeout(tick, 1600);
        return;
      }
      misses = 0;
      const d = r.data || {};
      let text = Array.isArray(d.lines) ? d.lines.join("\n") : (typeof d.text === "string" ? d.text : (Array.isArray(d) ? d.join("\n") : ""));
      if (!text && d.message && d.message !== lastMsg) { lastMsg = d.message; text = d.message; }   // a setup job's latest line
      if (text) appendLog(text);
      const bar = $("wz-build-bar"), prog = $("wz-build-progress");
      if (prog && typeof d.progress === "number") { prog.hidden = false; if (bar) bar.style.width = Math.max(0, Math.min(100, d.progress)) + "%"; }
      if (d.log || d.log_path || d.logPath) { state.build.logPath = d.log || d.log_path || d.logPath; }
      const st = String(d.state || d.status || "").toLowerCase();
      if (["done", "complete", "completed", "ready", "ok"].includes(st) && state.build.kind === "download") {
        stopBuildPoll();
        afterDownload();
        return;
      }
      if (["done", "complete", "completed", "ready", "ok"].includes(st)) {
        stopBuildPoll(); state.build.phase = "done"; setBuildStatus("done");
        setFooter(trf("wiz.continue", "Continue"));
        return;
      }
      if (["error", "failed", "fail"].includes(st)) {
        stopBuildPoll();
        showBuildFailed(d.error || text.split("\n").filter(Boolean).slice(-1)[0] || "", state.build.logPath);
        return;
      }
      buildTimer = setTimeout(tick, 1600);
    };
    buildTimer = setTimeout(tick, 400);
  }

  function appendLog(text) {
    const log = $("wz-build-log");
    if (!log) return;
    const nearBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 48;
    log.textContent += (log.textContent ? "\n" : "") + text;
    const lines = log.textContent.split("\n");
    if (lines.length > 400) log.textContent = lines.slice(-400).join("\n");
    if (nearBottom) log.scrollTop = log.scrollHeight;
  }

  function stopBuildPoll() {
    built = false;
    if (buildTimer) { clearTimeout(buildTimer); buildTimer = null; }
  }

  function renderDone(body) {
    body.innerHTML = `
      <div class="wz-splash">
        <div class="wz-splash__word">Icarus</div>
        <h2>${esc(trf("wiz.done.title", "All set"))}</h2>
        <p>${esc(trf("wiz.done.text", "Icarus is configured. Open the Models tab to load a model, or the Monitor tab to watch the PCs."))}</p>
        <div class="wz-note" id="wz-done-note" hidden></div>
      </div>`;
    const ready = state.role !== "helper" && state.build.phase === "done" && state.model;
    setFooter(ready ? trf("wiz.done.load", "Load the model") : trf("wiz.done.finish", "Finish"), {hideSkip: true});
  }

  async function finish() {
    if (state.role !== "helper" && state.build.phase === "done" && state.model) {
      // the model just set up: POST /models/load swaps this router shell into it (the page reloads with the server)
      const note = $("wz-done-note");
      const r = await api("POST", "models/load", {id: state.model});
      if (!r.ok && note) {
        note.hidden = false; note.className = "wz-note wz-note--danger";
        note.textContent = trf("wiz.done.loadFail", "Could not load it: {error} - load it from the Models tab.", {error: errText(r)});
        state.model = "";
        setFooter(trf("wiz.done.finish", "Finish"), {hideSkip: true});
        return;
      }
      say("success", trf("wiz.done.loading", "Loading the model"), trf("wiz.done.loadingText", "The server restarts into it; the page follows in a moment."));
    }
    remember("done", String(Date.now()));
    remember("skipped", "");
    close();
  }

  // ---- open / close / init
  function open() {
    const root = $("wizard-root");
    if (!root) return;
    if (state.open) return;
    state.open = true;
    state.idx = 0;
    root.hidden = false;
    renderStepper();
    renderStep(activeSteps()[0].id);
    const panel = root.querySelector(".wz-panel");
    if (panel) panel.focus && panel.focus();
  }

  function close() {
    const root = $("wizard-root");
    stopBuildPoll();
    state.open = false;
    if (root) root.hidden = true;
  }

  async function autoOpen() {
    if (autoOpened) return;
    // the first-choice window decides first: while it is up (or its state not yet known) the wizard waits,
    // and a "start fresh" answer opens it directly (serve/web/first-choice.js)
    if (window.IcarusFirstChoice && window.IcarusFirstChoice.blocksAutoOpen && window.IcarusFirstChoice.blocksAutoOpen()) return;
    autoOpened = true;
    if (remember("skipped") === "1" || remember("done")) return;      // already run or dismissed once
    try {
      const r = await api("GET", "health");
      if (r.ok) open();                                                // first run on a live server: show the wizard
    } catch (e) { /* server not answering: stay out of the way */ }
  }

  function init() {
    const root = $("wizard-root");
    if (!root) return;                       // the shell has not added the overlay yet: no-op
    buildShell(root);
    root.hidden = true;
    autoOpen();
  }

  function refresh() {
    // the shell calls this on boot / tab switch / metrics poll: keep the open wizard's defaults current
    if (!state.open) { autoOpen(); return; }
    if (typeof health !== "undefined" && health && health.local_role && !state.role) state.role = health.local_role;
  }

  V.wizard = {init, refresh, open, close, get isOpen() { return state.open; }};
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
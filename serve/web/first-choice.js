// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// serve/web/first-choice.js - the first-run "existing configuration?" window (GET /first-choice,
// POST /first-choice/choice; backend serve/first_choice.py).
//
// A copy of Icarus with no configuration of its own but an earlier install's on this PC no longer adopts it
// silently: setup.py marks the start as waiting and comes up as the router shell, and this window asks -
// "use existing configuration" or "start fresh" - before anything is set up, built or loaded.  It holds the
// overlay while a decision is pending; the first-run wizard waits for it (window.IcarusFirstChoice.
// blocksAutoOpen) and a "start fresh" answer opens the wizard from here.
//
// - "Use existing configuration" records the decision; when the server answers with a job (the earlier
//   install was still waiting to be adopted), that same setup runs as a build job - this window shows its
//   progress, then loads the model so the page ends up running it.  With no job (the shell path) the window
//   simply closes: the configs stay and the main UI is what the user gets.
// - "Start fresh" records the decision, closes, and opens the first-run wizard.  The earlier install's
//   files are never moved or deleted either way.
// - "Ask me later" hides the window for this page load; the decision stays pending and the window asks again
//   next time, so the gate never goes away unanswered.
//
// Contract: every string goes through tr(); the overlay reuses wizard.css's .wz-* classes and the app's
// .st-btn classes, with only this window's own layout rules injected here; every fetch is guarded - a server
// that does not answer never blocks the page (the window stays hidden, the wizard runs).

(() => {
  const V = (window.IcarusViews = window.IcarusViews || {});

  // ---- state: "unknown" until GET /first-choice answers
  let fetched = false;        // the fetch settled (whatever it said)
  let choice = null;          // the fetched state: {pending, decision, previous}
  let jobTimer = null;        // the adoption job's poll
  let busy = false;           // a button was clicked; the window is mid-decision

  const has = (o) => o != null && typeof o === "object" && !Array.isArray(o);
  const dataErr = (data, fallback = "") => {
    const e = data && data.error;
    if (typeof e === "string" && e) return e;
    if (has(e) && typeof e.message === "string" && e.message) return e.message;
    if (has(data) && typeof data.message === "string" && data.message) return data.message;
    return fallback;
  };
  async function api(path, opts) {
    const r = await fetch(path, opts);
    let data = null;
    try { data = await r.json(); } catch (e) { data = null; }
    if (!r.ok) { const err = new Error(dataErr(data, "HTTP " + r.status)); err.status = r.status; throw err; }
    return has(data) ? data : {};
  }
  async function post(path, body) {
    const data = await api(path, {method: "POST", headers: headers(true), body: JSON.stringify(body || {})});
    if (data && data.ok === false) throw new Error(dataErr(data, tr("first-choice.failed", "That did not work")));
    return data;
  }

  // the wizard waits for this window: while a decision is pending (or not yet known) its autoOpen stays out
  function blocksAutoOpen() {
    if (!fetched) return true;                       // not asked yet: let this window decide first
    return !!(choice && (choice.pending || choice.setup_required === false));
  }

  // ---- the overlay (wizard.css's .wz-* classes; only this window's layout is injected here)
  const CSS = `
#first-choice-root{position:fixed;inset:0;z-index:46;display:flex;align-items:center;justify-content:center;padding:var(--st-s-4,16px)}
#first-choice-root[hidden]{display:none}
#first-choice-root .fc-panel{width:min(560px,100%)}
#first-choice-root .fc-why{font-size:var(--st-fs-sm);color:var(--st-ink-muted);margin:0 0 var(--st-s-4,16px);line-height:1.5}
#first-choice-root .fc-where{font-weight:600;color:var(--st-ink)}
#first-choice-root .fc-buttons{display:flex;gap:var(--st-s-3,12px);flex-wrap:wrap;margin-top:var(--st-s-2,8px)}
#first-choice-root .fc-buttons .st-btn{flex:1 1 200px;height:44px;font-size:var(--st-fs-md);font-weight:600}
#first-choice-root .fc-later{display:block;margin:var(--st-s-3,12px) auto 0;background:none;border:none;color:var(--st-ink-muted);font-size:var(--st-fs-xs);cursor:pointer;text-decoration:underline}
#first-choice-root .fc-prog{margin-top:var(--st-s-4,16px)}
#first-choice-root .fc-prog__row{display:flex;align-items:center;gap:var(--st-s-3,12px);margin-bottom:var(--st-s-2,8px)}
#first-choice-root .fc-prog__text{flex:1;font-size:var(--st-fs-sm)}
#first-choice-root .fc-prog__bar{height:6px;border-radius:var(--st-r-pill);background:var(--st-surface-2);overflow:hidden;flex:1}
#first-choice-root .fc-prog__fill{height:100%;width:0%;background:var(--st-accent);border-radius:var(--st-r-pill);transition:width .3s var(--st-ease,ease)}
#first-choice-root .fc-log{max-height:160px;overflow-y:auto;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:var(--st-fs-xs);background:var(--st-surface-2);border:1px solid var(--st-line-soft);border-radius:var(--st-r-sm);padding:8px 10px;white-space:pre-wrap;word-break:break-all;color:var(--st-ink-soft);margin:var(--st-s-3,12px) 0 0}
#first-choice-root .fc-error{color:var(--st-danger-text,#C86A56);font-size:var(--st-fs-sm);margin-top:var(--st-s-3,12px)}
`;
  function injectCss() {
    if (document.getElementById("first-choice-css")) return;
    const st = document.createElement("style");
    st.id = "first-choice-css";
    st.textContent = CSS;
    (document.head || document.documentElement).appendChild(st);
  }

  function buildDom(root) {
    root.innerHTML = `
      <div class="wz-scrim"></div>
      <div class="wz-panel fc-panel" role="dialog" aria-modal="true" aria-labelledby="fc-title">
        <div class="wz-head">
          <div>
            <div class="wz-kicker">Icarus</div>
            <h1 class="wz-title" id="fc-title">${esc(tr("first-choice.title", "Existing configuration found"))}</h1>
          </div>
        </div>
        <div class="wz-body" id="fc-body"></div>
      </div>`;
  }

  // ---- the three views: the question, the adoption job's progress, and a failure
  function renderQuestion() {
    const prev = (choice && choice.previous) || {};
    const where = prev.path ? String(prev.path).replace(/[/\\]xestrata-[^/\\]*\.json$/, "") : "";
    const model = prev.model ? String(prev.model) : "";
    const why = prev.path
      ? tr("first-choice.previous",
          "This copy of Icarus has no configuration of its own, but an earlier install was found on this PC" +
          (where ? ` at {where}` : "") + (model ? ` (${model})` : "") +
          ". Use it and this copy is set up the same way - the model files are reused, nothing big is downloaded -" +
          " or start fresh and set this copy up new. Nothing is built or installed until you answer.",
          {where: where || tr("first-choice.here", "here"), model: model || tr("first-choice.it", "it")})
      : tr("first-choice.configs", "Configurations from an earlier install were found on this PC. Use them, or start fresh?");
    $("fc-body").innerHTML = `
      <p class="fc-why">${esc(why).replace(/\{where\}|{model}/g, "")}</p>
      <div class="fc-buttons">
        <button type="button" class="st-btn st-btn--primary" id="fc-existing">${esc(tr("first-choice.existing", "Use existing configuration"))}</button>
        <button type="button" class="st-btn st-btn--secondary" id="fc-fresh">${esc(tr("first-choice.fresh", "Start fresh"))}</button>
      </div>
      <button type="button" class="fc-later" id="fc-later">${esc(tr("first-choice.later", "Ask me later"))}</button>`;
    $("fc-existing").onclick = () => chooseExisting();
    $("fc-fresh").onclick = () => chooseFresh();
    $("fc-later").onclick = () => hide();
    const first = $("fc-existing");
    if (first) first.focus();
  }

  function renderProgress(text) {
    $("fc-body").innerHTML = `
      <p class="fc-why">${esc(text || tr("first-choice.setting", "Setting up this copy like the earlier install…"))}</p>
      <div class="fc-prog">
        <div class="fc-prog__row">
          <span class="fc-prog__text" id="fc-prog-text">${esc(tr("first-choice.building", "Working…"))}</span>
          <button type="button" class="st-btn st-btn--secondary" id="fc-cancel">${esc(tr("first-choice.cancel", "Cancel"))}</button>
        </div>
        <div class="fc-prog__bar"><div class="fc-prog__fill" id="fc-fill"></div></div>
        <pre class="fc-log" id="fc-log" hidden></pre>
      </div>`;
    $("fc-cancel").onclick = () => cancelJob();
  }

  function renderError(why) {
    $("fc-body").innerHTML = `
      <p class="fc-why">${esc(tr("first-choice.jobfailed", "The setup did not finish:"))}</p>
      <p class="fc-error">${esc(why || tr("first-choice.unknown", "unknown"))}</p>
      <div class="fc-buttons">
        <button type="button" class="st-btn st-btn--primary" id="fc-retry">${esc(tr("first-choice.retry", "Try again"))}</button>
        <button type="button" class="st-btn st-btn--secondary" id="fc-fresh2">${esc(tr("first-choice.fresh", "Start fresh"))}</button>
      </div>`;
    $("fc-retry").onclick = () => chooseExisting();
    $("fc-fresh2").onclick = () => chooseFresh();
  }

  function show() {
    const root = $("first-choice-root");
    if (root) root.hidden = false;
  }
  function hide() {
    stopPoll();
    const root = $("first-choice-root");
    if (root) root.hidden = true;
  }

  // ---- the two answers
  async function chooseExisting() {
    if (busy) return;
    busy = true;
    try {
      const r = await post("first-choice/choice", {choice: "existing"});
      if (r && r.job) {
        renderProgress();
        startPoll(r.job);
      } else if (r && r.job_error) {
        renderError(r.job_error);
      } else {
        hide();                                  // the shell path: the configs stay, the main UI is what was wanted
      }
    } catch (e) {
      renderError(e.message);
    } finally {
      busy = false;
    }
  }

  async function chooseFresh() {
    if (busy) return;
    busy = true;
    try {
      await post("first-choice/choice", {choice: "fresh"});
      hide();
      const w = V.wizard;
      if (w && typeof w.open === "function") w.open();   // the first-run wizard takes it from here
      else location.reload();
    } catch (e) {
      renderError(e.message);
    } finally {
      busy = false;
    }
  }

  // ---- the adoption job (the server runs setup.py as a build job; this window tails its log)
  function startPoll(jid) {
    stopPoll();
    jobTimer = setInterval(async () => {
      let j = null;
      try {
        j = await api("wizard/build/" + jid, {headers: headers()});
      } catch (e) {
        return;                                  // the job view is cheap; keep polling until the server says otherwise
      }
      const fill = $("fc-fill"), logEl = $("fc-log"), ptext = $("fc-prog-text");
      if (j.state === "building") {
        const p = typeof j.progress === "number" ? j.progress : null;
        if (fill) fill.style.width = p == null ? "0%" : Math.max(0, Math.min(100, p)) + "%";
        if (ptext) ptext.textContent = p == null
          ? tr("first-choice.building", "Working…")
          : tr("first-choice.building.pct", "Working… {p}%", {p: String(Math.round(p))});
        if (logEl && Array.isArray(j.lines) && j.lines.length) {
          logEl.hidden = false;
          logEl.textContent = j.lines.slice(-40).join("\n");
          logEl.scrollTop = logEl.scrollHeight;
        }
        return;
      }
      stopPoll();
      if (j.state === "done") {
        await loadAdoptedModel();
        hide();
      } else {
        renderError(j.error || j.message || tr("first-choice.unknown", "unknown"));
      }
    }, 1600);
  }
  function stopPoll() {
    if (jobTimer) { clearInterval(jobTimer); jobTimer = null; }
  }
  async function cancelJob() {
    try { await post("engine/build/cancel", {}); } catch (e) { /* the poll reports the job's end */ }
  }

  // best effort: find the adopted model in the registry and load it, so the page ends up running it
  async function loadAdoptedModel() {
    const prev = (choice && choice.previous) || {};
    const want = String(prev.model || "").toLowerCase();
    try {
      const r = await api("models/registry", {headers: headers()});
      const models = Array.isArray(r.models) ? r.models : [];
      const hit = models.find((m) => {
        if (!m) return false;
        const id = String(m.id || "").toLowerCase();
        const title = String(m.title || "").toLowerCase();
        return want && (id.includes(want) || title.includes(want));
      });
      if (hit && hit.id != null) await post("models/load", {id: hit.id});
    } catch (e) { /* the model stays in the table for the user to load */ }
  }

  async function init() {
    try {
      choice = await api("first-choice", {headers: headers()});
    } catch (e) {
      choice = null;                             // server not answering: stay out of the way
    }
    fetched = true;
    if (choice && choice.pending && $("first-choice-root")) {
      injectCss();
      buildDom($("first-choice-root"));
      renderQuestion();
      show();
    } else {
      // no window needed: hand the wizard its turn (its autoOpen waited for this fetch)
      const w = V.wizard;
      if (w && typeof w.refresh === "function") w.refresh();
    }
  }

  document.addEventListener("DOMContentLoaded", init);

  window.IcarusFirstChoice = V.firstChoice = {blocksAutoOpen, open: show, close: hide};
})();

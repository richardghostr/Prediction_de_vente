// Modèles : entraînement (lancement + suivi en direct), modèle en service,
// classement validation / test, erreur par horizon, analyse du test.
import { api } from "../api.js";
import { columns, lines } from "../charts.js";
import {
  $, $$, date, dateTime, duration, empty, esc, icon, num, pct, reliaBadge, spct, toast,
} from "../ui.js";

const NAMES = {
  naive: "Dernière valeur", seasonal_naive: "Même jour semaine précédente", weekday_mean: "Moyenne par jour de semaine",
  ets: "Lissage exponentiel (ETS)", lightgbm: "LightGBM", xgboost: "XGBoost",
};
const DAYS = ["Lun.", "Mar.", "Mer.", "Jeu.", "Ven.", "Sam.", "Dim."];
const label = (m) => NAMES[m] || m;
const relOf = (w) => (w == null ? "inconnue" : w < 0.15 ? "bonne" : w < 0.3 ? "moyenne" : "faible");

let tick = null;

export async function render(el, c, alive) {
  clearInterval(tick);
  const s = c.summary;
  if (s.error) throw new Error(s.error);
  if (!s.has_data) {
    el.innerHTML = `<div class="card">${empty({ ic: "models", title: "Pas encore de données", text: "Importez l'historique des ventes avant d'entraîner un modèle.",
      action: `<a class="btn primary" href="${c.href("data")}">${icon("upload")}Importer</a>` })}</div>`;
    return;
  }
  let perf = null;
  if (s.run) {
    el.innerHTML = `<div class="card" style="padding:18px"><div class="skel" style="height:160px"></div></div>`;
    perf = await api.performance(c.space, c.params.run).catch(() => null);
    if (!alive()) return;
  }
  const job = s.job && Object.keys(s.job).length ? s.job : null;
  const running = job && ["running", "queued"].includes(job.state);

  el.innerHTML = `
    <div class="page-head">
      <div><h1>Modèles</h1><p>Plusieurs méthodes sont comparées sur des semaines que le modèle n'a jamais vues ; la plus simple parmi les meilleures est retenue.</p></div>
      <div class="row wrap">
        ${perf && perf.runs.length > 1 ? `<select class="select" id="run-sel" aria-label="Entraînement affiché">${perf.runs.map((r) => `<option value="${esc(r)}" ${r === perf.run.id ? "selected" : ""}>Entraînement du ${esc(fmtRun(r))}</option>`).join("")}</select>` : ""}
        <button class="btn primary" id="train" ${running ? "disabled" : ""}>${icon(running ? "clock" : "play")}${running ? "Entraînement en cours" : s.run ? "Réentraîner" : "Lancer l'entraînement"}</button>
      </div>
    </div>
    <div id="job-card">${job ? jobCard(job) : ""}</div>
    ${perf ? perfBody(perf, s) : !running ? `<div class="card">${empty({ ic: "models", title: "Aucun modèle entraîné",
      text: `${num(s.n_series, 0)} séries prêtes du ${date(s.data_start)} au ${date(s.data_end)}. Selon le volume, l'entraînement prend de quelques minutes à plus d'une heure ; il tourne en tâche de fond.` })}</div>` : ""}`;

  $("#train", el).addEventListener("click", async (e) => {
    const b = e.currentTarget;
    b.disabled = true;
    try {
      await api.train(c.space);
      toast("Entraînement lancé", "Vous pouvez continuer à naviguer ; vous serez prévenu à la fin.");
      await c.reloadSummary();
      await c.refresh();
    } catch (err) { toast("Lancement impossible", err.message); b.disabled = false; }
  });
  $("#run-sel", el)?.addEventListener("change", (e) => c.go("models", { run: e.target.value }));

  if (running) {
    const upd = () => { const n = $("#job-elapsed", el); if (n) n.textContent = duration((Date.now() - new Date(job.started_at)) / 1000); };
    tick = setInterval(() => (document.body.contains(el) && $("#job-elapsed", el) ? upd() : clearInterval(tick)), 1000);
    const onJob = async () => {
      if (!document.body.contains(el)) return document.removeEventListener("job", onJob);
      try { const st = await api.job(c.space); $("#job-card", el).innerHTML = jobCard(st); upd(); } catch { /* */ }
    };
    document.addEventListener("job", onJob);
  }
  if (perf) wirePerf(el, c, perf);
}

const fmtRun = (r) => {
  const m = /^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})/.exec(r);
  return m ? `${m[3]}/${m[2]}/${m[1]} à ${m[4]}:${m[5]}` : r;
};

function jobCard(j) {
  const running = ["running", "queued"].includes(j.state);
  const steps = j.steps || [];
  const STATE = { running: ["accent", "clock", "En cours"], queued: ["accent", "clock", "En attente"], done: ["good", "good", "Terminé"],
    failed: ["critical", "critical", "Échec"], stale: ["critical", "critical", "Interrompu"] }[j.state] || ["info", "info", j.state];
  const m = /(\d+)\/(\d+)/.exec(j.step || "");
  const frac = m ? (+m[1] - 1) / +m[2] : null;
  return `<div class="card" style="margin-bottom:16px">
    <div class="card-head"><div><h2>${running ? "Entraînement en cours" : "Dernier entraînement"}</h2>
      <div class="sub">Démarré le ${dateTime(j.started_at)}${j.finished_at ? ` · durée ${duration((new Date(j.finished_at) - new Date(j.started_at)) / 1000)}` : ""}</div></div>
      <span class="badge ${STATE[0]}">${icon(STATE[1])}${STATE[2]}</span></div>
    <div class="card-body">
      ${running ? `<div class="row between small"><span class="strong">${esc(j.step || "démarrage")}</span><span class="muted">écoulé <b class="num" id="job-elapsed">${duration((Date.now() - new Date(j.started_at)) / 1000)}</b></span></div>
        <div class="progress ${frac == null ? "indet" : ""}" style="margin-top:8px"><span style="width:${frac == null ? 35 : Math.max(4, frac * 100)}%"></span></div>
        <p class="xs muted" style="margin-top:8px">Chaque modèle est rejoué semaine après semaine sur la période de validation, puis le retenu est évalué une seule fois sur le test et réentraîné sur tout l'historique.</p>` : ""}
      ${j.error ? `<div class="alert critical" style="margin-top:4px"><span class="ic">${icon("critical")}</span><div><div class="t">Erreur</div><div class="d mono">${esc(j.error)}</div></div></div>` : ""}
      ${steps.length ? `<details ${running ? "open" : ""} style="margin-top:12px"><summary class="small muted" style="cursor:pointer">Étapes (${steps.length})</summary>
        <table class="t" style="margin-top:6px"><tbody>${steps.map(([t, st], i) => {
          const next = steps[i + 1]?.[0] || j.finished_at || (running ? null : null);
          return `<tr><td class="xs muted nowrap num">${new Date(t).toLocaleTimeString("fr-FR")}</td><td class="small">${esc(st)}</td>
            <td class="r xs muted num">${next ? duration((new Date(next) - new Date(t)) / 1000) : running && i === steps.length - 1 ? "en cours" : ""}</td></tr>`;
        }).join("")}</tbody></table></details>` : ""}
      ${j.log_tail?.length && !running && j.state !== "done" ? `<pre class="log" style="margin-top:12px">${esc(j.log_tail.join("\n"))}</pre>` : ""}
    </div></div>`;
}

function perfBody(p, s) {
  const run = p.run, sel = p.selection;
  const selRow = p.leaderboard.find((r) => r.selected);
  const t = selRow?.test || {};
  const best = Math.max(...p.leaderboard.map((r) => r.validation?.WAPE || 0), 0.0001);
  const ta = p.test_analysis;
  const worst = ta ? ta.by_series.filter((r) => r.WAPE != null && r.volume > 0).sort((a, b) => b.WAPE - a.WAPE).slice(0, 10) : [];
  const fi = (p.model_params?.feature_importance || []).slice(0, 10);
  const fiMax = Math.max(...fi.map((x) => x[1]), 1e-9);
  return `
    <div class="grid g-main" style="margin-bottom:16px">
      <div class="card">
        <div class="card-head"><div><h2>Modèle en service : ${esc(label(run.selected))}</h2><div class="sub">Entraînement du ${fmtRun(run.id)} · horizon évalué ${run.horizon} jours · ${run.stage === "production" ? "réentraîné sur tout l'historique" : "candidat"}</div></div>
          ${reliaBadge(relOf(t.WAPE), "Fiabilité mesurée au test")}</div>
        <div class="card-body">
          <div class="kpis" style="grid-template-columns:repeat(auto-fit,minmax(140px,1fr));margin-bottom:12px">
            ${mini("Erreur au jour", pct(t.WAPE), "WAPE test")}${mini("Erreur à la semaine", pct(t.weekly_WAPE), "WAPE hebdo test")}
            ${mini("Biais", spct(t.bias_pct), t.bias_pct < -0.03 ? "sous-estime" : t.bias_pct > 0.03 ? "surestime" : "équilibré")}
            ${mini("vs méthode naïve", t.MASE == null ? "—" : num(t.MASE, 2), "MASE (< 1 = mieux)")}
          </div>
          <div class="alert info"><span class="ic">${icon("info")}</span><div><div class="t">Pourquoi ce modèle ?</div><div class="d">${esc(sel.reason)}</div></div></div>
          <dl class="dl" style="margin-top:14px">
            <dt>Apprentissage</dt><dd>${date(run.periods.train[0])} → ${date(run.periods.train[1])}</dd>
            <dt>Validation</dt><dd>${date(run.periods.validation[0])} → ${date(run.periods.validation[1])} · ${run.n_validation_origins} semaines rejouées</dd>
            <dt>Test</dt><dd>${date(run.periods.test[0])} → ${date(run.periods.test[1])} · ${run.n_test_origins} semaines rejouées</dd>
          </dl>
        </div>
      </div>
      <div class="card">
        <div class="card-head"><div><h2>Erreur selon l'horizon</h2><div class="sub">Plus on prévoit loin, plus l'erreur croît (WAPE)</div></div></div>
        <div class="card-body"><div id="hz-chart" class="chart short"></div>
          <div class="legend" style="margin-top:8px" id="hz-leg"></div></div>
      </div>
    </div>

    <div class="card" style="margin-bottom:16px">
      <div class="card-head"><div><h2>Comparaison des méthodes</h2><div class="sub">Classement sur la validation (sert au choix) · le test, jamais vu, confirme ensuite</div></div></div>
      <div class="card-body flush"><div class="table-wrap"><table class="t">
        <thead><tr><th>Méthode</th><th class="r">Erreur validation</th><th class="bar-cell"><span class="sr-only">Barre</span></th><th class="r">Erreur test</th>
          <th class="r">Erreur semaine (test)</th><th class="r">Biais (test)</th><th class="r">MASE (test)</th><th class="r">Durée</th><th></th></tr></thead>
        <tbody>${[...p.leaderboard].sort((a, b) => (a.validation?.WAPE ?? 9) - (b.validation?.WAPE ?? 9)).map((r) => `<tr class="${r.selected ? "sel" : ""}">
          <td><div class="strong">${esc(label(r.model))}</div><div class="xs muted mono">${esc(r.model)}</div></td>
          <td class="r strong">${pct(r.validation?.WAPE)}</td>
          <td class="bar-cell"><div class="minibar"><span style="width:${((r.validation?.WAPE || 0) / best) * 100}%;${r.selected ? "" : "opacity:.45"}"></span></div></td>
          <td class="r">${pct(r.test?.WAPE)}</td><td class="r">${pct(r.test?.weekly_WAPE)}</td><td class="r">${spct(r.test?.bias_pct)}</td>
          <td class="r">${r.test?.MASE == null ? "—" : num(r.test.MASE, 2)}</td><td class="r muted">${duration(r.seconds)}</td>
          <td>${r.selected ? `<span class="badge accent">${icon("check")}Retenu</span>` : r.model === sel.best_score_model ? `<span class="badge info">Meilleur score</span>` : ""}</td></tr>`).join("")}
        </tbody></table></div></div>
    </div>

    ${ta ? `<h2 style="margin:24px 0 12px">Où le modèle se trompe (période de test)</h2>
    <div class="grid g-2" style="margin-bottom:16px">
      <div class="card"><div class="card-head"><div><h2>Par jour de la semaine</h2><div class="sub">Erreur (WAPE)</div></div></div>
        <div class="card-body"><div id="wd-chart" class="chart short"></div></div></div>
      <div class="card"><div class="card-head"><div><h2>Par mois</h2><div class="sub">Erreur (WAPE)</div></div></div>
        <div class="card-body"><div id="mo-chart" class="chart short"></div></div></div>
    </div>
    <div class="grid g-2" style="margin-bottom:16px;align-items:start">
      <div class="card"><div class="card-head"><div><h2>Séries les moins bien prévues</h2><div class="sub">Cliquez pour ouvrir la série</div></div></div>
        <div class="card-body flush"><table class="t"><thead><tr><th>Série</th><th class="r">Volume test</th><th class="r">Erreur</th><th class="r">Biais</th><th>Fiabilité</th></tr></thead>
          <tbody>${worst.map((r) => `<tr class="click" data-series="${esc(r.series_key)}"><td class="strong">${esc(r.series_key)}</td><td class="r">${num(r.volume)}</td>
            <td class="r">${pct(r.WAPE)}</td><td class="r">${spct(r.bias_pct)}</td><td>${reliaBadge(relOf(r.WAPE))}</td></tr>`).join("")}</tbody></table></div></div>
      <div class="stack">
        ${ta.by_promo?.length > 1 ? `<div class="card"><div class="card-head"><div><h2>Promotion</h2><div class="sub">Jours avec et sans promotion</div></div></div>
          <div class="card-body flush"><table class="t"><thead><tr><th>Jours</th><th class="r">Volume</th><th class="r">Erreur</th><th class="r">Biais</th></tr></thead>
          <tbody>${ta.by_promo.map((r) => `<tr><td>${r.on_promo > 0 ? `En promotion${r.on_promo !== 1 ? ` (${num(r.on_promo)})` : ""}` : "Sans promotion"}</td><td class="r">${num(r.volume)}</td><td class="r">${pct(r.WAPE)}</td><td class="r">${spct(r.bias_pct)}</td></tr>`).join("")}</tbody></table></div></div>` : ""}
        ${fi.length ? `<div class="card"><div class="card-head"><div><h2>Ce qui pèse le plus</h2><div class="sub">Importance des variables · ${esc(label(run.selected))}</div></div></div>
          <div class="card-body flush"><table class="t"><tbody>${fi.map(([n, v]) => `<tr><td class="mono">${esc(n)}</td>
            <td class="bar-cell" style="width:55%"><div class="minibar"><span style="width:${(v / fiMax) * 100}%"></span></div></td></tr>`).join("")}</tbody></table></div></div>` : ""}
      </div>
    </div>` : ""}`;
}

const mini = (l, v, f) => `<div style="padding:10px 12px;border:1px solid var(--border);border-radius:var(--r)"><div class="xs muted strong">${l}</div>
  <div class="num" style="font-size:20px;font-weight:650;margin-top:2px">${v}</div><div class="xs muted">${f}</div></div>`;

function wirePerf(el, c, p) {
  const sel = p.run.selected;
  const ref = ["seasonal_naive", "naive", "weekday_mean"].find((m) => p.by_horizon[m] && m !== sel);
  const hs = (p.by_horizon[sel] || []).map((r) => r.h);
  const series = [{ name: `${label(sel)} · validation`, data: (p.by_horizon[sel] || []).map((r) => r.WAPE), slot: 0 }];
  if (p.test_analysis?.by_horizon) series.push({ name: `${label(sel)} · test`, data: p.test_analysis.by_horizon.map((r) => r.WAPE), slot: 1 });
  if (ref) series.push({ name: `${label(ref)} · validation`, data: p.by_horizon[ref].map((r) => r.WAPE), slot: 2 });
  lines($("#hz-chart", el), hs, series, { yFmt: (v) => pct(v, 0), valueFmt: (v) => pct(v), xFmt: (h) => `J+${h}` });
  $("#hz-leg", el).innerHTML = series.map((s) => `<span><i class="swatch" style="background:var(--series-${s.slot + 1})"></i>${esc(s.name)}</span>`).join("");

  const ta = p.test_analysis;
  if (ta) {
    const wd = [...ta.by_weekday].sort((a, b) => a.dayofweek - b.dayofweek);
    columns($("#wd-chart", el), wd.map((r) => DAYS[r.dayofweek]), wd.map((r) => r.WAPE), { yFmt: (v) => pct(v, 0), labelFmt: (v) => pct(v, 0), name: "Erreur" });
    const mo = ta.by_month;
    const MF = new Intl.DateTimeFormat("fr-FR", { month: "short", year: "numeric" });
    columns($("#mo-chart", el), mo.map((r) => MF.format(new Date(r.month + "-01T00:00:00"))), mo.map((r) => r.WAPE), { yFmt: (v) => pct(v, 0), labelFmt: (v) => pct(v, 0), name: "Erreur" });
  }
  $$("[data-series]", el).forEach((n) => n.addEventListener("click", () => {
    const [st, pr] = n.dataset.series.split(" / ");
    c.openSeries(st, pr);
  }));
}

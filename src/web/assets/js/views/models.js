// Modèles : entraînement (lancement + suivi en direct), modèle en service,
// classement validation / test, erreur par horizon, analyse du test.
import { api } from "../api.js";
import { trainWithConsent } from "./consent.js";
import { evalState } from "../fc_logic.js";
import { columns, lines, trackingChart } from "../charts.js";
import {
  $, $$, date, dateTime, dateWeek, duration, empty, errorCard, esc, icon, jobProgress, num, pct, plainStep, plural, profileBadge, reliaBadge, spct, toast, toastError,
} from "../ui.js";

const NAMES = {
  naive: "Dernière valeur", seasonal_naive: "Même jour semaine précédente", weekday_mean: "Moyenne par jour de semaine",
  ets: "Lissage exponentiel (ETS)", lightgbm: "LightGBM", xgboost: "XGBoost",
};
const DAYS = ["Lun.", "Mar.", "Mer.", "Jeu.", "Ven.", "Sam.", "Dim."];
const label = (m) => NAMES[m] || m;
const relOf = (w) => (w == null ? "inconnue" : w < 0.15 ? "bonne" : w < 0.3 ? "moyenne" : w < 1 ? "faible" : "insuffisante");

let tick = null;

export async function render(el, c, alive) {
  clearInterval(tick);
  const s = c.summary;
  if (s.error) throw new Error(s.error);
  if (!s.has_data) {
    el.innerHTML = `<div class="card">${empty({ ic: "models", title: "Pas encore de données", level: 1, text: "Importez l'historique des ventes avant d'entraîner un modèle.",
      action: c.can?.write ? `<a class="btn primary" href="${c.href("data")}">${icon("upload")}Importer</a>` : "" })}</div>`;   // M06-L10-D (UX-107)
    return;
  }
  // M06-L07 : deux destinations sur la même vue : « Fiabilité des modèles » (lecture) et « Préparer les prévisions »
  // (entraînement en un seul parcours, onglet `preparer`). Aucune route serveur ajoutée pour l'écriture.
  const prep = c.params.tab === "preparer";
  let perf = null, xp = null, ov = null, iss = null, perfErr = null;
  if (s.run) {
    el.innerHTML = `<div class="card" style="padding:18px"><div class="skel" style="height:160px"></div></div>`;
    [perf, xp, ov, iss] = await Promise.all([
      // M06-L10 (UX-112) : un modèle existe ; une lecture en échec est une erreur, jamais « Pas encore de prévisions »
      prep ? null : api.performance(c.space, c.params.run).catch((e) => { perfErr = e; return null; }),
      prep ? null : api.explain(c.space, c.params.run).catch(() => null),       // M04-L10 : fiche explicative (artefacts du run)
      api.forecastOverview(c.space, 7).catch(() => null),                        // état du modèle, horizons mesurés
      prep ? null : api.forecastIssued(c.space).catch(() => null)]);             // journal des prévisions émises
    if (!alive()) return;
  }
  const job = s.job && Object.keys(s.job).length ? s.job : null;
  const running = job && ["running", "queued", "claimed", "cancelling"].includes(job.state);

  const ex = c.expert;
  // rôle connu sans le droit d'entraîner : action non proposée (le serveur reste l'autorité, 403) ; rôle inconnu : inchangé
  const noTrain = !!c.can?.role && !c.can.train;
  const trainBtn = `<button class="btn primary" id="train" ${running || noTrain ? "disabled" : ""}>${icon(running ? "clock" : "play")}${running ? "Préparation en cours" : s.run ? "Mettre à jour les prévisions" : "Préparer les prévisions"}</button>`;
  if (prep) {
    el.innerHTML = `
    <div class="page-head">
      <div><h1>Préparer les prévisions</h1><p>Un seul parcours : vérifier les données, autoriser leur usage, lancer la préparation et suivre son avancement réel.</p></div>
      <div class="row wrap">${trainBtn}</div>
    </div>
    ${noTrain ? `<p class="banner accent small" role="note">${icon("info")}<span>Votre rôle permet de consulter cet espace, pas de lancer une préparation.</span></p>` : ""}
    <div id="job-card">${job ? jobCard(job, ex, c.space) : ""}</div>
    ${prepareBody(s, ov?.context, job)}`;
  } else {
    el.innerHTML = `
    <div class="page-head">
      <div><h1>${ex ? "Fiabilité des modèles" : "Fiabilité de vos prévisions"}</h1><p>${ex ? "Plusieurs méthodes sont comparées sur des semaines que le modèle n'a jamais vues ; la plus simple parmi les meilleures est retenue."
        : "Peut-on se fier aux prévisions ? Nous l'avons vérifié sur vos derniers mois de ventes, que les prévisions n'avaient jamais vus."}</p></div>
      <div class="row wrap">
        ${ex && perf && perf.runs.length > 1 ? `<select class="select" id="run-sel" aria-label="Entraînement affiché">${perf.runs.map((r) => `<option value="${esc(r)}" ${r === perf.run.id ? "selected" : ""}>Entraînement du ${esc(fmtRun(r))}</option>`).join("")}</select>` : ""}
        ${c.can?.train || running ? `<a class="btn" href="${c.href("models", { tab: "preparer" })}">${icon(running ? "clock" : "play")}${running ? "Préparation en cours" : "Préparer les prévisions"}</a>` : ""}
      </div>
    </div>
    <div id="job-card">${job && (ex || job.state !== "done") ? jobCard(job, ex, c.space) : ""}</div>
    ${ov ? horizonCard(ov.context, ex) : ""}
    ${s.run ? '<div id="track-card"></div>' : ""}
    ${iss ? issuedCard(iss, ex) : ""}
    ${xp ? explainCard(xp, ex) : ""}
    ${perf ? (ex ? perfBody(perf, s) + (xp ? explainExpert(xp) : "") : simpleBody(perf, s) + `<details class="card" id="tech" style="padding:14px 18px;margin-top:16px"><summary class="strong" style="cursor:pointer">Détails techniques
        <span class="muted small" style="font-weight:400">— méthodes comparées, métriques, analyse détaillée</span></summary><div id="tech-body" style="margin-top:16px"></div></details>`)
      : perfErr ? errorCard(perfErr, "lire la fiabilité du modèle")
      : !running ? `<div class="card">${empty({ ic: "models", title: "Pas encore de prévisions",
      text: `${num(s.n_series, 0)} produits prêts, du ${date(s.data_start)} au ${date(s.data_end)}.`,
      action: c.can?.train ? `<a class="btn primary" href="${c.href("models", { tab: "preparer" })}">${icon("play")}Préparer les prévisions</a>` : "" })}</div>` : ""}`;
  }

  $("#train", el)?.addEventListener("click", async (e) => {
    const b = e.currentTarget;
    b.disabled = true;
    try {
      if (!(await trainWithConsent(c))) { b.disabled = false; return; }
      toast("Préparation lancée", "Vous pouvez continuer à naviguer ; vous serez prévenu à la fin.");
      await c.reloadSummary();
      await c.refresh();
    } catch (err) { toastError(err, "lancer l'entraînement"); b.disabled = false; }
  });
  $("#run-sel", el)?.addEventListener("change", (e) => c.go("models", { run: e.target.value }));

  if (running) {
    const upd = () => { const n = $("#job-elapsed", el); if (n) { const start = Date.parse(job.started_at || ""); n.textContent = duration(Number.isFinite(start) ? (Date.now() - start) / 1000 : 0); } };
    tick = setInterval(() => (document.body.contains(el) && $("#job-elapsed", el) ? upd() : clearInterval(tick)), 1000);
    const onJob = async () => {
      if (!document.body.contains(el)) return document.removeEventListener("job", onJob);
      try { const st = await api.job(c.space); $("#job-card", el).innerHTML = jobCard(st, ex, c.space); upd(); } catch { /* */ }
    };
    // M06-L02 (UX-28) : écouteur et minuterie retirés au démontage de la vue (signal)
    document.addEventListener("job", onJob, c.signal ? { signal: c.signal } : undefined);
    c.signal?.addEventListener("abort", () => clearInterval(tick), { once: true });
  }
  if (s.run && !prep) loadTracking(el, c, ex);
  if (perf && ex) wirePerf(el, c, perf);
  if (perf && !ex) {
    wireSimple(el, c, perf);
    $("#tech", el).addEventListener("toggle", (e) => {
      if (!e.target.open || $("#tech-body", el).childElementCount) return;
      $("#tech-body", el).innerHTML = perfBody(perf, s) + (xp ? explainExpert(xp) : "");
      wirePerf($("#tech-body", el), c, perf);
    });
  }
}

// Séries où l'on se trompe du plus grand nombre d'unités (un produit vendu une seule fois au test
// a une erreur relative énorme mais ne pèse rien : le trier par WAPE n'apprend rien).
const worstSeries = (ta, n) => ta ? ta.by_series.filter((r) => r.WAPE != null && r.volume > 0)
  .sort((a, b) => b.MAE * b.n - a.MAE * a.n).slice(0, n) : [];

// ---------------------------------------------------------------- Suivi dans le temps
const TRACK = {
  stable: { cls: "good", icon: "good", label: "Stable" },
  watch: { cls: "warning", icon: "warning", label: "À surveiller" },
  degraded: { cls: "critical", icon: "critical", label: "Dégradée" },
};

/** Charge le suivi ; tant que le calcul tourne (arrière-plan), on réessaie toutes les 4 s. */
async function loadTracking(el, c, ex, tries = 0) {
  const box = $("#track-card", el);
  if (!box || !document.body.contains(el)) return;
  let tr;
  try { tr = await api.tracking(c.space); } catch { box.innerHTML = ""; return; }
  if (!document.body.contains(box)) return;
  box.innerHTML = trackingCard(tr, ex);
  if (tr.status === "computing" && tries < 90) setTimeout(() => loadTracking(el, c, ex, tries + 1), 4000);
  const ch = $("#track-chart", box);
  if (ch && tr.weeks?.length) trackingChart(ch, tr.weeks, tr.reference, { yFmt: (v) => pct(v, 0), name: ex ? "WAPE hebdo" : "Écart sur la semaine" });
}

/** Clôture M04 : une absence d'alerte ne garantit pas la stabilité ; on montre ce que la règle ne voit pas. */
function stableLimit(tr) {
  if (tr.bias_threshold == null) {
    return "Aucune alerte ne garantit pas la stabilité : avec moins de 4 semaines mesurées, une hausse ou une baisse durable ne peut pas encore être jugée.";
  }
  return `Aucune alerte ne garantit pas la stabilité : sur les 4 dernières semaines, un écart de moins de ${pct(tr.bias_threshold, 0)} entre vos ventes et nos prévisions reste dans les variations normales et n'est pas signalé. Avec de faibles volumes ou des ventes rares, cet écart toléré est plus grand : consultez le détail de vos produits importants.`;
}

function trackingCard(tr, ex) {
  const head = (sub, badge = "") => `<div class="card-head"><div><h2>Suivi depuis la mise en service</h2><div class="sub">${sub}</div></div>${badge}</div>`;
  if (tr.status === "none") {
    return `<div class="card" style="margin-bottom:16px">${head(tr.trained_through
      ? `Prévisions en service depuis vos ventes du ${date(tr.trained_through)}.` : "Aucun modèle en service.")}
      <div class="card-body"><p class="small muted">${tr.first_week_complete_on
        ? `Dès que vous importerez vos ventes jusqu'au ${date(tr.first_week_complete_on)} au moins, nous comparerons chaque semaine nos prévisions à vos ventes réelles, pour vérifier qu'elles restent aussi fiables qu'annoncé.`
        : "Le suivi commencera avec les premières ventes postérieures à la mise en service."}</p></div></div>`;
  }
  if (tr.status === "computing") {
    return `<div class="card" style="margin-bottom:16px">${head("Nouvelles ventes détectées")}
      <div class="card-body"><div class="row small"><span class="spinner"></span>Nous rejouons nos prévisions semaine par semaine sur vos ventes récentes…</div></div></div>`;
  }
  if (tr.status === "error" || tr.status === "unknown") {
    return `<div class="card" style="margin-bottom:16px">${head("Suivi indisponible")}
      <div class="card-body"><p class="small muted">${ex && tr.error ? esc(tr.error) : "Le suivi n'a pas pu être calculé. Mettre à jour les prévisions le relancera."}</p></div></div>`;
  }
  const st = TRACK[tr.status] || TRACK.stable;
  const w = tr.weeks, ref = tr.reference || {};
  const verdict = { stable: "Nos prévisions restent aussi fiables que lors de nos vérifications.",
    watch: "Un signal à surveiller : " + (tr.reasons || []).join(" ; ") + ".",
    degraded: "Nos prévisions se trompent nettement plus qu'annoncé : " + (tr.reasons || []).join(" ; ") + ". Mettez-les à jour." }[tr.status];
  const hasCov = ex && w.some((x) => x.stock_coverage != null);   // M05-L10 : quantile 90 % en mode expert seulement
  // M04-L13 (ML-50, ML-51) : semaine émise (journal, réels initiaux) ou rejouée ; mesures non évaluées motivées
  const src = tr.sources || {};
  const srcNote = (src.journal || src.rejeu)
    ? `${plural(src.journal || 0, "semaine comparée", "semaines comparées")} à la prévision réellement émise, ${plural(src.rejeu || 0, "reconstituée", "reconstituées")} par rejeu du modèle (aucune prévision conservée pour ces semaines).`
    : "";
  const unread = tr.journal_unreadable ? `${plural(tr.journal_unreadable, "prévision émise illisible", "prévisions émises illisibles")} : semaines correspondantes reconstituées par rejeu.` : "";
  const notes = [srcNote, unread, ...(tr.not_evaluated || [])].filter(Boolean);
  return `<div class="card" style="margin-bottom:16px">
    ${head(`${plural(w.length, "semaine", "semaines")} de ventes depuis le ${date(tr.trained_through)}, jamais vues par le modèle en service`,
      `<span class="badge ${st.cls}">${icon(st.icon)}${st.label}</span>`)}
    <div class="card-body">
      <p style="margin-bottom:12px">${esc(verdict)}${tr.status === "stable" && w.length >= tr.refresh_weeks ? " Une mise à jour intégrerait ces semaines récentes." : ""}</p>
      ${tr.status === "stable" ? `<p class="small muted" style="margin-bottom:12px" data-testid="track-limit">${esc(stableLimit(tr))}</p>` : ""}
      ${notes.length ? `<p class="small muted" style="margin-bottom:12px">${notes.map(esc).join("<br>")}</p>` : ""}
      <div id="track-chart" class="chart short"></div>
      <div class="legend" style="margin-top:8px">
        <span><i class="swatch" style="background:var(--series-1)"></i>${ex ? "WAPE hebdo de chaque semaine" : "Écart de chaque semaine"}</span>
        ${tr.reference ? `<span><i class="swatch band" style="background:var(--ink-3)"></i>Plage constatée lors de nos vérifications (${pct(ref.weekly_WAPE_min, 0)} à ${pct(ref.weekly_WAPE_max, 0)})</span>
        <span><i class="swatch" style="background:var(--ink-3)"></i>Moyenne vérifiée (${pct(ref.weekly_WAPE_mean, 0)})</span>` : ""}
      </div>
    </div>
    <div class="card-body flush"><div class="table-wrap"><table class="t"><caption class="sr-only">Suivi semaine par semaine : vendu, prévu et écart</caption>
      <thead><tr><th>Semaine</th><th>Prévision</th><th class="r">Vendu</th><th class="r">Prévu</th><th class="r">${ex ? "WAPE hebdo" : "Écart"}</th>${ex ? '<th class="r">WAPE jour</th><th class="r">Biais</th>' : ""}${hasCov ? `<th class="r">Couverture du quantile 90 % (7 j)</th>` : ""}</tr></thead>
      <tbody>${[...w].reverse().map((x) => `<tr><td class="nowrap">${dateWeek(x.start)} → ${dateWeek(x.end)}</td>
        <td class="small">${x.source === "journal" ? "émise" + (x.corrected_rows ? ` <span class="muted">(${plural(x.corrected_rows, "vente corrigée", "ventes corrigées")} depuis${ex && x.weekly_WAPE_corrected != null ? ` ; ${pct(x.weekly_WAPE_corrected, 0)} sur les ventes corrigées` : ""})</span>` : "") : (x.source === "rejeu" ? "rejouée" : "—")}</td>
        <td class="r num">${num(x.actual)}</td><td class="r num">${num(x.forecast)}</td>
        <td class="r num ${ref.weekly_WAPE_max != null && x.weekly_WAPE > ref.weekly_WAPE_max ? "strong" : ""}">${pct(x.weekly_WAPE, 0)}</td>
        ${ex ? `<td class="r num">${pct(x.WAPE, 0)}</td><td class="r num">${spct(x.bias_pct)}</td>` : ""}
        ${hasCov ? `<td class="r num">${x.stock_coverage == null ? "—" : `${pct(x.stock_coverage, 0)}`}</td>` : ""}</tr>`).join("")}</tbody>
    </table></div></div>
  </div>`;
}

/** Lecture simple : précision, comparaison à une méthode de bon sens, tendance, où l'on se trompe. */
function simpleBody(p, s) {
  const sel = p.leaderboard.find((r) => r.selected), t = sel?.test || {};
  const ref = p.leaderboard.find((r) => r.model === "seasonal_naive")?.test?.WAPE;
  const gain = ref && t.WAPE != null ? 1 - t.WAPE / ref : null;
  const per = p.run.periods.test;
  const mo = per ? Math.max(1, Math.round((new Date(per[1]) - new Date(per[0])) / (30.4 * 864e5))) : null;
  const ta = p.test_analysis;
  const worst = worstSeries(ta, 5);
  const b = t.bias_pct;
  const cov = ta?.quantile_coverage?.week?.["0.9"]?.coverage;
  const covN = ta?.quantile_coverage?.week?.["0.9"]?.n;
  const wp = ta?.without_plan;
  const noPlan = wp && wp.without_plan.weekly_WAPE > 1.1 * wp.with_plan.weekly_WAPE ? wp.without_plan.weekly_WAPE : null;
  const rel = relOf(t.WAPE);
  const verdict = { bonne: "Vous pouvez vous appuyer sur ces prévisions pour vos commandes.",
    moyenne: "Fiables pour piloter vos commandes à la semaine ; à prendre avec prudence au jour le jour.",
    faible: "À utiliser comme une tendance : gardez une marge de sécurité confortable.",
    insuffisante: "Au jour le jour, prévoir « aucune vente » ferait aussi bien : appuyez-vous sur les totaux de la semaine.", inconnue: "" }[rel];
  return `
    <div class="grid g-main" style="margin-bottom:16px;align-items:start">
      <div class="card"><div class="card-body" style="padding:24px">
        <div class="row between"><span class="small muted strong">Vérifié sur ${mo ? `${mo} mois` : "les derniers mois"} de ventes réelles${per ? ` (${date(per[0])} → ${date(per[1])})` : ""}</span>${reliaBadge(rel)}</div>
        <div style="font-size:34px;font-weight:700;letter-spacing:-.02em;margin-top:10px" class="num">± ${pct(t.weekly_WAPE, 0)}</div>
        <p style="font-size:15px;margin-top:4px">C'est l'écart moyen entre nos prévisions et vos ventes réelles <b>sur une semaine</b>.
          Jour par jour, l'écart est plus grand : <b>± ${pct(t.WAPE, 0)}</b>, car les ventes d'une journée varient davantage.</p>
        <p class="muted" style="margin-top:10px">${verdict}</p>
        ${noPlan != null ? `<div class="alert warning" style="margin-top:12px"><span class="ic">${icon("warning")}</span><div>
          <div class="t">Ces chiffres supposent vos promotions connues à l'avance</div>
          <div class="d">Sans votre plan des promotions, l'écart sur une semaine passe à ± ${pct(noPlan, 0)}. Déposez vos promotions à venir dans Données (« Promotions et prix à venir ») : les prévisions en tiendront compte.</div></div></div>` : ""}
        <div class="stack tight" style="margin-top:18px">
          ${gain != null ? `<div class="alert ${gain > 0 ? "good" : "warning"}"><span class="ic">${icon(gain > 0 ? "good" : "warning")}</span><div>
            <div class="t">${gain > 0 ? `${pct(gain, 0)} d'erreur en moins qu'une méthode « de bon sens »` : "Pas mieux qu'une méthode « de bon sens »"}</div>
            <div class="d">La méthode de bon sens consiste à reprendre les ventes du même jour de la semaine précédente.</div></div></div>` : ""}
          ${b != null ? `<div class="alert ${Math.abs(b) > 0.05 ? "warning" : "good"}"><span class="ic">${icon(Math.abs(b) > 0.05 ? "warning" : "good")}</span><div>
            <div class="t">${Math.abs(b) <= 0.03 ? "Ni trop hautes, ni trop basses en moyenne" : b < 0 ? `En moyenne ${pct(-b)} en dessous des ventes réelles` : `En moyenne ${pct(b)} au-dessus des ventes réelles`}</div>
            <div class="d">${Math.abs(b) <= 0.03 ? "Les erreurs se compensent : pas de correction à prévoir." : b < 0 ? "Nos prévisions ont été plutôt basses : tenez-en compte avant de décider de vos commandes." : "Nos prévisions ont été plutôt hautes : tenez-en compte avant de décider de vos commandes."}</div></div></div>` : ""}
          <!-- M05-L10 : la couverture du quantile 90 % des ventes sur 7 jours n'est affichée qu'en mode expert -->
        </div>
      </div></div>
      <div class="card"><div class="card-head"><div><h2>Selon le jour de la semaine</h2><div class="sub">Écart moyen jour par jour</div></div></div>
        <div class="card-body"><div id="s-wd" class="chart short"></div></div></div>
    </div>
    ${worst.length ? `<div class="card"><div class="card-head"><div><h2>Les produits les plus difficiles à prévoir</h2>
      <div class="sub">Ceux où nos prévisions se sont trompées du plus grand nombre d'unités : gardez une marge plus large sur ceux-là. Cliquez pour voir le détail.</div></div></div>
      <div class="card-body flush"><div class="table-wrap"><table class="t"><caption class="sr-only">Les produits les plus difficiles à prévoir</caption><thead><tr><th>Produit</th><th class="r">Écart habituel par jour</th><th>Fiabilité</th></tr></thead>
        <tbody>${worst.map((r) => `<tr class="click" data-series="${esc(r.series_key)}"><td class="strong">${esc(r.series_key)}</td><td class="r">± ${pct(r.WAPE, 0)}</td><td>${reliaBadge(relOf(r.WAPE))}</td></tr>`).join("")}</tbody></table></div></div></div>` : ""}
    <p class="xs muted" style="margin-top:12px">Prévisions établies le ${dateTime(p.run.created_at)} à partir de vos ventes jusqu'au ${date(s.run?.trained_through)}.</p>`;
}

function wireSimple(el, c, p) {
  const ta = p.test_analysis;
  if (ta) {
    const wd = [...ta.by_weekday].sort((a, b) => a.dayofweek - b.dayofweek);
    columns($("#s-wd", el), wd.map((r) => DAYS[r.dayofweek]), wd.map((r) => r.WAPE), { yFmt: (v) => pct(v, 0), labelFmt: (v) => `± ${pct(v, 0)}`, name: "Écart moyen",
      title: "Écart moyen des prévisions selon le jour de la semaine (période de test)", xName: "Jour" });
  }
  $$("[data-series]", el).forEach((n) => n.addEventListener("click", () => {
    const [st, pr] = n.dataset.series.split(" / ");
    c.openSeries(st, pr);
  }));
}

const fmtRun = (r) => {
  const m = /^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})/.exec(r);
  return m ? `${m[3]}/${m[2]}/${m[1]} à ${m[4]}:${m[5]}` : r;
};

function jobCard(j, ex = true, space = "") {
  const running = ["running", "queued", "claimed", "cancelling"].includes(j.state);
  const steps = j.steps || [];
  const STATE = {
    running: ["accent", "clock", "En cours"], queued: ["accent", "clock", "En attente"],
    claimed: ["accent", "clock", "Worker réservé"], cancelling: ["warning", "clock", "Annulation"],
    done: ["good", "good", "Terminée"], failed: ["critical", "critical", "Échec"],
    stale: ["critical", "critical", "Interrompue"], interrupted: ["critical", "critical", "Interrompue"],
    cancelled: ["warning", "info", "Annulée"],
  }[j.state] || ["info", "info", j.state];
  const p = jobProgress(j);
  const dateLabel = j.started_at ? `Démarrée le ${dateTime(j.started_at)}`
    : j.submitted_at ? `Demandée le ${dateTime(j.submitted_at)}` : "Date indisponible";
  const cancelLabel = j.state === "queued" ? "Annuler l’attente"
    : j.state === "claimed" ? "Annuler avant démarrage" : "Demander l’annulation";
  return `<div class="card" style="margin-bottom:16px">
    <div class="card-head"><div><h2>${running ? "Préparation des prévisions en cours" : "Dernière préparation des prévisions"}</h2>
      <div class="sub">${dateLabel}${j.started_at && j.finished_at ? ` · durée ${duration((new Date(j.finished_at) - new Date(j.started_at)) / 1000)}` : ""}</div></div>
      <span class="badge ${STATE[0]}">${icon(STATE[1])}${STATE[2]}</span></div>
    <div class="card-body">
      ${running ? `<div class="row between small"><span class="strong">${esc(plainStep(j.step))}</span><span class="muted">Depuis <b class="num" id="job-elapsed">${duration(p.elapsed)}</b></span></div>
        <p class="xs muted" style="margin-top:8px">Chaque méthode est rejouée semaine après semaine sur vos ventes passées ; la meilleure est vérifiée sur des mois jamais vus, puis mise en service.</p>
        ${j.cancelable ? `<button class="btn" style="margin-top:10px" data-cancel-training="${esc(space)}">${icon("x")}${cancelLabel}</button>` : ""}` : ""}
      ${j.error ? `<div class="alert critical" style="margin-top:4px"><span class="ic">${icon("critical")}</span><div><div class="t">Erreur</div><div class="d ${ex ? "mono" : ""}">${esc(ex ? j.error : "La préparation n'a pas pu aller au bout. Relancez-la ; si le problème se répète, passez en mode expert pour voir le détail.")}</div></div></div>` : ""}
      ${ex && steps.length ? `<details ${running ? "open" : ""} style="margin-top:12px"><summary class="small muted" style="cursor:pointer">Étapes (${steps.length})</summary>
        <table class="t" style="margin-top:6px"><caption class="sr-only">Étapes de la préparation</caption><thead><tr><th scope="col">Heure</th><th scope="col">Étape</th><th class="r" scope="col">Durée</th></tr></thead><tbody>${steps.map(([t, st], i) => {
          const next = steps[i + 1]?.[0] || j.finished_at;
          return `<tr><td class="xs muted nowrap num">${new Date(t).toLocaleTimeString("fr-FR")}</td><td class="small">${esc(st)}</td>
            <td class="r xs muted num">${next ? duration((new Date(next) - new Date(t)) / 1000) : running && i === steps.length - 1 ? "en cours" : ""}</td></tr>`;
        }).join("")}</tbody></table></details>` : ""}
      ${ex && j.log_tail?.length && !running && j.state !== "done" ? `<pre class="log" style="margin-top:12px">${esc(j.log_tail.join("\n"))}</pre>` : ""}
    </div></div>`;
}

function perfBody(p, s) {
  const run = p.run, sel = p.selection;
  const selRow = p.leaderboard.find((r) => r.selected);
  const t = selRow?.test || {};
  const km = sel.metric || "WAPE";      // critère de sélection : erreur à la semaine (ou au jour, anciens runs)
  const best = Math.max(...p.leaderboard.map((r) => r.validation?.[km] || 0), 0.0001);
  const ta = p.test_analysis;
  const worst = worstSeries(ta, 10);
  const fi = (p.model_params?.feature_importance || []).slice(0, 10);
  const fiMax = Math.max(...fi.map((x) => x[1]), 1e-9);
  return `
    <div class="grid g-main" style="margin-bottom:16px">
      <div class="card">
        <div class="card-head"><div><h2>Modèle en service : ${esc(label(run.selected))}</h2><div class="sub">Entraînement du ${fmtRun(run.id)} · horizon d'entraînement ${run.horizon} jours · ${run.stage === "production" ? "réentraîné sur tout l'historique" : "candidat"}</div></div>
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
      <div class="card-body flush"><div class="table-wrap"><table class="t"><caption class="sr-only">Comparaison des méthodes</caption>
        <thead><tr><th>Méthode</th><th class="r">${km === "weekly_WAPE" ? "Erreur semaine (validation)" : "Erreur validation"}</th><th class="bar-cell"><span class="sr-only">Barre</span></th><th class="r">Erreur test</th>
          <th class="r">Erreur semaine (test)</th><th class="r">Biais (test)</th><th class="r">MASE (test)</th><th class="r">Durée</th><th></th></tr></thead>
        <tbody>${[...p.leaderboard].sort((a, b) => (a.validation?.[km] ?? 9) - (b.validation?.[km] ?? 9)).map((r) => `<tr class="${r.selected ? "sel" : ""}">
          <td><div class="strong">${esc(label(r.model))}</div><div class="xs muted mono">${esc(r.model)}</div></td>
          <td class="r strong">${pct(r.validation?.[km])}</td>
          <td class="bar-cell">${r.validation?.[km] == null ? "" : `<div class="minibar"><span style="width:${(r.validation[km] / best) * 100}%;${r.selected ? "" : "opacity:.45"}"></span></div>`}</td>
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
      <div class="card"><div class="card-head"><div><h2>Séries les moins bien prévues</h2><div class="sub">Plus grande erreur en unités (MAE × jours) · cliquez pour ouvrir la série</div></div></div>
        <div class="card-body flush"><table class="t"><caption class="sr-only">Séries les moins bien prévues</caption><thead><tr><th>Série</th><th class="r">Volume test</th><th class="r">Erreur</th><th class="r">Biais</th><th>Fiabilité</th></tr></thead>
          <tbody>${worst.map((r) => `<tr class="click" data-series="${esc(r.series_key)}"><td class="strong">${esc(r.series_key)}</td><td class="r">${num(r.volume)}</td>
            <td class="r">${pct(r.WAPE)}</td><td class="r">${spct(r.bias_pct)}</td><td>${reliaBadge(relOf(r.WAPE))}</td></tr>`).join("")}</tbody></table></div></div>
      <div class="stack">
        ${ta.by_promo?.length > 1 ? `<div class="card"><div class="card-head"><div><h2>Promotion</h2><div class="sub">Jours avec et sans promotion</div></div></div>
          <div class="card-body flush"><table class="t"><caption class="sr-only">Erreur avec et sans promotion</caption><thead><tr><th>Jours</th><th class="r">Volume</th><th class="r">Erreur</th><th class="r">Biais</th></tr></thead>
          <tbody>${ta.by_promo.map((r) => `<tr><td>${r.on_promo > 0 ? `En promotion${r.on_promo !== 1 ? ` (${num(r.on_promo)})` : ""}` : "Sans promotion"}</td><td class="r">${num(r.volume)}</td><td class="r">${pct(r.WAPE)}</td><td class="r">${spct(r.bias_pct)}</td></tr>`).join("")}</tbody></table></div></div>` : ""}
        ${fi.length ? `<div class="card"><div class="card-head"><div><h2>Ce qui pèse le plus</h2><div class="sub">Importance des variables · ${esc(label(run.selected))} · association apprise, pas une cause</div></div></div>
          <div class="card-body flush"><table class="t"><caption class="sr-only">Importance des variables</caption><thead class="sr-only"><tr><th scope="col">Variable</th><th scope="col">Importance relative (100 = la plus forte)</th></tr></thead><tbody>${fi.map(([n, v]) => `<tr><td class="mono">${esc(n)}</td>
            <td class="bar-cell" style="width:55%"><div class="minibar" aria-hidden="true"><span style="width:${(v / fiMax) * 100}%"></span></div><span class="sr-only">${num((v / fiMax) * 100, 0)}</span></td></tr>`).join("")}</tbody></table></div></div>` : ""}
      </div>
    </div>
    ${quantileProfileCards(ta, p)}` : ""}`;
}

/** Expert : promesse des quantiles vérifiée au test, et erreur par profil de demande. */
function quantileProfileCards(ta, p) {
  const qc = ta.quantile_coverage;
  const prof = ta.by_profile || [];
  if (!qc && !prof.length) return "";
  const lv = qc ? Object.keys(qc.day || qc.week || {}).filter((k) => !isNaN(+k)) : [];
  const iv = qc?.day?.intervals;            // M04-L09 : intervalles centraux (part de y dans [bas, haut])
  return `<div class="grid g-2" style="margin-bottom:16px;align-items:start">
    ${qc ? `<div class="card"><div class="card-head"><div><h2>Quantiles : promesse tenue ?</h2>
      <div class="sub">${esc(p.quantiles?.method || "")} · étalonnés sur la validation, vérifiés ici sur le test. La couverture doit être proche du niveau.</div></div></div>
      <div class="card-body flush"><table class="t"><caption class="sr-only">Couverture des quantiles</caption><thead><tr><th>Niveau</th><th class="r">Couverture jour</th><th class="r">Couverture semaine</th></tr></thead>
      <tbody>${lv.map((a) => `<tr><td class="strong">${pct(+a, 1)}</td><td class="r">${qc.day?.[a] ? pct(qc.day[a].coverage) : "non étalonné"}</td><td class="r">${qc.week?.[a] ? pct(qc.week[a].coverage) : "non étalonné"}</td></tr>`).join("")}</tbody></table>
      ${iv ? `<table class="t"><caption class="sr-only">Couverture des intervalles centraux</caption><thead><tr><th>Intervalle central</th><th class="r">Couverture jour</th><th class="r">Largeur moyenne</th></tr></thead>
      <tbody>${["50", "80", "95"].map((k) => `<tr><td class="strong">${k} %</td><td class="r">${iv[k] ? pct(iv[k].coverage) : "non étalonné"}</td><td class="r">${iv[k] ? num(iv[k].width) : "—"}</td></tr>`).join("")}</tbody></table>
      <p class="xs muted" style="padding:8px 14px">Couverture empirique, mesurée sur le test : les résidus viennent du modèle appris avant le ré-entraînement final, aucune garantie théorique. Prévisions sans fourchette (abstention) : ${num(iv.abstentions || 0, 0)}.</p>` : ""}
      <p class="xs muted" style="padding:8px 14px">Beaucoup de jours sans vente font dépasser la couverture des petits niveaux : un quantile nul « couvre » une vente nulle.</p></div></div>` : "<div></div>"}
    ${prof.length ? `<div class="card"><div class="card-head"><div><h2>Par profil de demande</h2><div class="sub">Classement Syntetos-Boylan sur le train · erreur au test</div></div></div>
      <div class="card-body flush"><table class="t"><caption class="sr-only">Erreur par profil de demande</caption><thead><tr><th>Profil</th><th class="r">Séries</th><th class="r">Volume</th><th class="r">WAPE jour</th><th class="r">WAPE semaine</th><th class="r">Biais</th></tr></thead>
      <tbody>${[...prof].sort((a, b) => b.volume - a.volume).map((r) => `<tr><td>${profileBadge(r.profile, true)}</td><td class="r">${num(r.n_series, 0)}</td><td class="r">${num(r.volume)}</td>
        <td class="r">${pct(r.WAPE)}</td><td class="r">${pct(r.weekly_WAPE)}</td><td class="r">${spct(r.bias_pct)}</td></tr>`).join("")}</tbody></table></div></div>` : ""}
  </div>`;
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
  lines($("#hz-chart", el), hs, series, { yFmt: (v) => pct(v, 0), valueFmt: (v) => pct(v), xFmt: (h) => `J+${h}`,
    title: "Erreur (WAPE) selon l'horizon de prévision", xName: "Horizon" });
  $("#hz-leg", el).innerHTML = series.map((s) => `<span><i class="swatch" style="background:var(--series-${s.slot + 1})"></i>${esc(s.name)}</span>`).join("");

  const ta = p.test_analysis;
  if (ta) {
    const wd = [...ta.by_weekday].sort((a, b) => a.dayofweek - b.dayofweek);
    columns($("#wd-chart", el), wd.map((r) => DAYS[r.dayofweek]), wd.map((r) => r.WAPE), { yFmt: (v) => pct(v, 0), labelFmt: (v) => pct(v, 0), name: "Erreur",
      title: "Erreur (WAPE) par jour de la semaine, période de test", xName: "Jour" });
    const mo = ta.by_month;
    const MF = new Intl.DateTimeFormat("fr-FR", { month: "short", year: "numeric" });
    columns($("#mo-chart", el), mo.map((r) => MF.format(new Date(r.month + "-01T00:00:00"))), mo.map((r) => r.WAPE), { yFmt: (v) => pct(v, 0), labelFmt: (v) => pct(v, 0), name: "Erreur",
      title: "Erreur (WAPE) par mois, période de test", xName: "Mois" });
  }
  $$("[data-series]", el).forEach((n) => n.addEventListener("click", () => {
    const [st, pr] = n.dataset.series.split(" / ");
    c.openSeries(st, pr);
  }));
}

// ---------------------------------------------------------------- M04-L10 : fiche explicative
// Tout vient de GET /explain (artefacts du run, rien n'est recalculé ici) ; une pièce absente est affichée
// avec son motif, jamais remplacée par une valeur.
const ALIGN = {
  aligne: ["good", "good", "Appris sur les données actuelles"],
  desaligne: ["warning", "warning", "Données plus récentes que le modèle"],
  non_versionne: ["info", "info", "Version des données non suivie"],
  inconnu: ["critical", "critical", "Alignement non vérifiable"],
};
const METH = { m04: ["good", "Méthode actuelle"], partielle: ["warning", "Méthode partielle"], ancienne: ["warning", "Ancienne méthode"] };

function explainCard(x, ex) {
  const a = ALIGN[x.alignment.status] || ALIGN.inconnu;
  const m = METH[x.methodology.status] || METH.ancienne;
  const items = ex ? x.business.filter((b) => b.level === "warning") : x.business;
  if (ex && !items.length) return "";
  return `<div class="card" id="explain-card" style="margin-bottom:16px">
    <div class="card-head"><div><h2>${ex ? "Points d'attention sur ce modèle" : "Comprendre ces prévisions"}</h2>
      <div class="sub">${x.run.is_active ? "Modèle en service" : "Entraînement consulté (pas en service)"} · ${esc(label(x.selection.selected))}</div></div>
      <div class="row wrap" style="gap:6px"><span class="badge ${a[0]}" data-alignment="${esc(x.alignment.status)}">${icon(a[1])}${a[2]}</span>
        <span class="badge ${m[0]}" data-methodology="${esc(x.methodology.status)}">${m[1]}</span></div></div>
    <div class="card-body"><div class="alerts">${items.map((b) => `<div class="alert ${b.level === "warning" ? "warning" : "info"}" data-explain="${esc(b.id)}">
      <span class="ic">${icon(b.level === "warning" ? "warning" : "info")}</span><div><div class="t">${esc(b.title)}</div><div class="d">${esc(b.text)}</div></div></div>`).join("")}</div></div>
  </div>`;
}

const na = (v, f = (z) => z) => (v == null ? "—" : f(v));
const yesno = (v) => (v == null ? "—" : v ? "oui" : "non");

function explainExpert(x) {
  const r = x.run, al = x.alignment, tg = x.target, d = x.data, iv = x.intervals, pr = x.promotions, fb = x.fallbacks.validation;
  const day = iv.day || {}, week = iv.week || {};
  const lvRows = (t) => Object.entries(t?.motifs || {}).map(([k, v]) => `<li><span class="mono">${esc(k)}</span> : ${esc(v)}</li>`).join("");
  const proto = x.protocol || {};
  return `<h2 style="margin:24px 0 12px">Fiche du modèle (lecture experte)</h2>
  <div class="grid g-2" style="margin-bottom:16px;align-items:start" id="explain-expert">
    <div class="card"><div class="card-head"><div><h2>Identité et données</h2><div class="sub">Sources : ${x.sources.map(esc).join(", ")}</div></div></div>
      <div class="card-body"><dl class="dl">
        <dt>Entraînement</dt><dd class="mono">${esc(r.id)} · ${esc(r.stage || "—")}</dd>
        <dt>En service</dt><dd>${yesno(r.is_active)}${r.active_id && !r.is_active ? ` (en service : <span class="mono">${esc(r.active_id)}</span>)` : ""}${r.newer_not_active ? ` · plus récent non mis en service : <span class="mono">${esc(r.newer_not_active.id)}</span> (${esc(r.newer_not_active.stage || "—")})` : ""}</dd>
        <dt>Version des données</dt><dd><span class="mono">${esc(al.run_version || "—")}</span> · actuelle <span class="mono">${esc(al.current_version || "—")}</span> · <b>${esc(al.status)}</b>${al.motif ? ` — ${esc(al.motif)}` : ""}</dd>
        <dt>Appris jusqu'au</dt><dd>${al.trained_through ? date(al.trained_through) : "—"} · ventes publiées jusqu'au ${al.data_end ? date(al.data_end) : "—"}</dd>
        <dt>Méthodologie</dt><dd>${esc(x.methodology.label)}${x.methodology.missing.length ? `<ul class="xs">${x.methodology.missing.map((mm) => `<li>${esc(mm.motif)}</li>`).join("")}</ul>` : ""}</dd>
        <dt>Cible</dt><dd>${esc(tg.column || "—")} · ${esc(tg.meaning || tg.motif || "—")}</dd>
        <dt>Lignes</dt><dd>${na(tg.rows, num)} lignes train + validation ; exclues de l'évaluation : ${tg.eval_excluded ? esc(JSON.stringify(tg.eval_excluded)) : "—"}</dd>
        <dt>Unités</dt><dd>${esc(x.units.status)}${x.units.units?.length ? ` (${x.units.units.map(esc).join(", ")})` : ""}${x.units.currencies?.length ? ` · devises ${x.units.currencies.map(esc).join(", ")}` : ""}${x.units.motif ? ` — ${esc(x.units.motif)}` : ""}</dd>
        <dt>Séries</dt><dd>${num(d.n_series, 0)} · exclues : ${d.excluded_series.length ? d.excluded_series.map(esc).join(", ") : "aucune"}${d.corrupted?.length ? ` · suspectes : ${d.corrupted.map(esc).join(", ")}` : ""}${d.inactive?.length ? ` · inactives : ${d.inactive.map(esc).join(", ")}` : ""}</dd>
        <dt>Protocole</dt><dd>${proto.selection_origins ? `${plural(proto.selection_origins.length, "origine", "origines")} de sélection, ${num((proto.calibration_origins || []).length, 0)} d'étalonnage, ${plural((proto.purged_origins || []).length, "purgée", "purgées")} · scénario ${esc(proto.information_scenario || "—")}` : "non enregistré (run ancien)"}</dd>
      </dl></div></div>
    <div class="stack">
      <div class="card"><div class="card-head"><div><h2>Horizons</h2><div class="sub">Qualification mesurée sur la validation (L08)</div></div></div>
        <div class="card-body flush">${x.horizons.items.length ? `<table class="t"><caption class="sr-only">Qualification des horizons</caption><thead><tr><th>Horizon</th><th>Statut</th><th class="r">WAPE hebdo</th><th class="r">Abstentions</th></tr></thead>
          <tbody>${x.horizons.items.map((h) => `<tr data-horizon="${h.horizon}"><td>${h.horizon} j</td><td>${esc(h.status)}${h.status !== "évalué" ? `<div class="xs muted">${esc(h.motif || h.bands.filter((b) => b.motif).map((b) => `${b.band} : ${b.motif}`).join(" ; "))}</div>` : ""}</td>
            <td class="r">${pct(h.weekly_WAPE)}</td><td class="r">${na(h.abstentions, (v) => num(v, 0))}</td></tr>`).join("")}</tbody></table>`
          : `<p class="small muted" style="padding:12px 14px">${esc(x.horizons.motif)}</p>`}</div></div>
      <div class="card"><div class="card-head"><div><h2>Intervalles</h2><div class="sub">${esc(iv.method || "—")}</div></div></div>
        <div class="card-body"><p class="small">${iv.motif ? esc(iv.motif) : `Jour : ${esc(day.status || "—")} (${na(day.n, (v) => num(v, 0))} lignes, ${na(day.origins, (v) => num(v, 0))} origines) · semaine : ${esc(week.status || "—")}`}</p>
          ${lvRows(day) ? `<details style="margin-top:6px"><summary class="xs muted" style="cursor:pointer">Niveaux non étalonnés au jour</summary><ul class="xs">${lvRows(day)}</ul></details>` : ""}
          ${iv.criterion_95 ? `<p class="xs muted" style="margin-top:6px">Critère 95 % : ${esc(iv.criterion_95)}. ${esc(iv.note)}.</p>` : ""}</div></div>
      <div class="card"><div class="card-head"><div><h2>Replis, abstentions, promotions</h2></div></div>
        <div class="card-body"><dl class="dl">
          <dt>Validation</dt><dd>${na(fb.rows_with_truth, (v) => num(v, 0))} lignes · ${na(fb.abstentions, (v) => plural(v, "abstention", "abstentions"))}${fb.methods?.length ? ` · ${fb.methods.map((mm) => `${esc(mm.label)} : ${num(mm.rows, 0)}`).join(" ; ")}` : ""}</dd>
          <dt>Promotions</dt><dd>${esc({ utilisees: "utilisées par le modèle", ignorees: "ignorées par le modèle", inconnu: "usage inconnu" }[pr.status] || pr.status)}${pr.motif ? ` — ${esc(pr.motif)}` : ""}</dd>
          <dt>Scénario</dt><dd>${esc(pr.scenario || "—")}</dd>
        </dl><p class="xs muted" style="margin-top:6px">${esc(pr.note)}</p>
        ${x.features.causality_note ? `<p class="xs muted" style="margin-top:6px">${esc(x.features.causality_note)}</p>` : ""}</div></div>
    </div>
  </div>`;
}


// ---------------------------------------------------------------- M06-L07 : préparation et fiabilité
const MODEL_TEXT = {
  none: ["info", "Aucun modèle", "Aucune prévision n'a encore été préparée pour cet espace."],
  active: ["good", "Modèle actif", "Les prévisions affichées viennent de ce modèle."],
  newer: ["info", "Entraînement plus récent non activé", "Un entraînement plus récent existe ; les prévisions affichées viennent du modèle actif."],
  inactive: ["warning", "Modèle non activé", "Le dernier entraînement n'est pas en service (vérification non concluante ou interrompue)."],
};

/** Corps de « Préparer les prévisions » : état du modèle, données, étapes réelles (aucun pourcentage inventé). */
function prepareBody(s, cx, job) {
  const m = cx?.model;
  const st = !s.run ? "none" : m && !m.active ? "inactive" : m?.latest_differs ? "newer" : "active";
  const [tone, title, text] = s.model_error ? ["warning", "Modèle illisible", s.model_error] : MODEL_TEXT[st];
  const ds = cx?.dataset || {};
  const steps = [
    ["Données", `${plural(s.n_series, "série", "séries")}, ventes du ${date(s.data_start)} au ${date(s.data_end)}.`],
    ["Autorisation", "L'usage de la version importée pour l'entraînement doit être autorisé ; la demande s'affiche au lancement si elle manque."],
    ["File d'attente", "La préparation attend son tour : une seule à la fois par espace ; vous pouvez naviguer pendant ce temps."],
    ["Comparaison", "Plusieurs méthodes sont rejouées semaine après semaine sur vos ventes passées."],
    ["Vérification", "La méthode retenue est vérifiée sur des mois jamais vus ; si la vérification échoue, le modèle actif reste en service."],
    ["Mise en service", "Les nouvelles prévisions remplacent les précédentes ; les prévisions déjà émises restent dans le journal, jamais réécrites."],
  ];
  return `<div class="grid g-main" style="align-items:start;margin-bottom:16px">
    <div class="card"><div class="card-head"><div><h2>État du modèle</h2></div><span class="badge ${tone}">${esc(title)}</span></div>
      <div class="card-body"><p>${esc(text)}</p>
        ${m ? `<dl class="sa-defs small" style="margin-top:10px"><dt>Modèle</dt><dd>${esc(m.label || m.selected || "—")}${m.created_at ? `, entraîné le ${esc(dateTime(m.created_at))}` : ""}</dd>
          <dt>Ventes apprises jusqu'au</dt><dd>${esc(date(m.trained_through))}</dd><dt>Horizon d'entraînement</dt><dd>${m.evaluated_horizon} jours</dd></dl>` : ""}
        ${ds.aligned === false ? `<div class="alert warning" style="margin-top:12px"><span class="ic">${icon("warning")}</span><div><div class="t">Données plus récentes que le modèle</div>
          <div class="d">Le modèle a appris une version antérieure de vos données. Une mise à jour l'entraînera sur la version actuelle ; rien n'est relancé automatiquement.</div></div></div>` : ""}
        ${job?.state === "failed" || job?.state === "stale" || job?.state === "interrupted" ? `<p class="small" style="margin-top:12px">La dernière préparation n'a pas abouti ; le modèle actif ${s.run ? "reste en service" : "n'existe pas encore"}. Relancez-la quand vous le souhaitez.</p>` : ""}
      </div></div>
    <div class="card"><div class="card-head"><div><h2>Ce qui se passe</h2><div class="sub">L'étape en cours s'affiche telle qu'annoncée par le serveur ; aucune durée ni pourcentage n'est estimé.</div></div></div>
      <div class="card-body"><ol class="prep-steps">${steps.map(([t, d]) => `<li><b>${esc(t)}</b><span class="small muted">${esc(d)}</span></li>`).join("")}</ol></div></div>
  </div>`;
}

const HZ_TONE = { "évalué": "good", "non évalué": "warning", "non servi": "" };
const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : "");
/** Horizons : statut MESURÉ lu dans le run, jamais étendu d'un horizon à un autre. */
function horizonCard(cx, ex) {
  const hs = cx?.horizons || [];
  if (!hs.length) return "";
  return `<div class="card" style="margin-bottom:16px"><div class="card-head"><div><h2>Horizons mesurés</h2>
      <div class="sub">L'erreur d'un horizon n'est connue que s'il a été évalué ; un horizon court bien mesuré ne dit rien d'un horizon plus long.${hs[0]?.training_horizon ? ` Le modèle a été entraîné pour prévoir ${hs[0].training_horizon} jours : c'est son horizon d'entraînement, pas une garantie que l'erreur y soit mesurée.` : ""}</div></div></div>
    <div class="card-body flush"><div class="table-wrap"><table class="t"><caption class="sr-only">Statut d'évaluation de chaque horizon proposé</caption>
      <thead><tr><th scope="col">Horizon</th><th scope="col">Statut</th><th scope="col">Motif</th></tr></thead>
      <tbody>${hs.map((h) => { const ev = evalState(h.status, h.kind); return `<tr data-kind="${esc(h.kind || "")}"><th scope="row">${h.days} jours</th><td><span class="badge ${HZ_TONE[h.status] ?? ev.tone}">${esc(ev.label)}</span></td>
        <td class="small muted">${esc(cap(ex && h.motif ? h.motif : (h.plain || h.motif || (h.status === "évalué" ? "mesuré en validation" : ""))))}</td></tr>`; }).join("")}</tbody></table></div></div></div>`;
}

/** Journal des prévisions RÉELLEMENT émises (métadonnées ; comparaison aux ventes dans le suivi). */
function issuedCard(iss, ex) {
  const n = iss.total || 0;
  return `<div class="card" style="margin-bottom:16px"><div class="card-head"><div><h2>Prévisions émises</h2>
      <div class="sub">${n ? `${plural(n, "prévision conservée telle qu'émise", "prévisions conservées telles qu'émises")} pour le modèle actif ; ${n > 1 ? "elles ne sont jamais remplacées" : "elle n'est jamais remplacée"} par un nouveau calcul.` : "Aucune prévision émise conservée pour le modèle actif."}${iss.unreadable ? ` ${plural(iss.unreadable, "illisible", "illisibles")}.` : ""}</div></div></div>
    ${n ? `<div class="card-body flush"><div class="table-wrap" style="max-height:260px"><table class="t"><caption class="sr-only">Dernières prévisions émises</caption>
      <thead><tr><th scope="col">Émise le</th><th scope="col">Depuis les ventes du</th><th scope="col" class="r">Horizon</th>${ex ? '<th scope="col">Scénario</th><th scope="col">Version des données</th>' : ""}</tr></thead>
      <tbody>${iss.issues.slice(0, ex ? 20 : 8).map((i) => `<tr><td class="nowrap">${esc(dateTime(i.issued_at))}</td><td>${esc(date(i.origin))}</td><td class="r num">${esc(i.horizon)} j</td>
        ${ex ? `<td class="small">${esc(i.scenario || "—")}</td><td class="small mono">${esc(String(i.dataset_version_id || "—").slice(0, 12))}</td>` : ""}</tr>`).join("")}</tbody></table></div></div>` : ""}</div>`;
}

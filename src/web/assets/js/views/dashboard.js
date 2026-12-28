// Tableau de bord : la semaine à venir en un coup d'œil.
import { api } from "../api.js";
import { trainWithConsent } from "./consent.js";
import { compareBars, forecastChart } from "../charts.js";
import {
  $, $$, alertItem, exportButton, clock, date, dateWeek, delta, duration, empty, esc, icon, jobProgress, money, num, pct, plainStep, plural,
  PROFILE, profileBadge, reliaBadge, skeleton, spct, toast, toastError,
} from "../ui.js";
import { formatNumber, formatQty, unitKey, unitLabel } from "../format.js";
import { totalBandInfo } from "../bands.js";
import { describeJobError } from "../errors.js";

export async function render(el, c, alive) {
  const s = c.summary;
  if (s.error) throw new Error(s.error);
  if (!s.has_data) return onboarding(el, c, "data");
  if (!s.run) return onboarding(el, c, "train");

  el.innerHTML = skeleton(2);
  const d = await api.dashboard(c.space, c.horizon);
  if (!alive()) return;
  const k = d.kpi, run = s.run, t = run.test || {};
  const rel = t.WAPE == null ? "inconnue" : t.WAPE < 0.15 ? "bonne" : t.WAPE < 0.3 ? "moyenne" : t.WAPE < 1 ? "faible" : "insuffisante";
  const beyond = k.horizon > (d.total.evaluated_horizon || run.horizon);
  const tb = totalBandInfo(d.total);
  const fc = d.total.forecast.map(([date, y, lo, hi]) => ({ date, y, lo, hi }));
  // historique affiché proportionné à l'horizon pour que la prévision reste lisible
  const hist = d.total.history.map(([date, y]) => ({ date, y })).slice(-Math.max(28, k.horizon * 3));

  el.innerHTML = `
    <div class="page-head">
      <div><h1>Du ${dateWeek(k.start)} au ${dateWeek(k.end)}</h1>
        <p>${c.expert ? `Prévision sur ${k.horizon} jours pour ${num(s.n_series, 0)} couples magasin × produit · modèle <b>${esc(run.selected)}</b> entraîné jusqu'au ${date(run.trained_through)}`
          : `Ventes attendues sur les ${k.horizon} prochains jours${s.stats?.n_stores > 1 ? `, pour ${num(s.stats.n_products, 0)} produits dans ${num(s.stats.n_stores, 0)} magasins` : `, pour ${num(s.n_series, 0)} produits`} · d'après vos ventes jusqu'au ${date(run.trained_through || hist.at(-1)?.date)}`}</p></div>
      <div class="row wrap">
        ${exportButton(c, api.csvUrl(c.space, c.horizon), `previsions-${c.space}.csv`)}
        <a class="btn primary" href="${c.href("forecasts")}">${icon("table")}Toutes les prévisions</a>
      </div>
    </div>
    ${beyond ? `<div class="banner warning">${icon("warning", "lg")}<div><b>Horizon de ${k.horizon} jours : non évalué au-delà de ${d.total.evaluated_horizon || run.horizon} jours.</b>
      <div class="small">Le modèle a été évalué sur ${d.total.evaluated_horizon || run.horizon} jours ; au-delà, la prévision est indicative et son erreur n'a pas été mesurée.</div></div></div>` : ""}

    <div class="kpis">
      <div class="card kpi"><div class="label">${icon("box")}Ventes prévues</div>
        ${k.units_by_unit ? `<div class="value num" style="font-size:18px">${Object.entries(k.units_by_unit).map(([u, v]) => `${num(v.forecast)}<span class="unit">${esc(unitLabel(u, v.forecast))}</span>`).join(" · ")}</div>
        <div class="foot"><span>${esc(k.units_motif || "plusieurs unités : un total par unité, jamais additionnés")}</span></div>` : `
        <div class="value num">${num(k.units)}<span class="unit">${esc(unitLabel((k.units_info?.status === "unique" && k.units_info.units?.[0]) || "unité", k.units))}</span></div>
        <div class="foot">${delta(k.units_prev ? (k.units - k.units_prev) / k.units_prev : null)}<span>vs ${k.horizon} derniers jours (${num(k.units_prev)})</span></div>`}</div>
      <div class="card kpi"><div class="label">${icon("coins")}Chiffre d'affaires prévu</div>
        <div class="value num">${k.revenue == null ? (k.revenue_by_currency ? `<span style="font-size:18px">${Object.entries(k.revenue_by_currency).map(([cur, v]) => `${v == null ? "—" : num(v)} ${esc(cur)}`).join(" · ")}</span>` : "—") : money(k.revenue, k.revenue > 1e6, k.revenue_currency)}</div>
        <div class="foot">${k.revenue_motif ? `<span>${esc(k.revenue_motif)}</span>` : k.revenue == null ? (k.revenue_rows_without_price ? `<span>partiel : prix inconnu pour ${num(k.revenue_rows_without_price, 0)} jour(s)-série${k.revenue_known == null ? "" : ` (${money(k.revenue_known, false, k.revenue_currency)} connus)`}</span>` : "<span>prix absents des données</span>") : `${delta(k.revenue_prev ? (k.revenue - k.revenue_prev) / k.revenue_prev : null)}<span>vs ${k.horizon} derniers jours</span>${k.revenue_currency_motif ? `<span title="${esc(k.revenue_currency_motif)}"> · devise non précisée</span>` : ""}`}</div></div>
      <div class="card kpi"><div class="label">${icon("calendar")}Même période l'an dernier</div>
        <div class="value num">${k.units_ly == null ? "—" : num(k.units_ly)}${k.units_ly == null ? "" : `<span class="unit">${esc(unitLabel((k.units_info?.status === "unique" && k.units_info.units?.[0]) || "unité", k.units_ly))}</span>`}</div>
        <div class="foot">${k.units_by_unit ? "<span>plusieurs unités : pas de total commun</span>" : k.units_ly == null ? "<span>historique inférieur à un an</span>" : `${delta((k.units - k.units_ly) / k.units_ly)}<span>prévu vs an dernier</span>`}</div></div>
      <div class="card kpi"><div class="label">${icon("target")}Fiabilité des prévisions</div>
        <div class="value" style="display:flex;align-items:center;gap:10px">${reliaBadge(rel)}<span class="num" style="font-size:22px">± ${pct(t.weekly_WAPE, 0)}</span></div>
        <div class="foot"><span>${c.expert ? `WAPE test : ${pct(t.WAPE)} au jour · ${pct(t.weekly_WAPE)} à la semaine`
          : `écart moyen constaté sur une semaine (± ${pct(t.WAPE, 0)} jour par jour)`}</span></div></div>
    </div>
    ${profilesCard(d, c)}

    <div class="grid g-main" style="margin-bottom:16px">
      <div class="card">
        <div class="card-head">
          <div><h2>Ventes totales</h2><div class="sub">${d.total.units_mixed ? "aucun total commun : plusieurs unités" : `${Math.round(hist.length / 7)} dernières semaines et ${k.horizon} prochains jours, toutes séries`}</div></div>
          <div class="seg" role="group" aria-label="Affichage"><button class="on" data-mode="chart">Graphique</button><button data-mode="table">Tableau</button></div>
        </div>
        <div class="card-body">
          <div id="tot-chart" class="chart tall"></div>
          <div id="tot-table" class="table-wrap hidden" style="max-height:380px"></div>
          <div class="legend" style="margin-top:10px">
            <span><i class="swatch" style="background:var(--series-1)"></i>Réel</span>
            <span><i class="swatch" style="background:var(--series-2)"></i>Prévision</span>
            ${tb.status === "indisponible" ? `<span class="muted">${esc(tb.motif)}</span>` : `<span><i class="swatch band" style="background:var(--series-2)"></i>Fourchette de niveau nominal 80 % <span class="muted">(étalonnée directement sur le total${c.expert && d.total.band_source ? `, ${esc(d.total.band_source)}` : ""} ; ce n'est pas une garantie)</span></span>${tb.motif ? `<span class="muted">${esc(tb.motif)}</span>` : ""}`}
          </div>
          ${d.total.units_mixed ? `<p class="small muted">Vos produits sont vendus dans plusieurs unités : aucun total commun n'est tracé. Les totaux par unité figurent dans « Ventes prévues ».</p>` : ""}
          <p class="xs muted">La prévision porte sur les ventes, pas sur la demande réelle : une rupture de stock passée limite ce qui a été vendu.</p>
        </div>
      </div>
      <div class="card">
        <div class="card-head"><div><h2>À surveiller</h2><div class="sub">${d.alerts.length ? `${d.alerts.length} point(s) d'attention` : "Rien à signaler"}</div></div></div>
        <div class="card-body"><div class="alerts">${d.alerts.length ? d.alerts.map(alertItem).join("")
          : alertItem({ level: "good", title: "Tout est en ordre", detail: "Données à jour et modèle fiable." })}</div></div>
      </div>
    </div>

    <div class="grid g-2" style="margin-bottom:16px">
      ${breakdownCard("Par produit", "product", d.by_product, k.horizon)}
      ${d.by_store.n > 1 ? breakdownCard("Par magasin", "store", d.by_store, k.horizon) : moversCard("Plus fortes hausses attendues", d.movers_up.filter((r) => r.delta > 0), "up", d.movers_rank)}
    </div>
    <div class="grid g-2">
      ${d.by_store.n > 1 ? moversCard("Plus fortes hausses attendues", d.movers_up.filter((r) => r.delta > 0), "up", d.movers_rank) : ""}
      ${moversCard("Plus fortes baisses attendues", d.movers_down.filter((r) => r.delta < 0), "down", d.movers_rank)}
    </div>`;

  // M04-L10 (ML-43) : plusieurs unités → aucun total commun, donc aucun graphique total (les totaux par unité restent)
  if (d.total.units_mixed) $("#tot-chart", el).classList.add("hidden");
  else forecastChart($("#tot-chart", el), { history: hist, forecast: fc });
  $("#tot-table", el).innerHTML = `<table class="t"><thead><tr><th>Jour</th><th class="r">Réel</th><th class="r" title="Prévision ponctuelle du modèle (ce n'est pas la médiane de la fourchette)">Prévision</th><th class="r" title="Fourchette étalonnée directement sur le total ; « non disponible » sinon (jamais une somme de fourchettes)">Fourchette (80 % nominal)</th></tr></thead><tbody>
    ${[...hist.slice(-14).map((r) => `<tr><td>${dateWeek(r.date)}</td><td class="r">${num(r.y)}</td><td></td><td></td></tr>`),
      ...fc.map((r) => `<tr><td>${dateWeek(r.date)}</td><td></td><td class="r strong">${num(r.y)}</td><td class="r muted">${r.lo == null || r.hi == null ? "non disponible" : `${num(r.lo)} – ${num(r.hi)}`}</td></tr>`)].join("")}</tbody></table>`;
  $$("[data-mode]", el).forEach((b) => b.addEventListener("click", () => {
    $$("[data-mode]", el).forEach((x) => x.classList.toggle("on", x === b));
    $("#tot-chart", el).classList.toggle("hidden", b.dataset.mode !== "chart" || !!d.total.units_mixed);
    $("#tot-table", el).classList.toggle("hidden", b.dataset.mode !== "table");
  }));

  // M06-L01 (UX-04) : un graphique par unité, jamais deux unités sur un même axe
  for (const [key, data] of [["product", d.by_product], ["store", d.by_store]]) {
    for (const [i, g] of unitGroups(data).entries()) {
      const node = $(`#bd-${key}-${i}`, el);
      if (!node) continue;
      node.style.height = `${Math.max(140, g.rows.length * 30 + 30)}px`;
      compareBars(node, g.rows, { onClick: (r) => c.go("forecasts", { [key]: r.name }) });
    }
  }
  $$("[data-series]", el).forEach((n) => n.addEventListener("click", () => {
    const [st, pr] = n.dataset.series.split(" / ");
    c.openSeries(st, pr);
  }));
}

// Types de ventes (profil de demande) et fiabilité du total : comment lire les prévisions.
function profilesCard(d, c) {
  if (!d.profiles) return "";
  const err = Object.fromEntries((d.by_profile || []).map((r) => [r.profile, r]));
  const rows = Object.keys(PROFILE).filter((k) => d.profiles[k]).map((k) => ({ k, ...d.profiles[k] }))
    .sort((a, b) => b.share_volume - a.share_volume);
  const regular = d.profiles.smooth?.share_volume || 0;
  const st = d.store_total;
  return `<div class="card" style="margin-bottom:16px">
    <div class="card-head"><div><h2>Comment lire vos prévisions</h2>
      <div class="sub">${regular >= 0.5 ? `${pct(regular, 0)} de vos ventes viennent de produits réguliers : la prévision jour par jour est utilisable pour eux.`
        : `${regular < 0.01 ? "Moins de 1 %" : `Seulement ${pct(regular, 0)}`} de vos ventes viennent de produits réguliers : raisonnez surtout à la semaine et avec les fourchettes de ventes.`}</div></div></div>
    <div class="card-body flush"><div class="table-wrap"><table class="t">
      <thead><tr><th>Type de ventes</th><th class="r">Part des ventes</th><th class="r">Part des produits</th>
        <th class="r">${c.expert ? "WAPE test jour / semaine" : "Écart habituel par semaine"}</th><th>Conseil</th></tr></thead>
      <tbody>${rows.map((r) => `<tr><td>${profileBadge(r.k, c.expert)}</td>
        <td class="r num">${pct(r.share_volume, 0)}</td><td class="r num muted">${pct(r.share_series, 0)}</td>
        <td class="r num">${err[r.k] ? (c.expert ? `${pct(err[r.k].WAPE, 0)} / ${pct(err[r.k].weekly_WAPE, 0)}` : pct(err[r.k].weekly_WAPE, 0)) : "—"}</td>
        <td class="small muted">${esc(PROFILE[r.k].text)}</td></tr>`).join("")}</tbody>
    </table></div>
    ${st ? `<div class="small" style="padding:10px 14px;border-top:1px solid var(--border)">${icon("info")} <b>Total ${st.n_stores > 1 ? "de chaque magasin" : "du magasin"}</b>, tous produits confondus : écart habituel de ${pct(st.WAPE, 0)} par jour et ${pct(st.weekly_WAPE, 0)} par semaine${c.expert ? ` (WAPE test de la somme des produits, biais ${spct(st.bias_pct, 1)})` : ""}.</div>` : ""}
    </div></div>`;
}

/** Lignes d'un découpage groupées par unité (ordre du serveur conservé). Une seule unité → un seul groupe. */
function unitGroups(data) {
  if (!data.by_unit) return [{ unit: data.rows[0]?.unit ?? null, rows: data.rows, others: data.others }];
  const m = new Map();
  for (const r of data.rows) {
    if (!m.has(r.unit)) m.set(r.unit, []);
    m.get(r.unit).push(r);
  }
  return [...m].map(([unit, rows]) => ({ unit, rows, others: data.others_by_unit?.[unit] ?? null }));
}

const uName = (u) => (unitKey(u) ? unitLabel(u, 2) : "unité non précisée");

function breakdownCard(title, key, data, H) {
  const groups = unitGroups(data);
  const multi = groups.length > 1;
  return `<div class="card">
    <div class="card-head"><div><h2>${title}</h2><div class="sub">${H} derniers jours vs ${H} prochains · ${data.n > data.rows.length ? `${data.rows.length} premiers sur ${data.n}` : `${data.n} au total`} · cliquez pour filtrer</div></div></div>
    <div class="card-body">
      ${multi ? `<p class="small muted" style="margin:0 0 8px">Plusieurs unités : un graphique par unité, les quantités ne sont jamais comparées entre unités.</p>` : ""}
      ${groups.map((g, i) => `<div data-bd-unit="${esc(g.unit ?? "")}" ${i ? 'style="margin-top:14px"' : ""}>
        ${multi ? `<h3 class="small strong" style="margin:0 0 4px">En ${esc(uName(g.unit))}</h3>` : ""}
        <div id="bd-${key}-${i}" class="chart" role="img" aria-label="${esc(`${title}${multi ? `, en ${uName(g.unit)}` : ""} : ${g.rows.map((r) => `${r.name} ${formatQty(r.forecast, g.unit)}`).join(", ")}`)}"></div>
        ${g.others ? `<div class="xs muted">Autres : ${esc(formatQty(g.others, g.unit))} prévu${g.others >= 2 ? "s" : ""}</div>` : ""}
      </div>`).join("")}
      <div class="legend" style="margin-top:8px"><span><i class="swatch" style="background:var(--series-1)"></i>${H} derniers jours</span>
      <span><i class="swatch" style="background:var(--series-2)"></i>Prévision ${H} jours</span></div></div></div>`;
}

function moversCard(title, rows, dir, rank = "delta") {
  const rel = rank === "delta_pct";
  return `<div class="card">
    <div class="card-head"><div><h2>${title}</h2><div class="sub">Séries à volume significatif · ${rel
      ? "classées par variation relative (plusieurs unités : les écarts en quantité ne sont pas comparables)"
      : "écart vs période précédente"}</div></div></div>
    <div class="card-body" style="padding-top:6px"><div class="list">
      ${rows.length ? rows.map((r) => `<div class="list-item" data-series="${esc(r.series)}" role="button" tabindex="0">
        <span class="space-avatar demo" style="width:30px;height:30px">${icon(dir === "up" ? "up" : "down")}</span>
        <div class="grow"><div class="name">${esc(r.series)}</div><div class="xs muted num">${esc(formatNumber(r.previous))} → ${esc(formatQty(r.forecast, r.unit, { explicit: true }))}</div></div>
        <span class="num strong">${r.delta > 0 ? "+" : "−"}${esc(formatQty(Math.abs(r.delta), r.unit))}</span>${delta(r.delta_pct)}
        ${icon("right")}</div>`).join("") : '<div class="small muted">Aucune variation notable.</div>'}
    </div></div></div>`;
}

async function onboarding(el, c, stage) {
  const s = c.summary;
  if (stage === "data") {
    el.innerHTML = `<div class="card">${empty({ ic: "upload", title: c.readOnly ? "Aucune donnée" : "Bienvenue dans votre espace",
      text: "Pour commencer, importez l'historique de vos ventes : un simple export de votre caisse suffit. Nous vous guidons pas à pas.",
      action: c.readOnly ? "" : `<a class="btn primary" href="${c.href("data")}">${icon("upload")}Importer mes ventes</a>` })}</div>`;
    return;
  }
  const job = s.job;
  const running = job && ["running", "queued", "claimed", "cancelling"].includes(job.state);
  if (running) return waiting(el, c, job);
  const failed = job && ["failed", "stale", "interrupted"].includes(job.state);
  const je = failed ? describeJobError(job, { expert: c.expert }) : null;
  el.innerHTML = `<div class="card">${empty({ ic: failed ? "critical" : "models", level: failed ? 1 : 2,
    title: failed ? je.title : "Vos données sont prêtes",
    text: failed ? `${esc(je.explain)} ${esc(je.consequence)}</p><p class="err-next">${esc(je.action)}${je.expert ? `</p><p class="mono xs muted">${esc(je.expert)}` : ""}`
      : `${plural(s.n_series, "produit", "produits")} du ${date(s.data_start)} au ${date(s.data_end)}. Il reste à préparer les prévisions : nous essayons plusieurs méthodes et gardons celle qui se trompe le moins.`,
    action: c.readOnly ? "" : `<button class="btn primary" id="ob-train">${icon("play")}${failed ? "Relancer la préparation" : "Préparer mes prévisions"}</button>` })}</div>`;
  $("#ob-train", el)?.addEventListener("click", async (e) => {
    const b = e.currentTarget;
    b.disabled = true;
    try {
      if (!(await trainWithConsent(c, s.data_start ? { start: date(s.data_start), end: date(s.data_end) } : undefined))) {
        b.disabled = false;
        return;
      }
      toast("Préparation lancée", "Vous pouvez continuer à utiliser l'application ; nous vous prévenons à la fin.");
      await c.reloadSummary();
      await c.refresh();
    } catch (err) {
      toastError(err, "lancer la préparation des prévisions");
      b.disabled = false;
    }
  });
}

/** Écran d'attente pendant la préparation, avec les étapes réellement rapportées. */
function waiting(el, c, job0) {
  const PHASES = [
    ["Comparaison des méthodes", "Chaque méthode prévoit vos ventes passées semaine après semaine, comme si elle ne connaissait pas la suite."],
    ["Consolidation", "La meilleure méthode réapprend sur tout votre historique sauf les derniers mois."],
    ["Vérification", "Nous mesurons honnêtement sa précision sur les derniers mois, qu'elle n'a jamais vus."],
    ["Mise en service", "Elle réapprend sur tout l'historique et calcule vos prévisions."],
  ];
  const draw = (job) => {
    const p = jobProgress(job);
    const phase = p.phase >= 0 && p.phase < PHASES.length ? p.phase : -1;
    const queued = job.state === "queued";
    const heading = queued ? "Votre demande est dans la file" : "Nous préparons vos prévisions";
    const cancelLabel = queued ? "Annuler l’attente" : job.state === "claimed"
      ? "Annuler avant démarrage" : "Demander l’annulation";
    return `<div class="card" style="max-width:760px;margin:24px auto 0">
      <div class="card-body" style="padding:32px">
        <div class="row" style="gap:14px"><div class="space-avatar" style="width:44px;height:44px;border-radius:12px"><span class="spinner" style="width:20px;height:20px"></span></div>
          <div><h1 style="font-size:20px">${heading}</h1>
          <p class="muted small">Vous pouvez continuer à utiliser l'application ou fermer cette page : la tâche reste enregistrée.</p>
          ${queued && job.dispatcher_available === false ? `<p class="small" role="status">Votre demande est enregistrée, mais aucun worker n’est détecté. Elle démarrera lorsqu’un worker sera disponible.</p>` : ""}</div></div>
        <div class="row between" style="margin-top:24px"><span class="strong">${esc(plainStep(job.step))}</span>
          <span class="small muted">${queued ? (job.position ? `Position ${job.position} dans la file` : "En attente d'un worker") : job.state === "claimed" ? "Worker réservé" : `Depuis <b id="job-elapsed">${duration(p.elapsed)}</b>`}</span></div>
        <div class="row between small muted" style="margin-top:8px"><span>Demandée à ${clock(new Date(job.submitted_at || job.started_at))}</span>
          <span>${job.state === "cancelling" ? "Annulation demandée" : job.state === "running" ? "En cours" : job.state === "claimed" ? "Démarrage" : "En attente"}</span></div>
        ${job.cancelable ? `<button class="btn" style="margin-top:16px" data-cancel-training="${esc(c.space)}">${icon("x")}${cancelLabel}</button>` : ""}
        <ol class="stack tight" style="margin:28px 0 0;padding:0;list-style:none">
          ${PHASES.map(([t, d], i) => `<li class="row" style="align-items:flex-start;gap:12px;${i > phase && phase >= 0 ? "opacity:.55" : ""}">
            <span class="badge ${i < phase ? "good" : i === phase ? "accent" : "info"}" style="min-width:26px;justify-content:center">${i < phase ? icon("check") : i + 1}</span>
            <div><div class="strong small">${t}</div><div class="xs muted">${d}</div></div></li>`).join("")}
        </ol>
      </div></div>`;
  };
  el.innerHTML = draw(job0);
  let job = job0;
  const tick = setInterval(() => { if (!document.body.contains(el) || !el.querySelector("#job-elapsed")) return clearInterval(tick); el.innerHTML = draw(job); }, 30000);
  // M06-L02 (UX-28) : écouteur retiré au démontage de la vue (signal), plus au prochain évènement seulement
  c.signal?.addEventListener("abort", () => clearInterval(tick), { once: true });
  const onJob = (e) => { if (!document.body.contains(el)) return document.removeEventListener("job", onJob); job = e.detail; el.innerHTML = draw(job); };
  document.addEventListener("job", onJob, c.signal ? { signal: c.signal } : undefined);
}

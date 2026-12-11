// Tableau de bord : la semaine à venir en un coup d'œil.
import { api } from "../api.js";
import { compareBars, forecastChart } from "../charts.js";
import {
  $, $$, alertItem, date, dateShort, dateWeek, delta, empty, esc, icon, money, num, pct, reliaBadge, skeleton, toast,
} from "../ui.js";

export async function render(el, c, alive) {
  const s = c.summary;
  if (s.error) throw new Error(s.error);
  if (!s.has_data) return onboarding(el, c, "data");
  if (!s.run) return onboarding(el, c, "train");

  el.innerHTML = skeleton(2);
  const d = await api.dashboard(c.space, c.horizon);
  if (!alive()) return;
  const k = d.kpi, run = s.run, t = run.test || {};
  const rel = t.WAPE == null ? "inconnue" : t.WAPE < 0.15 ? "bonne" : t.WAPE < 0.3 ? "moyenne" : "faible";
  const beyond = k.horizon > (d.total.evaluated_horizon || run.horizon);
  const fc = d.total.forecast.map(([date, y, lo, hi]) => ({ date, y, lo, hi }));
  // historique affiché proportionné à l'horizon pour que la prévision reste lisible
  const hist = d.total.history.map(([date, y]) => ({ date, y })).slice(-Math.max(28, k.horizon * 3));

  el.innerHTML = `
    <div class="page-head">
      <div><h1>Du ${dateWeek(k.start)} au ${dateWeek(k.end)}</h1>
        <p>Prévision sur ${k.horizon} jours pour ${num(s.n_series, 0)} couples magasin × produit · modèle <b>${esc(run.selected)}</b> entraîné jusqu'au ${date(run.trained_through)}</p></div>
      <div class="row wrap">
        <a class="btn" href="${api.csvUrl(c.space, c.horizon)}" download>${icon("download")}Exporter CSV</a>
        <a class="btn primary" href="${c.href("forecasts")}">${icon("table")}Toutes les prévisions</a>
      </div>
    </div>
    ${beyond ? `<div class="banner warning">${icon("warning", "lg")}<div><b>Horizon de ${k.horizon} jours : prévision indicative au-delà de ${d.total.evaluated_horizon || run.horizon} jours.</b>
      <div class="small">Le modèle a été évalué sur ${d.total.evaluated_horizon || run.horizon} jours ; au-delà, l'erreur n'a pas été mesurée.</div></div></div>` : ""}

    <div class="kpis">
      <div class="card kpi"><div class="label">${icon("box")}Ventes prévues</div>
        <div class="value num">${num(k.units)}<span class="unit">unités</span></div>
        <div class="foot">${delta(k.units_prev ? (k.units - k.units_prev) / k.units_prev : null)}<span>vs ${k.horizon} derniers jours (${num(k.units_prev)})</span></div></div>
      <div class="card kpi"><div class="label">${icon("coins")}Chiffre d'affaires prévu</div>
        <div class="value num">${k.revenue == null ? "—" : money(k.revenue, k.revenue > 1e6)}</div>
        <div class="foot">${k.revenue == null ? "<span>prix absents des données</span>" : `${delta(k.revenue_prev ? (k.revenue - k.revenue_prev) / k.revenue_prev : null)}<span>vs ${k.horizon} derniers jours</span>`}</div></div>
      <div class="card kpi"><div class="label">${icon("calendar")}Même période l'an dernier</div>
        <div class="value num">${k.units_ly == null ? "—" : num(k.units_ly)}${k.units_ly == null ? "" : '<span class="unit">unités</span>'}</div>
        <div class="foot">${k.units_ly == null ? "<span>historique inférieur à un an</span>" : `${delta((k.units - k.units_ly) / k.units_ly)}<span>prévu vs an dernier</span>`}</div></div>
      <div class="card kpi"><div class="label">${icon("target")}Fiabilité du modèle</div>
        <div class="value" style="display:flex;align-items:center;gap:10px">${reliaBadge(rel)}<span class="num" style="font-size:22px">${pct(t.WAPE)}</span></div>
        <div class="foot"><span>erreur au jour · ${pct(t.weekly_WAPE)} à la semaine (test)</span></div></div>
    </div>

    <div class="grid g-main" style="margin-bottom:16px">
      <div class="card">
        <div class="card-head">
          <div><h2>Ventes totales</h2><div class="sub">${Math.round(hist.length / 7)} dernières semaines et ${k.horizon} prochains jours, toutes séries</div></div>
          <div class="seg" role="group" aria-label="Affichage"><button class="on" data-mode="chart">Graphique</button><button data-mode="table">Tableau</button></div>
        </div>
        <div class="card-body">
          <div id="tot-chart" class="chart tall"></div>
          <div id="tot-table" class="table-wrap hidden" style="max-height:380px"></div>
          <div class="legend" style="margin-top:10px">
            <span><i class="swatch" style="background:var(--series-1)"></i>Réel</span>
            <span><i class="swatch" style="background:var(--series-2)"></i>Prévision</span>
            <span><i class="swatch band" style="background:var(--series-2)"></i>Fourchette 80 %${d.total.band_source ? ` <span class="muted">(erreurs observées en ${d.total.band_source})</span>` : ""}</span>
          </div>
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
      ${d.by_store.n > 1 ? breakdownCard("Par magasin", "store", d.by_store, k.horizon) : moversCard("Plus fortes hausses attendues", d.movers_up.filter((r) => r.delta > 0), "up")}
    </div>
    <div class="grid g-2">
      ${d.by_store.n > 1 ? moversCard("Plus fortes hausses attendues", d.movers_up.filter((r) => r.delta > 0), "up") : ""}
      ${moversCard("Plus fortes baisses attendues", d.movers_down.filter((r) => r.delta < 0), "down")}
    </div>`;

  forecastChart($("#tot-chart", el), { history: hist, forecast: fc });
  $("#tot-table", el).innerHTML = `<table class="t"><thead><tr><th>Jour</th><th class="r">Réel</th><th class="r">Prévision</th><th class="r">Fourchette 80 %</th></tr></thead><tbody>
    ${[...hist.slice(-14).map((r) => `<tr><td>${dateWeek(r.date)}</td><td class="r">${num(r.y)}</td><td></td><td></td></tr>`),
      ...fc.map((r) => `<tr><td>${dateWeek(r.date)}</td><td></td><td class="r strong">${num(r.y)}</td><td class="r muted">${num(r.lo)} – ${num(r.hi)}</td></tr>`)].join("")}</tbody></table>`;
  $$("[data-mode]", el).forEach((b) => b.addEventListener("click", () => {
    $$("[data-mode]", el).forEach((x) => x.classList.toggle("on", x === b));
    $("#tot-chart", el).classList.toggle("hidden", b.dataset.mode !== "chart");
    $("#tot-table", el).classList.toggle("hidden", b.dataset.mode !== "table");
  }));

  for (const [key, data] of [["product", d.by_product], ["store", d.by_store]]) {
    const node = $(`#bd-${key}`, el);
    if (node) {
      node.style.height = `${Math.max(200, data.rows.length * 30 + 30)}px`;
      compareBars(node, data.rows, { onClick: (r) => c.go("forecasts", { [key]: r.name }) });
    }
  }
  $$("[data-series]", el).forEach((n) => n.addEventListener("click", () => {
    const [st, pr] = n.dataset.series.split(" / ");
    c.openSeries(st, pr);
  }));
}

function breakdownCard(title, key, data, H) {
  return `<div class="card">
    <div class="card-head"><div><h2>${title}</h2><div class="sub">${H} derniers jours vs ${H} prochains · ${data.n > data.rows.length ? `${data.rows.length} premiers sur ${data.n}` : `${data.n} au total`} · cliquez pour filtrer</div></div></div>
    <div class="card-body"><div id="bd-${key}" class="chart"></div>
      <div class="legend" style="margin-top:8px"><span><i class="swatch" style="background:var(--series-1)"></i>${H} derniers jours</span>
      <span><i class="swatch" style="background:var(--series-2)"></i>Prévision ${H} jours</span>
      ${data.others ? `<span class="muted">Autres : ${num(data.others)} u. prévues</span>` : ""}</div></div></div>`;
}

function moversCard(title, rows, dir) {
  return `<div class="card">
    <div class="card-head"><div><h2>${title}</h2><div class="sub">Séries à volume significatif · écart en unités vs période précédente</div></div></div>
    <div class="card-body" style="padding-top:6px"><div class="list">
      ${rows.length ? rows.map((r) => `<div class="list-item" data-series="${esc(r.series)}" role="button" tabindex="0">
        <span class="space-avatar demo" style="width:30px;height:30px">${icon(dir === "up" ? "up" : "down")}</span>
        <div class="grow"><div class="name">${esc(r.series)}</div><div class="xs muted num">${num(r.previous)} → ${num(r.forecast)} u.</div></div>
        <span class="num strong">${r.delta > 0 ? "+" : "−"}${num(Math.abs(r.delta))}</span>${delta(r.delta_pct)}
        ${icon("right")}</div>`).join("") : '<div class="small muted">Aucune variation notable.</div>'}
    </div></div></div>`;
}

async function onboarding(el, c, stage) {
  const s = c.summary;
  if (stage === "data") {
    el.innerHTML = `<div class="card">${empty({ ic: "upload", title: "Bienvenue dans votre espace",
      text: "Importez l'historique des ventes (export de caisse en CSV, idéalement 2 ans ou plus) : nous détectons les colonnes, vérifions la qualité et préparons l'entraînement.",
      action: `<a class="btn primary" href="${c.href("data")}">${icon("upload")}Importer l'historique</a>` })}</div>`;
    return;
  }
  const job = s.job;
  const running = job && ["running", "queued"].includes(job.state);
  el.innerHTML = `<div class="card">${empty({ ic: running ? "clock" : "models",
    title: running ? "Entraînement en cours" : "Données prêtes, aucun modèle encore",
    text: running ? `Étape : <b>${esc(job.step || "démarrage")}</b>. Vous pouvez continuer à naviguer : nous vous prévenons dès que c'est terminé.`
      : `${num(s.n_series, 0)} séries du ${date(s.data_start)} au ${date(s.data_end)}. Lancez l'entraînement : plusieurs modèles sont comparés sur des périodes jamais vues, le meilleur est retenu.`,
    action: running ? `<a class="btn" href="${c.href("models")}">${icon("models")}Suivre l'entraînement</a>`
      : `<button class="btn primary" id="ob-train">${icon("play")}Lancer l'entraînement</button>` })}</div>`;
  $("#ob-train", el)?.addEventListener("click", async (e) => {
    e.currentTarget.disabled = true;
    try {
      await api.train(c.space);
      toast("Entraînement lancé", "Il tourne en tâche de fond ; vous serez prévenu à la fin.");
      await c.reloadSummary();
      c.go("models");
    } catch (err) {
      toast("Lancement impossible", err.message);
      e.currentTarget.disabled = false;
    }
  });
}

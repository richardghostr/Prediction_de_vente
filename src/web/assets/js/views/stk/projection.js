// M06-L05 (L05-F) : projection de stock d'une référence — données fusionnées par date, graphique « signature »,
// tableau équivalent COMPLET et lecture au clavier (flèches : jour par jour ; Échap : masque l'info-bulle).
// Sources : relevés réels (`snapshots`), projection publiée par le calcul (`recommendation.projection_days`), jours
// d'ouverture déclarés (`opening`), scénario simulé (`simulate.days`). Rien n'est reconstitué ni extrapolé.
import { chartAlt, projectionChart } from "../../charts.js";
import { $, date, dateWeek, esc, icon } from "../../ui.js";
import { projectionShape } from "../../stock_queue.js";
import { plur, qtyText } from "./common.js";

/** Lignes par date. `scenario` : [{date, scenario}] ou null. */
export function mergeDays(d, scenario = null) {
  const it = d.item || {};
  const r = d.recommendation;
  const m = new Map();
  const at = (dt) => { if (!m.has(dt)) m.set(dt, { date: dt, obs: null, proj: null, scen: null, short: null, rc: 0, rp: 0, open: null, inProj: false }); return m.get(dt); };
  for (const x of d.snapshots || []) {
    if (x.measure === it.available_measure && typeof x.quantity === "number") at(x.date).obs = x.quantity;
  }
  for (const x of r?.projection_days || []) {
    const row = at(x.date);
    row.inProj = true;
    row.proj = typeof x.sellable_end === "number" ? x.sellable_end : null;
    row.short = typeof x.shortfall === "number" ? x.shortfall : null;
    row.rc = x.receipts_confirmed || 0;
    row.rp = x.receipts_planned || 0;
  }
  for (const [dt, st] of Object.entries(d.opening || {})) if (m.has(dt)) m.get(dt).open = st;
  for (const x of scenario || []) if (m.has(x.date) || x.scenario != null) at(x.date).scen = typeof x.scenario === "number" ? x.scenario : null;
  return [...m.values()].sort((a, b) => (a.date < b.date ? -1 : 1));
}

const receiptsIn = (days) => days.some((x) => x.rc > 0 || x.rp > 0);
const SHORT_NAME = { ventes_perdues: "Ventes perdues projetées", commandes_en_attente: "Demande en attente projetée" };
export const shortName = (mode) => SHORT_NAME[mode] || "Manque projeté";

/** Bloc HTML (titre, légende, note) ; le tracé est posé par `drawProjection`. */
export function projectionHtml(d) {
  const r = d.recommendation;
  const days = mergeDays(d);
  if (!days.length) {
    return `<p class="small muted" data-proj-empty>Ni relevé de stock ni projection : rien à tracer (aucun historique n'est reconstitué).</p>`;
  }
  const anyShort = days.some((x) => x.short > 0);
  const anyNeg = days.some((x) => x.obs != null && x.obs < 0);
  const unknownProj = days.some((x) => x.inProj && x.proj == null);
  return `<div class="proj-wrap">
    <div class="proj-compact" data-proj-compact hidden></div>
    <div id="stk-proj" class="chart proj-chart" tabindex="0"></div>
    <p class="sr-only" id="stk-proj-live" aria-live="polite"></p>
    <ul class="legend proj-legend">
      <li><i class="swatch dot" style="background:var(--obs)"></i>Relevé réel (le plus gros point : stock actuel)</li>
      <li><i class="swatch dash" style="background:var(--fc)"></i>Stock projeté (prévision, pas une observation)</li>
      <li class="proj-sim-leg" hidden><i class="swatch" style="background:var(--sim)"></i>Scénario simulé</li>
      ${anyShort ? `<li><i class="swatch zone" style="background:var(--critical-soft);border-color:var(--critical)"></i>${esc(shortName(d.stock_mode))} (selon le calcul)</li>` : ""}
      ${d.item?.first_risk_date ? '<li><i class="swatch dash" style="border-top-color:var(--critical);border-top-style:dotted"></i>Rupture projetée</li>' : ""}
      ${receiptsIn(days) ? '<li><i class="swatch" style="background:var(--ink-2);width:2px;height:12px"></i>Réception (tirets : prévue)</li>' : ""}
      ${unknownProj ? '<li><i class="swatch zone" style="background:var(--surface-2)"></i>Projection inconnue (prévision indisponible)</li>' : ""}
      ${Object.values(d.opening || {}).includes("ferme") ? '<li><i class="swatch zone" style="background:var(--surface-2)"></i>Jour fermé (déclaré)</li>' : ""}
    </ul>
    <p class="xs muted proj-note">${esc(d.chart_note || "")} Repères : décision, réceptions confirmées (trait plein) ou prévues (tirets), rupture projetée.
      ${anyNeg ? " Un relevé réel est négatif : il est affiché tel quel (incohérence à corriger dans vos données), jamais remplacé par 0." : ""}
      ${r ? "" : " Aucune projection : recommandations non calculées pour cette référence."}</p>
  </div>`;
}

function tableRows(days, unit) {
  const q = (v) => (v == null ? null : qtyText(v, unit));
  return days.map((x) => [dateWeek(x.date),
    x.obs == null ? "" : q(x.obs),
    x.inProj ? (x.proj == null ? "inconnu" : q(x.proj)) : "",
    x.scen == null ? "" : q(x.scen),
    x.short > 0 ? q(x.short) : x.inProj && x.short == null ? "inconnu" : "",
    [x.rc > 0 ? `confirmée ${q(x.rc)}` : "", x.rp > 0 ? `prévue ${q(x.rp)}` : ""].filter(Boolean).join(" ; "),
    x.open === "ferme" ? "fermé" : x.open === "ouvert" ? "ouvert" : x.inProj ? "non déclaré" : ""]);
}

/**
 * M06-L06-A (B) : résumé et chronologie compacts quand la courbe n'apporte rien (projection entièrement nulle ou
 * constante, sans réception ni scénario). Texte tiré des seules données publiées ; jamais d'extrapolation.
 */
export function compactHtml(d, days, shape) {
  const unit = d.item?.unit || "";
  const q = (v) => esc(qtyText(v, unit));
  const sname = shortName(d.stock_mode);
  const obs = days.filter((x) => x.obs != null);
  const last = obs[obs.length - 1];
  const head = shape.kind === "nulle"
    ? `Stock projeté <b>nul</b> pendant toute la période calculée, du ${date(shape.from)} au ${date(shape.to)} (${plur(shape.days, "jour")}) : aucune réception connue ne le reconstitue.`
    : `Stock projeté <b>stable à ${q(shape.value)}</b> du ${date(shape.from)} au ${date(shape.to)} (${plur(shape.days, "jour")}) : il ne varie pas sur la période calculée et aucune réception n'est connue.`;
  const events = [];
  if (last) events.push([last.date, `Dernier relevé réel : ${q(last.obs)}${obs.length > 1 ? ` (${plur(obs.length, "relevé")} affiché${obs.length >= 2 ? "s" : ""})` : ""}`]);
  else events.push([null, "Aucun relevé réel sur la période affichée (aucun historique n'est reconstitué)"]);
  if (d.reference_date) events.push([d.reference_date, "Décision (début de la projection publiée)"]);
  if (d.item?.first_risk_date) events.push([d.item.first_risk_date, "Rupture projetée"]);
  if (shape.short > 0) events.push([null, `${sname} (selon le calcul) : ${q(shape.short)} sur ${plur(shape.shortDays, "jour")}`]);
  events.push([shape.to, "Fin de la période calculée"]);
  return `<p class="small" data-proj-shape="${shape.kind}">${head}</p>
    <ol class="proj-timeline small">${events.map(([dt, t]) => `<li>${dt ? `<b>${date(dt)}</b> · ` : ""}${t}</li>`).join("")}</ol>
    <p class="xs muted">La courbe n'apporte ici aucune information de plus que ce résumé ; le détail jour par jour reste dans le tableau.
      <button class="btn ghost sm" type="button" data-proj-curve aria-controls="stk-proj" aria-expanded="false">${icon("chart")}Afficher la courbe</button></p>`;
}

/**
 * Trace la projection dans `box` (conteneur rendu par `projectionHtml`). `scenario` facultatif. Renvoie une
 * fonction de nettoyage (écouteurs clavier).
 */
export function drawProjection(box, d, { scenario = null, minimum = null } = {}) {
  const el = $("#stk-proj", box);
  if (!el) return () => {};
  const days = mergeDays(d, scenario);
  const unit = d.item?.unit || "";
  const obs = days.filter((x) => x.obs != null);
  const current = obs.length ? { date: obs[obs.length - 1].date, y: obs[obs.length - 1].obs } : null;
  const sname = shortName(d.stock_mode);
  const opts = { days, unit, decisionDate: d.reference_date, firstRisk: d.item?.first_risk_date, current, shortName: sname, minimum };
  chartAlt(el, { title: `Stock de ${d.item?.product_id} (${d.item?.store_id}) : relevés réels, projection${scenario ? ", scénario simulé" : ""} et repères, du ${date(days[0]?.date)} au ${date(days[days.length - 1]?.date)}`,
    head: ["Jour", "Relevé réel", "Stock projeté", "Scénario", sname, "Réception", "Ouverture"],
    rows: tableRows(days, unit).map((r) => r.map((c, i) => (i && c === "" ? "—" : c))) });
  const leg = $(".proj-sim-leg", box);
  if (leg) leg.hidden = !scenario;
  // forme compacte : la courbe est cachée (le tableau reste) ; un scénario simulé ou « Afficher la courbe » la rétablit
  const shape = projectionShape(days);
  const cbox = $("[data-proj-compact]", box);
  const compact = shape.kind !== "courbe" && box.dataset.projCurve !== "1";
  el.hidden = compact;
  $(".proj-legend", box)?.toggleAttribute("hidden", compact);
  $(".proj-note", box)?.toggleAttribute("hidden", compact);
  if (cbox) {
    cbox.hidden = !compact;
    cbox.innerHTML = compact ? compactHtml(d, days, shape) : "";
    $("[data-proj-curve]", cbox)?.addEventListener("click", () => {
      box.dataset.projCurve = "1";
      drawProjection(box, d, { scenario, minimum });
      el.focus();
    });
  }
  if (compact) return () => {};
  // lecture au clavier : un jour à la fois, annoncé ; Échap masque l'info-bulle (WCAG 1.4.13)
  let chart = null, i = Math.max(0, days.findIndex((x) => x.date === d.reference_date));
  const live = $("#stk-proj-live", box);
  const say = () => {
    const x = days[i];
    if (!x) return;
    const parts = [dateWeek(x.date)];
    if (x.obs != null) parts.push(`relevé réel ${qtyText(x.obs, unit)}`);
    if (x.inProj) parts.push(x.proj == null ? "stock projeté inconnu" : `stock projeté ${qtyText(x.proj, unit)}`);
    if (x.scen != null) parts.push(`scénario ${qtyText(x.scen, unit)}`);
    if (x.short > 0) parts.push(`${sname.toLowerCase()} ${qtyText(x.short, unit)}`);
    if (x.rc > 0) parts.push(`réception confirmée ${qtyText(x.rc, unit)}`);
    if (x.rp > 0) parts.push(`réception prévue ${qtyText(x.rp, unit)}`);
    if (x.open === "ferme") parts.push("jour fermé");
    if (live) live.textContent = parts.join(", ");
    chart?.dispatchAction({ type: "showTip", seriesIndex: 1, dataIndex: i });
  };
  const onKey = (e) => {
    const k = { ArrowRight: 1, ArrowLeft: -1, Home: -1e9, End: 1e9 }[e.key];
    if (e.key === "Escape") { chart?.dispatchAction({ type: "hideTip" }); if (live) live.textContent = ""; e.stopPropagation(); return; }
    if (k == null) return;
    e.preventDefault();
    i = Math.min(days.length - 1, Math.max(0, i + k));
    say();
  };
  el.addEventListener("keydown", onKey);
  el.addEventListener("blur", () => chart?.dispatchAction({ type: "hideTip" }));
  el.setAttribute("aria-roledescription", "graphique ; flèches gauche et droite pour lire jour par jour");
  const ready = (c) => { chart = c; };
  const c = projectionChart(el, opts, ready);
  if (c) ready(c);
  return () => el.removeEventListener("keydown", onKey);
}



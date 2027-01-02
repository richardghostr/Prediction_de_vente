// M06-L05 (L05-E) : fiche produit UNIQUE d'une référence magasin × produit. Elle répond dans l'ordre :
// 1 de quoi il s'agit · 2 pourquoi c'est prioritaire · 3 quel risque · 4 quelles informations · 5 ce que propose Horizon
// · 6 ce qu'on peut simuler · 7 quelle décision enregistrer · 8 quel suivi attendre. Lecture experte repliée.
// Tout vient du serveur (`/inventory/items/{s}/{p}` et `/inventory/journal/items/{s}/{p}`) ; ouvrir la fiche est
// tracé comme une CONSULTATION par le serveur, jamais comme un traitement.
import { api } from "../../api.js";
import { tidyJoin } from "../../format.js";
import { $, date, dateTime, empty, esc, icon, num, skeleton } from "../../ui.js";
import { FLAG_ORDER, FOLLOW, LEVELS, STOCK_FRESH, flagLabel, flagTone, measureLabel, orderStatus } from "../../motifs.js";
import { latest, refKey } from "../../stock_queue.js";
import { identity } from "../../catalog_logic.js";
import { admissibleHtml, isNum, leadText, plur, promoHtml, qty, qtyWhy, reasonHtml, unitWord } from "./common.js";
import { drawProjection, projectionHtml } from "./projection.js";
import { simulatorHtml, wireSimulator } from "./simulator.js";
import { decisionHtml, wireDecision } from "./decision.js";

const seq = latest();
const motifCache = new Map();          // libellés des motifs du journal, par espace (référentiel statique du serveur)

async function journalMotifs(space) {
  if (!motifCache.has(space)) {
    motifCache.set(space, api.inv.journal(space, { size: 1 }).then((x) => x.motifs || {}, () => ({})));
  }
  return motifCache.get(space);
}

/**
 * Affiche la fiche de `ref` ({store, product}) dans `box`. `nav` : { rank, total, prev, next, onPrev, onNext,
 * onBack, backLabel } (facultatif) ; `follow` : état du suivi connu par la file ; `setId` : jeu de la file ;
 * `onDecided(ref)` : après une décision enregistrée. Une ouverture plus récente annule l'affichage d'une plus ancienne.
 */
export async function renderItem(box, c, ref, { nav = null, follow = null, setId = null, onDecided = null } = {}) {
  const t = seq.next();
  box.dataset.ref = refKey(ref.store, ref.product);
  box.setAttribute("aria-busy", "true");
  box.innerHTML = headHtml(c, ref, null, nav) + skeleton(3);
  wireNav(box, nav);
  let d, j;
  try {
    let cat;
    [d, j, cat] = await Promise.all([api.inv.item(c.space, ref.store, ref.product),
      api.inv.journalItem(c.space, ref.store, ref.product).catch((e) => ({ error: e })),
      api.catalog.lookup(c.space, [ref.product]).catch(() => null)]);     // référentiel absent : libellé du fichier, sinon le code
    d.catalog_item = cat?.items?.[ref.product] || null;
  } catch (e) {
    if (!seq.is(t) || e?.aborted) return;
    box.removeAttribute("aria-busy");
    box.innerHTML = headHtml(c, ref, null, nav) + empty({ ic: "critical", title: e?.status === 404 ? "Référence introuvable" : "Fiche indisponible",
      text: esc(e?.status === 404 ? "Cette référence n'existe pas (ou plus) dans cet espace." : e.message) });
    wireNav(box, nav);
    return;
  }
  if (!seq.is(t) || box.dataset.ref !== refKey(ref.store, ref.product)) return;     // une autre fiche a été demandée
  const motifs = await journalMotifs(c.space);
  if (!seq.is(t)) return;
  d.set_id = setId;
  const r = d.recommendation;
  const dec = j && !j.error ? decisionHtml(c, d, r, j, motifs) : { html: `<p class="small muted">Suivi indisponible : ${esc(j?.error?.message || "journal illisible")}</p>`, cur: null };
  box.removeAttribute("aria-busy");
  const H = `h${(nav?.level === 1 ? 1 : 2) + 1}`;          // titres des sections : un niveau sous celui de la fiche
  box.innerHTML = `${headHtml(c, ref, d, nav)}
    ${decisionStateHtml(c, d)}
    ${kpiStripHtml(d)}
    <section class="fi-sec" aria-labelledby="fi-why"><${H} id="fi-why">Pourquoi cette référence</${H}>${whyHtml(c, d, follow)}</section>
    <section class="fi-sec" aria-labelledby="fi-risk"><${H} id="fi-risk">Quel risque</${H}>${riskHtml(d)}${projectionHtml(d)}</section>
    <section class="fi-sec" aria-labelledby="fi-info"><${H} id="fi-info">Ce qui est connu</${H}>${infoHtml(c, d)}</section>
    <section class="fi-sec" aria-labelledby="fi-prop"><${H} id="fi-prop">Ce que propose Horizon</${H}>${proposalHtml(c, d)}</section>
    <section class="fi-sec" aria-labelledby="fi-sim"><${H} id="fi-sim">Simuler une hypothèse</${H}>${decisionState(d, false).usable || !r ? "" : '<p class="small fi-sim-old">Simulation à partir d\'un calcul qui ne décrit pas aujourd\'hui : elle illustre une hypothèse, pas la situation actuelle.</p>'}${simulatorHtml(c, r)}</section>
    <section class="fi-sec" aria-labelledby="fi-dec"><${H} id="fi-dec">Votre décision et son suivi</${H}>${dec.html}
      <p class="xs muted">Suivi attendu : votre déclaration est rapprochée des commandes et réceptions importées ensuite ; les relevés de stock montrent ce qui s'est réellement passé. Une déclaration n'est pas une preuve de commande.</p></section>
    ${c.expert ? expertHtml(d) : ""}`;
  wireNav(box, nav);
  let minimum = null;
  const draw = (scenario) => drawProjection($("[aria-labelledby=fi-risk]", box) || box, d, { scenario, minimum });
  draw(null);
  wireSimulator(box, c, d, r, (days, min) => { minimum = min; draw(days); });
  wireDecision(box, c, dec.cur, { reload: () => renderItem(box, c, ref, { nav, follow, setId, onDecided }),
    onDone: () => (onDecided ? onDecided(ref) : renderItem(box, c, ref, { nav, follow, setId, onDecided })) });
  const vb = $('[data-act="verify"]', box);
  vb?.addEventListener("click", async () => {
    const out = $("#stk-verify", box);
    vb.disabled = true;
    try {
      const sets = await api.inv.recommendations(c.space);
      await api.inv.verify(c.space, { set_id: sets.set?.set_id, series_key: r.series_key, digest: r.digest });
      out.innerHTML = `<span class="badge good">À jour</span> empreinte vérifiée par le serveur.`;
    } catch (e) {
      out.innerHTML = `<span class="badge serious">Refusée</span> ${esc(e.message)}`;
    } finally { vb.disabled = false; }
  });
  $("[data-goto-dec]", box)?.addEventListener("click", (e) => {
    e.preventDefault();
    const sec = $("[aria-labelledby=fi-dec]", box);
    sec?.scrollIntoView({ block: "start" });
    const h = $("#fi-dec", box); if (h) { h.tabIndex = -1; h.focus({ preventScroll: true }); }
  });
  $("[data-entry-link]", box)?.addEventListener("click", () => {
    try { sessionStorage.setItem("horizon.stkReturn", JSON.stringify({ from: refKey(ref.store, ref.product), hash: location.hash })); } catch { /* */ }
  });
}

// ---------------------------------------------------------------- 1. de quoi il s'agit
function headHtml(c, ref, d, nav) {
  const it = d?.item || {};
  const r = d?.recommendation;
  const fresh = d?.stale?.freshness;
  const id = identity({ code: ref.product, store: ref.store, catalog: d?.catalog_item, labels: d?.labels });   // M06-L11
  const navHtml = nav ? `<nav class="fi-nav" aria-label="Parcourir la file">
      ${nav.onBack ? `<button class="btn ghost sm fi-back" type="button" data-fi-back>${icon("left")}${esc(nav.backLabel || "Retour à la file")}</button>` : ""}
      ${nav.onPrev || nav.onNext ? `<span class="fi-step">
        <button class="btn ghost sm icon" type="button" data-fi-prev ${nav.onPrev ? "" : "disabled"} aria-label="Référence précédente" title="Référence précédente (K)">${icon("left")}</button>
        <span class="small num" aria-live="polite">${nav.rank ? `${num(nav.rank, 0)} sur ${num(nav.total, 0)}` : ""}</span>
        <button class="btn ghost sm icon" type="button" data-fi-next ${nav.onNext ? "" : "disabled"} aria-label="Référence suivante" title="Référence suivante (J)">${icon("right")}</button></span>` : ""}
    </nav>` : "";
  return `${navHtml}<header class="fi-head">
    <h${nav?.level === 1 ? 1 : 2} id="fi-title" tabindex="-1">${esc(id.title)}</h${nav?.level === 1 ? 1 : 2}>
    <p class="fi-sub">${id.codeShown ? `<span class="fi-code" translate="no" title="Code exact de la référence">${esc(id.code)}</span> · ` : ""}${esc(id.store)}${it.unit ? ` · unité : ${esc(unitWord(1, it.unit))}` : d ? " · unité inconnue" : ""}${r?.supplier_id ? ` · fournisseur ${esc(r.supplier_id)}` : d ? " · fournisseur non déterminé" : ""}</p>
    ${d ? `<dl class="fi-facts">
      <div><dt>Décision au</dt><dd>${d.reference_date ? date(d.reference_date) : "—"}</dd></div>
      <div><dt>Dernier relevé</dt><dd>${it.snapshot_date ? `${date(it.snapshot_date)}${it.snapshot_age_days != null ? ` <span class="muted">(${plur(it.snapshot_age_days, "jour")} avant)</span>` : ""}` : '<span class="muted">aucun</span>'}</dd></div>
      <div><dt>Recommandation</dt><dd>${fresh ? `<span class="tag ${fresh.status === "actuelle" ? "good" : "warning"}">${esc({ actuelle: "du jour", historique: "historique", perimee: "périmée" }[fresh.status] || fresh.status)}</span>` : r ? "" : '<span class="muted">non calculée</span>'}</dd></div>
      <div><dt>Niveau${fresh && fresh.status !== "actuelle" ? " au moment du calcul" : ""}</dt><dd>${r ? `<span class="badge ${fresh && fresh.status !== "actuelle" ? "info" : LEVELS[r.level]?.cls || "info"}">${esc(r.level)}</span> ${esc(LEVELS[r.level]?.name || r.level_text || "")}` : '<span class="muted">—</span>'}</dd></div>
    </dl>` : ""}
  </header>`;
}

function wireNav(box, nav) {
  if (!nav) return;
  $("[data-fi-back]", box)?.addEventListener("click", () => nav.onBack?.());
  $("[data-fi-prev]", box)?.addEventListener("click", () => nav.onPrev?.());
  $("[data-fi-next]", box)?.addEventListener("click", () => nav.onNext?.());
}

// ---------------------------------------------------------------- niveau 1 : situation décisionnelle
// M06-L10-BIS (lot C) : avant toute quantité, la fiche dit si la proposition décrit aujourd'hui, si une décision peut
// s'appuyer dessus, l'action suivante autorisée et la raison principale. Une proposition périmée ou historique n'est
// jamais présentée comme exécutable (son niveau A éventuel est daté « au moment du calcul ») ; rien n'est commandé.
export function decisionState(d, canWrite) {
  const r = d.recommendation, f = d.stale?.freshness, st = f?.status || (d.stale?.stale ? "perimee" : r ? "actuelle" : null);
  const reason = r?.primary_reason?.text || "";       // jamais le niveau d'un calcul périmé présenté comme une raison
  if (!r) return { tone: "info", title: "Aucune recommandation calculée : la décision reste entièrement humaine", usable: false,
    text: "Aucune quantité n'est proposée pour cette référence.", action: canWrite ? "prep" : null, reason: "" };
  if (st === "perimee") return { tone: "warning", title: "Proposition périmée : elle ne peut plus servir de décision aujourd'hui", usable: false,
    text: f?.message || (d.stale?.changes || []).join(", "), action: canWrite ? "recalc" : null, reason };
  if (st === "historique") return { tone: "warning", title: `Consultation historique : situation au ${date(d.reference_date)}, pas celle d'aujourd'hui`, usable: false,
    text: f?.message || "", action: null, reason };
  const L = { A: "Quantité proposée à vérifier avant toute commande", B: "Quantité indicative, à confirmer par une personne",
    C: "Décision humaine : aucune quantité proposée" }[r.level] || "Proposition du jour";
  return { tone: r.level === "A" ? "good" : r.level === "B" ? "warning" : "serious", title: L, usable: true, text: "", action: canWrite ? "decide" : "read", reason };
}

function decisionStateHtml(c, d) {
  const s = decisionState(d, c.canWrite);
  const act = { recalc: `<a class="btn sm" href="${c.href("stocks", { tab: "apercu" })}">${icon("refresh")}Recalculer depuis la situation des stocks</a>`,
    prep: `<a class="btn sm" href="${c.href("stocks", { tab: "preparation" })}">Voir ce qui manque pour calculer</a>`,
    decide: '<button type="button" class="btn sm primary" data-goto-dec>Vérifier puis déclarer votre décision</button>',
    read: '<span class="small muted">Consultation seule : votre rôle ne permet pas d\'enregistrer une décision.</span>' }[s.action] || "";
  return `<section class="fi-state ${s.tone}${s.usable ? "" : " unusable"}" aria-label="Situation décisionnelle" data-decision-state="${s.usable ? "utilisable" : "non-utilisable"}">
    ${icon(s.usable ? (s.tone === "good" ? "check" : "info") : "warning")}
    <div class="fi-state-b"><b>${esc(s.title)}</b>${s.text ? `<div class="small">${esc(s.text)}</div>` : ""}
      ${s.reason ? `<div class="small"><span class="muted">${s.usable ? "Raison principale" : "Raison principale au moment du calcul"} :</span> ${esc(s.reason)}</div>` : ""}
      ${act ? `<div class="fi-state-a">${act}</div>` : ""}</div></section>`;
}

// ---------------------------------------------------------------- niveau 2 : indicateurs opérationnels
function kpiStripHtml(d) {
  const it = d.item, r = d.recommendation, unit = it.unit;
  const phys = (it.stock || {}).final || (it.stock || {}).physique;
  const risk = r?.risk_before_receipt;
  const usable = decisionState(d, false).usable;
  const qn = r?.quantities;
  const prop = r && r.level === "A" && r.situation === "proposition_calculee" ? qn?.proposal : null;
  const cells = [
    ["Disponible", isNum(it.available) ? qty(it.available, unit) : '<span class="muted">inconnu</span>'],
    ["Stock physique", phys ? qty(phys.quantity, phys.unit || unit) : '<span class="muted">inconnu</span>'],
    ["Réservé", isNum(it.reserved) ? qty(it.reserved, unit) : '<span class="muted">inconnu</span>'],
    ["Prochaine réception", it.next_receipt ? date(it.next_receipt) : it.late_orders ? '<span class="tag serious">en retard</span>' : it.open_orders ? '<span class="muted">date inconnue</span>' : '<span class="muted">aucune</span>'],
    ["Manque projeté", risk?.measured ? (risk.projected_shortfall ? qty(risk.projected_shortfall, unit) : "aucun") : '<span class="muted">non mesuré</span>'],
    ["Première rupture", it.first_risk_date ? date(it.first_risk_date) : r?.projection_days ? "aucune projetée" : '<span class="muted">non évaluée</span>'],
    // UX-137 : sans proposition (B, C), l'indicateur ne s'appelle jamais « Quantité proposée »
    [prop == null ? "Quantité" : usable ? "Quantité proposée" : "Quantité (calcul non utilisable)", prop != null ? (usable ? `<b>${qty(prop, unit)}</b>` : `<span class="fi-old">${qty(prop, unit)}</span>`) : '<span class="muted">aucune proposée</span>'],
  ];
  return `<dl class="fi-kpis" aria-label="Indicateurs de la référence">${cells.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${v}</dd></div>`).join("")}</dl>`;
}

// ---------------------------------------------------------------- 2. pourquoi
function whyHtml(c, d, follow) {
  const it = d.item, r = d.recommendation;
  const then = decisionState(d, false).usable ? "" : '<span class="muted">Au moment du calcul : </span>';
  const flags = FLAG_ORDER.filter((f) => (it.flags || []).includes(f));
  const L = r ? LEVELS[r.level] : null;
  return `<ul class="fi-flags">${flags.length ? flags.map((f) => `<li class="tag ${flagTone(f)}">${esc(flagLabel(f))}</li>`).join("") : '<li class="muted small">Aucune situation signalée par les règles publiées.</li>'}</ul>
    ${r ? `<p class="small">${then}<b>${esc(r.situation_text || "")}</b>${L ? ` — ${esc(L.text)}` : ""}</p>` : `<p class="small">Recommandation non calculée pour cette référence.</p>`}
    ${r?.primary_reason ? `<p class="small">Motif principal : ${esc(r.primary_reason.text)}</p>` : ""}
    ${follow ? `<p class="xs muted" data-follow="${esc(follow)}">Suivi : ${esc(FOLLOW[follow] || follow)}. Ouvrir cette fiche ne la marque pas comme traitée.</p>` : ""}`;
}

// ---------------------------------------------------------------- 3. risque
function riskHtml(d) {
  const it = d.item, r = d.recommendation, unit = it.unit;
  const risk = r?.risk_before_receipt;
  let txt;
  if (risk && risk.measured) {
    txt = risk.projected_shortfall
      ? `Manque projeté de <b>${qty(risk.projected_shortfall, unit)}</b> avant le ${date(risk.until)}${risk.first_date ? `, dès le ${date(risk.first_date)}` : ""} : une commande passée aujourd'hui n'arriverait pas à temps.`
      : `Aucun manque projeté avant le ${date(risk.until)} (délai d'une commande passée aujourd'hui).`;
  } else txt = r ? "Risque avant réception non mesuré : projection indisponible." : "Risque non évalué : recommandations non calculées.";
  const first = it.first_risk_date ? `Première rupture projetée : <b>${date(it.first_risk_date)}</b>${isNum(it.coverage_days) ? (it.coverage_days <= 0 ? " (dès aujourd'hui)" : ` (dans ${plur(it.coverage_days, "jour")})`) : ""}.` : r?.projection_days ? "Aucune rupture projetée sur la période calculée." : "";
  return `<p class="small fi-risk">${txt} ${first}</p>`;
}

// ---------------------------------------------------------------- 4. ce qui est connu
function infoHtml(c, d) {
  const it = d.item, r = d.recommendation, unit = it.unit, pj = r?.projection || {};
  const meas = it.stock || {};
  const phys = meas.final || meas.physique;
  const days = r?.projection_days || [];
  const receipts = days.filter((x) => (x.receipts_confirmed || 0) > 0 || (x.receipts_planned || 0) > 0);
  const uncertain = (d.orders || []).filter((o) => ["ouverte", "partiellement_recue"].includes(o.status) && (!o.expected_receipt_date || (d.reference_date && o.expected_receipt_date < d.reference_date)));
  // motifs du calcul et manques de la fiche : un même code n'apparaît qu'une fois (les deux listes se recouvrent)
  const missing = [...new Map([...(r?.reasons || []).filter((x) => x.missing), ...(d.missing || [])]
    .map((x) => [x.code || x.text, x])).values()];
  const entry = c.canWrite ? `<a class="small" data-entry-link href="${c.href("stocks", { tab: "preparation", form: "stock_snapshot", from: refKey(it.store_id, it.product_id) })}">${icon("plus")}Saisir un relevé pour cette référence</a>` : "";
  return `<dl class="dl fi-stock">
      <dt>Stock physique</dt><dd>${phys ? `${qty(phys.quantity, phys.unit || unit)} <span class="xs muted">relevé du ${date(phys.date)}</span>` : '<span class="muted">inconnu</span>'}</dd>
      <dt>Disponible</dt><dd>${qty(it.available, unit)}${it.available_measure ? ` <span class="xs muted">(${esc(measureLabel(it.available_measure))}, relevé du ${date(it.snapshot_date)})</span>` : ' <span class="xs muted">aucun relevé importé ou saisi</span>'}${isNum(it.available) && it.available < 0 ? ' <span class="tag serious">relevé négatif</span>' : ""}</dd>
      <dt>Réservé</dt><dd>${qty(it.reserved, unit)}</dd>
      <dt>En transit</dt><dd>${qty(it.in_transit, unit)}</dd>
      <dt>Commandes ouvertes</dt><dd>${isNum(it.open_orders) ? plur(it.open_orders, "ligne") : '<span class="muted">inconnu</span>'}${it.on_order != null ? ` · reste à recevoir ${qty(it.on_order, unit)}` : it.open_orders ? " · reste à recevoir inconnu" : ""}${it.late_orders ? ` · <span class="tag serious">${num(it.late_orders, 0)} en retard</span>` : ""}</dd>
      <dt>Position de stock</dt><dd>${isNum(pj.inventory_position) ? `${qty(pj.inventory_position, unit)} <span class="xs muted">(vendable + commandes connues ; ce n'est pas le disponible)</span>` : '<span class="muted">non calculée</span>'}</dd>
      <dt>Réceptions attendues</dt><dd>${receipts.length ? `<ul class="plain">${receipts.map((x) => `<li>${date(x.date)} : ${x.receipts_confirmed > 0 ? `${qty(x.receipts_confirmed, unit)} confirmée${x.receipts_confirmed >= 2 ? "s" : ""}` : ""}${x.receipts_confirmed > 0 && x.receipts_planned > 0 ? " ; " : ""}${x.receipts_planned > 0 ? `${qty(x.receipts_planned, unit)} prévue${x.receipts_planned >= 2 ? "s" : ""}` : ""}</li>`).join("")}</ul>` : '<span class="muted">aucune sur la période projetée</span>'}
        ${uncertain.length ? `<div class="small"><span class="tag warning">${plur(uncertain.length, "réception")} incertaine${uncertain.length >= 2 ? "s" : ""}</span> en retard ou sans date prévue (détail ci-dessous)</div>` : ""}</dd>
      <dt>Prochaine réception</dt><dd>${it.next_receipt ? date(it.next_receipt) : it.late_orders ? '<span class="muted">attendue, en retard</span>' : it.open_orders ? '<span class="muted">date inconnue</span>' : '<span class="muted">aucune commande connue</span>'}</dd>
      <dt>Péremption</dt><dd>${it.lots_expiring_soon == null ? '<span class="muted">non renseignée</span>' : `${plur(it.lots_expiring_soon, "lot")} dans les 7 jours`}</dd>
      <dt>Relevé</dt><dd>${esc(STOCK_FRESH[it.stock_freshness] || "—")}</dd>
    </dl>
    ${entry}
    <details ${missing.length ? "open " : ""}class="fi-missing"><summary>Ce que le système ignore (${missing.length})</summary>${missing.length ? missing.map(reasonHtml(c)).join("") : '<p class="small">Aucune information manquante signalée pour cette référence.</p>'}</details>
    ${(d.orders || []).length ? `<details><summary>Commandes fournisseurs (${num(d.orders.length, 0)})</summary><div class="table-wrap"><table class="t"><caption class="sr-only">Commandes fournisseurs de la référence</caption>
      <thead><tr><th scope="col">Commande</th><th scope="col">Fournisseur</th><th scope="col" class="r">Commandé</th><th scope="col" class="r">Reçu</th><th scope="col" class="r">Reste</th><th scope="col">Prévue le</th><th scope="col">Statut</th></tr></thead>
      <tbody>${d.orders.map((o) => `<tr><th scope="row" class="mono">${esc(o.order_id)}/${esc(o.line_id)}</th><td>${esc(o.supplier_id || "")}</td>
        <td class="r">${qty(o.ordered_quantity, unit)}</td><td class="r">${qty(o.received, unit)}</td><td class="r">${qty(o.remaining, unit)}</td>
        <td>${o.expected_receipt_date ? date(o.expected_receipt_date) : '<span class="muted">inconnue</span>'}</td><td>${esc(orderStatus(o.status || ""))}</td></tr>`).join("")}</tbody></table></div></details>` : ""}
    ${(d.snapshots || []).length ? `<details><summary>Relevés de stock (${num(d.snapshots.length, 0)})</summary><div class="table-wrap"><table class="t"><caption class="sr-only">Relevés de stock de la référence</caption>
      <thead><tr><th scope="col">Date</th><th scope="col">Mesure</th><th scope="col" class="r">Quantité</th><th scope="col">Connu le</th><th scope="col">Origine</th></tr></thead>
      <tbody>${d.snapshots.slice(-60).reverse().map((x) => `<tr><th scope="row">${date(x.date)}</th><td>${esc(measureLabel(x.measure))}</td><td class="r">${qty(x.quantity, x.unit)}</td>
        <td class="xs">${esc(dateTime(x.known_at))}</td><td class="xs">${esc(x.source || "")}</td></tr>`).join("")}</tbody></table></div></details>` : ""}`;
}

// ---------------------------------------------------------------- 5. proposition
function proposalHtml(c, d) {
  const r = d.recommendation, unit = d.item.unit;
  if (!r) return `<p class="small">Aucune recommandation pour cette référence : la décision reste entièrement humaine.</p>`;
  const L = LEVELS[r.level] || {};
  const qn = r.quantities;
  const proposal = r.level === "A" && r.situation === "proposition_calculee" ? qn?.proposal : null;
  const quantities = qn ? `<dl class="dl">
      <dt>Besoin théorique</dt><dd>${qtyWhy(qn, "theoretical_need", unit)}</dd>
      <dt>Quantités commandables</dt><dd>${admissibleHtml(qn, unit)}</dd>
      <dt>${r.level === "A" ? "Quantité proposée" : "Quantité indicative"}</dt><dd>${proposal != null ? `<b>${qty(proposal, unit)}</b>` : qn.proposal != null && r.level !== "C" ? `${qty(qn.proposal, unit)} <span class="xs muted">(hypothèse, non qualifiée)</span>` : '<span class="muted">aucune quantité proposée</span>'}</dd>
      ${qn.excess != null ? `<dt>Excédent dû au conditionnement</dt><dd>${qty(qn.excess, unit)}</dd>` : ""}
      ${qn.deficit != null ? `<dt>Déficit de l'alternative inférieure</dt><dd>${qty(qn.deficit, unit)}</dd>` : ""}
    </dl>${typeof qn.question === "string" ? `<p class="small"><b>Question :</b> ${esc(qn.question)}</p>` : ""}` : "";
  // M06-L07 : motifs serveur joints par « ; » après un point final (« Stock actuel inconnu.; … ») : ponctuation
  // corrigée à l'affichage seulement (le texte du moteur M05 n'est pas modifié)
  const expl = (r.explanation || []).map((x) => (typeof x === "string" ? x : x.text)).filter(Boolean).map(tidyJoin);
  const verify = c.canWrite && r.digest ? `<p><button class="btn sm" type="button" data-act="verify">${icon("check")}Vérifier que cette proposition est à jour</button> <span class="small" id="stk-verify" role="status" aria-live="polite"></span></p>` : "";
  return `<p class="small"><span class="badge ${L.cls || "info"}">${esc(r.level)}</span> <b>${esc(L.name || r.level_text)}</b> — ${esc(L.text || "")}</p>
    ${quantities}
    ${promoHtml(r, c)}
    <details ${expl.length ? "open" : ""}><summary>Pourquoi cette quantité</summary><ul class="small">${expl.map((x) => `<li>${esc(x)}</li>`).join("") || "<li>Aucune quantité calculée.</li>"}</ul></details>
    <details><summary>Pourquoi cette date</summary><p class="small">Décision au ${date(d.reference_date)} ; ${leadText(r.protection)}${r.expected_arrival?.length ? ` ; arrivée attendue : ${r.expected_arrival.map(date).join(", ")}` : ""}.</p></details>
    <details><summary>Ce qui pourrait changer</summary><ul class="small">${(r.warnings || []).map((w) => `<li>${esc(w.text || w.message || "Point d'attention technique")}${c.expert && w.code ? ` <span class="xs muted mono">${esc(w.code)}</span>` : ""}</li>`).join("") || "<li>Une nouvelle prévision, un nouveau relevé ou une réception modifient le calcul : il est alors signalé périmé.</li>"}</ul></details>
    <p class="xs muted">Aide à la décision : rien n'est transmis à un fournisseur. Un niveau A dit que le calcul est techniquement possible ; ce n'est pas une garantie commerciale.</p>${verify}`;
}

// ---------------------------------------------------------------- lecture experte
function expertHtml(d) {
  const r = d.recommendation;
  if (!r) return "";
  const p = r.protection || {}, ch = r.chain || {}, cons = r.constraints || {}, fe = r.feasibility || {};
  const v = (x) => (x == null || x === "" ? '<span class="muted">—</span>' : esc(typeof x === "object" ? JSON.stringify(x) : String(x)));
  return `<details class="fi-expert" data-expert><summary>Lecture experte</summary>
    <dl class="dl small">
      <dt>Niveau / situation</dt><dd>${v(r.level)} · ${v(r.situation)} · exécutable : ${v(r.executable)}</dd>
      <dt>Politique</dt><dd>${v(r.policy)}</dd>
      <dt>Délai</dt><dd>${v(p.lead_days ?? p.lead_days_values)} (${v(p.lead_source)}, ${v(p.lead_unit)})</dd>
      <dt>Protection</dt><dd>durées ${v(p.durations)} · stock cible ${v(p.target_stock)} · portée ${v(p.scope)}</dd>
      <dt>Qualification / étalonnage</dt><dd>${v(ch.qualification)} · cible ${v(ch.target)} · contrôle n = ${v(ch.control_n)}, couverture ${v(ch.control_coverage)}</dd>
      <dt>Z1 / reprise / régime</dt><dd>${v(ch.z1)} · ${v(ch.reprise)} · ${v(ch.regime)}</dd>
      <dt>Contraintes</dt><dd>${v(cons)}</dd>
      <dt>Faisabilité</dt><dd>${v(fe)}</dd>
      <dt>Contrat M04 → M05</dt><dd>${v(r.contract_m04)}</dd>
      <dt>Projection</dt><dd>${v(r.projection)}</dd>
      <dt>Empreinte</dt><dd class="mono">${v(r.digest)}</dd>
    </dl></details>`;
}

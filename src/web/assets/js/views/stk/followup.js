// M06-L05 : Suivi des décisions (journal M05, L10-E) et Fournisseurs. Repris sans changement de règle ; chaque ligne
// ouvre la fiche unique de la référence (paramètre `p`), la liste et ses filtres restent en place derrière elle.
import { api } from "../../api.js";
import { $, $$, date, empty, esc, icon, num, skeleton, storeName } from "../../ui.js";
import { LEVELS, RECON } from "../../motifs.js";
import { clean, levelBadge, plur, qty } from "./common.js";
import { refKey } from "../../stock_queue.js";

const LEVEL = LEVELS;
const RECON_TEXT = RECON;
// ---------------------------------------------------------------- suivi des décisions (L10-E §19)
// §18 : sous l'effectif minimal, la règle n'est pas évaluée et le dit avec la formule exacte (jamais « aucune alerte »)
const EVAL_NAME = { refus_frequents: "Refus fréquents", ruptures_frequentes: "Ruptures fréquentes" };
function evalHtml(evs) {
  const by = {};
  for (const e of evs || []) (by[e.rule] ||= []).push(e);
  const items = Object.entries(by).map(([k, l]) => {
    const no = l.filter((e) => e.result === "Non évalué — historique insuffisant.");
    const done = l.length - no.length;
    return `<li><b>${esc(EVAL_NAME[k] || k)}</b> : ${no.length ? `Non évalué — historique insuffisant. (${num(no.length, 0)} produit${no.length >= 2 ? "s" : ""})` : ""}${no.length && done ? " ; " : ""}${done ? `évalué pour ${num(done, 0)} produit${done >= 2 ? "s" : ""}` : ""}</li>`;
  });
  return items.length ? `<ul class="small" data-evaluations>${items.join("")}</ul>` : "";
}
const ALERT_KIND = { incident_operationnel: ["serious", "Incident"], qualite_donnees: ["warning", "Qualité des données"],
  information_preventive: ["info", "Information"], alerte_statistique: ["critical", "Alerte statistique"] };
export function wireMore(root) {
  $$("[data-more]", root).forEach((b) => b.addEventListener("click", () => {
    const f = b.closest("form");
    const on = f.classList.toggle("show-more");
    b.setAttribute("aria-expanded", String(on));
  }));
}
export async function followup(body, c, alive) {
  const p = c.params;
  const st = { start: p.start || "", end: p.end || "", store: p.store || "", product: p.product || "", supplier: p.supplier || "",
    status: p.status || "", level: p.level || "", profile: p.profile || "", page: Number(p.page) || 1 };
  body.innerHTML = skeleton(3);
  const flt = Object.fromEntries(Object.entries(st).filter(([k, v]) => v !== "" && k !== "page" && k !== "profile"));
  const [d, m, a] = await Promise.all([api.inv.journal(c.space, { ...clean(st), size: 50 }),
    api.inv.metrics(c.space, flt), api.inv.alerts(c.space, { store: st.store || undefined, product: st.product || undefined, supplier: st.supplier || undefined })]);
  if (!alive()) return;
  const opt = (v, l, cur) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(l)}</option>`;
  const met = (label, x, fmt = (v) => num(v * 100, 0) + " %") => `<div class="card kpi"><div class="label">${esc(label)}</div>
    <div class="value">${x.evaluated ? `<span class="num">${fmt(x.value)}</span>` : '<span class="muted small">non évalué</span>'}</div>
    <div class="foot"><span>${x.evaluated ? `n = ${num(x.n, 0)} sur ${num(x.denominator, 0)} · ${esc(x.provenance)}` : esc(x.text)}</span></div></div>`;
  const resp = m.reponses || {};
  body.innerHTML = `
    <div class="banner info">${icon("info")}<div class="small">${esc(d.note)} Ces mesures décrivent vos décisions et vos données déclarées ; elles ne mesurent pas la qualité du moteur.</div></div>
    ${d.illisibles || d.chaine_rompue ? `<div class="banner warning">${icon("warning")}<div class="small">${plur(d.illisibles, "enregistrement")} illisible${d.illisibles >= 2 ? "s" : ""} et ${plur(d.chaine_rompue, "rupture")} d'intégrité détecté${d.illisibles + d.chaine_rompue >= 2 ? "s" : ""} dans le journal : ils ne sont jamais interprétés.</div></div>` : ""}
    <div class="card"><form class="toolbar" id="stk-jf" role="search">
      <label class="small">Du <input class="input" type="date" name="start" value="${esc(st.start)}"></label>
      <label class="small">au <input class="input" type="date" name="end" value="${esc(st.end)}"></label>
      <input class="input" name="store" placeholder="Magasin" value="${esc(st.store)}" aria-label="Magasin" style="max-width:120px">
      <input class="input" name="product" placeholder="Produit" value="${esc(st.product)}" aria-label="Produit" style="max-width:140px">
      <button class="btn ghost sm stk-more-btn" type="button" data-more aria-expanded="false">${icon("plus")}Plus de filtres</button>
      <input class="input stk-secondary" name="supplier" placeholder="Fournisseur" value="${esc(st.supplier)}" aria-label="Fournisseur" style="max-width:120px">
      <select class="select" name="status" aria-label="Statut">${opt("", "Tous les statuts", st.status)}${d.statuses.map((x) => opt(x, d.status_text[x], st.status)).join("")}</select>
      <select class="select stk-secondary" name="level" aria-label="Niveau">${opt("", "Tous les niveaux", st.level)}${["A", "B", "C"].map((x) => opt(x, LEVEL[x].label, st.level)).join("")}</select>
      ${c.expert ? `<select class="select stk-secondary" name="profile" aria-label="Profil">${opt("", "Tous les profils", st.profile)}${d.profiles.map((x) => opt(x, x, st.profile)).join("")}</select>` : ""}
      <button class="btn sm" type="submit">${icon("search")}Filtrer</button>
      <a class="btn ghost sm" href="${c.href("stocks", { tab: "suivi" })}">${icon("x")}Effacer</a></form></div>
    <h2 style="margin:16px 0 8px">Vos décisions</h2>
    <div class="kpis">${met("Suivies", resp.suivie || {})}${met("Modifiées", resp.modifiee || {})}${met("Refusées", resp.refusee || {})}${met("Sans réponse", resp.sans_reponse || {})}${met("Commandes rapprochées", m.commandes_constatees || {})}</div>
    <h2 style="margin:16px 0 8px">Ce qui s'est passé ensuite</h2>
    <div class="kpis">${met("Relevés à zéro", m.frequence_rupture || {})}${met("Durée des ruptures relevées", m.duree_rupture_jours || {}, (v) => num(v, 1) + " j")}
      ${met("Délai réalisé", m.delai_realise_jours || {}, (v) => num(v, 1) + " j")}${met("Délai prévu", m.delai_prevu_jours || {}, (v) => num(v, 1) + " j")}
      ${met("Surstock", m.surstock || {})}${met("Gaspillage", m.gaspillage || {})}</div>
    <details class="small"><summary>Comment ces mesures sont calculées</summary><ul>${(m.avertissements || []).map((x) => `<li>${esc(x)}</li>`).join("")}
      <li>Une décision par produit, magasin et jour (les recalculs du même jour ne sont pas recomptés : ${num(m.reponses?.suivie?.exclusions?.recalculs_meme_jour || 0, 0)}).</li>
      <li>Relevés à zéro : part des relevés de stock finaux nuls ; une rupture entre deux relevés n'est pas vue ; une vente n'est pas une demande.</li></ul></details>
    <div class="card" style="margin-top:16px"><div class="card-head"><div><h2>Alertes</h2><div class="sub">${esc(a.note)} Règles ${esc(a.rules_version)} ; aucune action automatique.</div></div></div>
      <div class="card-body">${a.alerts.length ? `<ul class="small">${a.alerts.map((x) => `<li><span class="badge ${ALERT_KIND[x.kind]?.[0] || "info"}">${esc(ALERT_KIND[x.kind]?.[1] || x.kind)}</span> <a href="${c.href("stocks", { tab: "suivi", p: `${x.store_id}|${x.product_id}` })}">${esc(x.product_id)}</a> · ${esc(storeName(x.store_id))} — ${esc(x.message)}</li>`).join("")}</ul>` : '<p class="small muted">Aucune alerte selon les règles en vigueur.</p>'}
        <details class="xs muted"><summary>Règles et effectifs</summary><ul>${Object.entries(a.rules).map(([k, r]) => `<li><b>${esc(ALERT_KIND[r.kind]?.[1] || r.kind)}</b> : ${esc(r.rule)}${r.min_n ? ` (effectif minimal ${num(r.min_n, 0)})` : ""} — limite : ${esc(r.limit)}</li>`).join("")}</ul>
          </details>
        ${evalHtml(a.evaluations)}</div></div>
    <div class="card" style="margin-top:16px"><div class="row between" style="padding:10px 14px;border-bottom:1px solid var(--border)"><span class="small"><b>${num(d.total, 0)}</b> décision${d.total >= 2 ? "s" : ""}</span></div>
      ${d.rows.length ? `<div class="table-wrap"><table class="t stk-table"><caption class="sr-only">Journal des décisions</caption><thead><tr><th scope="col">Date</th><th scope="col">Produit</th><th scope="col">Magasin</th>
        <th scope="col">Niveau</th><th class="r" scope="col">Proposé</th><th scope="col">Votre décision</th><th class="r stk-opt" scope="col">Retenu</th><th scope="col" class="stk-opt">Commande</th></tr></thead>
        <tbody>${d.rows.map((r) => `<tr class="click" tabindex="0" data-s="${esc(r.store_id)}" data-p="${esc(r.product_id)}"><td>${date(r.decision_date)}</td>
          <td class="strong">${esc(r.product_id)}</td><td>${esc(storeName(r.store_id))}</td><td>${levelBadge(r.level)}</td>
          <td class="r">${qty(r.proposal, r.unit)}</td><td>${esc(r.status_text)}${r.motif ? ` <span class="xs muted">(${esc(d.motifs[r.motif] || r.motif)})</span>` : ""}</td>
          <td class="r stk-opt">${r.retained_quantity != null ? qty(r.retained_quantity, r.unit) : '<span class="muted">—</span>'}</td>
          <td class="stk-opt small">${esc(RECON_TEXT[r.reconciliation] || r.reconciliation)}</td></tr>`).join("")}</tbody></table></div>
        <div class="pager"><span class="small muted">Page ${num(d.page, 0)} sur ${num(d.pages, 0)}</span>
          <div class="row">${d.page > 1 ? `<a class="btn sm icon" aria-label="Page précédente" href="${c.href("stocks", { ...clean(st), tab: "suivi", page: d.page - 1 })}">${icon("left")}</a>` : ""}
          ${d.page < d.pages ? `<a class="btn sm icon" aria-label="Page suivante" href="${c.href("stocks", { ...clean(st), tab: "suivi", page: d.page + 1 })}">${icon("right")}</a>` : ""}</div></div>`
      : empty({ ic: "clock", title: "Aucune décision journalisée", text: "Les décisions sont figées à chaque calcul de recommandations ; seules des décisions réelles apparaissent ici." })}</div>`;
  wireMore(body);
  $("#stk-jf", body).addEventListener("submit", (e) => {
    e.preventDefault();
    c.go("stocks", { ...clean(Object.fromEntries(new FormData(e.target).entries())), tab: "suivi" });
  });
  $$("tr.click", body).forEach((tr) => {
    const open = () => c.setParams({ p: refKey(tr.dataset.s, tr.dataset.p) });
    tr.addEventListener("click", open);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
  });
}

// ---------------------------------------------------------------- fournisseurs
export async function suppliers(body, c, alive) {
  body.innerHTML = skeleton(2);
  const d = await api.inv.suppliers(c.space);
  if (!alive()) return;
  if (!d.suppliers.length) {
    body.innerHTML = empty({ ic: "box", title: "Aucun fournisseur connu", text: "Importez des commandes, des délais ou des contraintes de commande (Données et modèles › Stocks : imports et saisie)." });
    return;
  }
  // STK-17 / STK-21 : délais déclarés et observés côte à côte, effectifs écrits ; aucune distribution recalculée ici
  const lead = (o) => o.n === 0 ? `<span class="muted">${esc(o.statut)}</span>`
    : o.statut === "mesuré" ? `médiane ${num(o.mediane)}\u00a0j · de ${num(o.min)} à ${num(o.max)}\u00a0j <span class="xs muted">(n = ${num(o.n, 0)})</span>`
      : `de ${num(o.min)} à ${num(o.max)}\u00a0j <span class="xs muted">(n = ${num(o.n, 0)} : ${esc(o.statut)})</span>`;
  const n = (v) => (v == null ? '<span class="muted">inconnu</span>' : num(v, 0));
  const link = (s, extra, label) => `<a href="${c.href("stocks", { tab: "produits", supplier: s.supplier_id, ...extra })}">${label}</a>`;
  body.innerHTML = `<div class="card"><div class="card-head"><div><h2>Fournisseurs</h2><div class="sub">${esc(d.note)} Délais : un délai déclaré n'est pas un délai constaté.</div></div></div>
    <div class="table-wrap"><table class="t stk-sup"><caption class="sr-only">Fournisseurs : références, commandes, retards, délais et contraintes</caption><thead><tr>
      <th scope="col">Fournisseur</th><th scope="col" class="r">Références</th><th scope="col" class="r">Lignes en attente</th><th scope="col" class="r">Partielles</th>
      <th scope="col" class="r">Lignes en retard</th><th scope="col">Délai déclaré</th><th scope="col">Délai observé</th>
      <th scope="col" class="r stk-opt">Contraintes déclarées</th><th scope="col" class="r">Information manquante</th></tr></thead>
    <tbody>${d.suppliers.map((s) => `<tr><th scope="row" class="strong">${esc(s.supplier_id)}</th>
      <td class="r">${s.references ? link(s, {}, `${num(s.references, 0)}<span class="sr-only"> références de ${esc(s.supplier_id)} dans la file</span>`) : "0"}</td>
      <td class="r">${n(s.open_lines)}</td><td class="r">${n(s.partial_lines)}</td>
      <td class="r">${s.late_lines ? link(s, { flag: "retard" }, `${num(s.late_lines, 0)}<span class="sr-only"> : références en retard de ${esc(s.supplier_id)}</span>`) : n(s.late_lines)}</td>
      <td>${s.declared_lead_days ? s.declared_lead_days.map((x) => `${num(x)}\u00a0j`).join(" · ") : '<span class="muted">non déclaré</span>'}</td>
      <td class="small">${lead(s.observed_lead)}</td>
      <td class="r stk-opt">${num(s.constraints_declared || 0, 0)}</td>
      <td class="r">${s.references_missing_info ? link(s, { flag: "a_examiner" }, num(s.references_missing_info, 0)) : "0"}</td></tr>`).join("")}</tbody></table></div>
    ${d.unassigned_references ? `<p class="small" style="padding:10px 14px">${plur(d.unassigned_references, "référence")} sans fournisseur déterminé : <a href="${c.href("stocks", { tab: "preparation", form: "item_setting" })}">déclarer le fournisseur</a>.</p>` : ""}</div>`;
}

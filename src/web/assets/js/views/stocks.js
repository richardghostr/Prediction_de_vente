// Stocks et réapprovisionnement (M05-L09-C). Lecture métier progressive : que me reste-t-il, quels produits
// demandent mon attention, quand vais-je risquer une rupture, quelle action envisager.
//
// Règles : tout chiffre vient du serveur (aucune règle de décision ici) ; l'interface n'envoie jamais un niveau,
// une qualification, un quantile ni une quantité retenue ; une donnée indisponible s'affiche « inconnue »,
// jamais 0 ; aucune somme d'unités ni de devises ; un relevé réel n'est jamais confondu avec une projection.
import { api } from "../api.js";
import { stockChart } from "../charts.js";
import {
  $, $$, date, dateTime, empty, esc, exportButton, icon, num, openDrawer, skeleton, storeName, toast, toastError,
} from "../ui.js";

const TABS = [
  ["apercu", "Vue d'ensemble", "dashboard"],
  ["produits", "Produits", "table"],
  ["suivi", "Suivi des décisions", "clock"],
  ["fournisseurs", "Fournisseurs", "box"],
  ["preparation", "Préparation des données", "check"],
  ["imports", "Imports et saisie", "upload"],
];
const LEVEL = {
  A: { cls: "good", label: "A · Proposition calculée", short: "A",
    text: "Proposition calculée par le moteur, sous réserve de la qualification applicable. À vérifier avant toute commande." },
  B: { cls: "warning", label: "B · Simulation sous hypothèses", short: "B",
    text: "Le calcul repose sur des hypothèses : quantité indicative, à confirmer par une personne." },
  C: { cls: "serious", label: "C · Décision humaine", short: "C",
    text: "Le système ne peut pas proposer de quantité : une personne décide, avec les informations disponibles." },
};
const FLAG_LABEL = {
  rupture: "En rupture", rupture_avant_livraison: "Rupture avant livraison", surstock: "Surstock possible",
  retard: "Réception en retard", donnees_manquantes: "Données manquantes", peremption: "Péremption proche",
  a_examiner: "À examiner", proposition: "Proposition A",
};
const SORT_LABEL = { attention: "Priorité", produit: "Produit", magasin: "Magasin", couverture: "Couverture", niveau: "Niveau" };
const TABLE_LABEL = {
  stock_snapshot: "Relevé de stock", lead_time: "Délai fournisseur", purchase_order_line: "Commande fournisseur",
  receipt: "Réception", order_constraint: "Contrainte de commande", item_setting: "Réglage d'article",
  calendar: "Calendrier", cost: "Coût", perishability: "Péremption (lots)", promotion: "Promotion annoncée",
};

// L10-C §9 : unités en clair et accordées (1 pièce, 12 pièces, 2,5 kg) ; une unité inconnue est reprise telle quelle,
// jamais convertie ; un identifiant n'est jamais lu comme un nombre.
const UNIT_WORDS = { piece: ["pièce", "pièces"], "pièce": ["pièce", "pièces"], pieces: ["pièce", "pièces"],
  unite: ["unité", "unités"], "unité": ["unité", "unités"], carton: ["carton", "cartons"], colis: ["colis", "colis"],
  lot: ["lot", "lots"], sachet: ["sachet", "sachets"], bouteille: ["bouteille", "bouteilles"], kg: ["kg", "kg"],
  g: ["g", "g"], l: ["L", "L"], litre: ["litre", "litres"], ml: ["mL", "mL"] };
const unitWord = (v, unit) => { const w = UNIT_WORDS[String(unit).trim().toLowerCase()]; return w ? (Math.abs(v) >= 2 ? w[1] : w[0]) : String(unit); };
const qty = (v, unit) => !(typeof v === "number" && Number.isFinite(v)) ? '<span class="muted">inconnue</span>'
  : `<span class="num">${num(v)}</span>${unit ? ` <span class="muted">${esc(unitWord(v, unit))}</span>` : ""}`;
// L10-A : une valeur inconnue s'affiche avec son motif, jamais « NaN », un objet ou 0
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const qtyWhy = (qn, f, unit) => isNum(qn?.[f]) ? qty(qn[f], unit)
  : `<span class="muted">inconnue</span>${qn?.unknown?.[f] ? ` <span class="xs muted">— ${esc(qn.unknown[f])}</span>` : ""}`;
function admissibleHtml(qn, unit) {
  const vals = [qn.admissible_down, qn.admissible_up].filter(isNum);
  const uniq = [...new Set(vals)];
  const step = isNum(qn.step) ? ` <span class="xs muted">(par multiples de ${num(qn.step)})</span>`
    : ` <span class="xs muted">— ${esc(qn.unknown?.step || "pas de commande inconnu")}</span>`;
  if (!uniq.length) return `<span class="muted">non déterminées</span>${step}`;
  return uniq.map((x) => qty(x, unit)).join(" ou ") + step;
}
function leadText(p) {
  if (!p) return " ; délai inconnu";
  if (isNum(p.lead_days)) return ` ; délai de livraison retenu : ${plur(p.lead_days, "jour")}${p.lead_source ? ` (${esc(LEAD_SOURCE[p.lead_source] || p.lead_source)})` : ""}`;
  if (Array.isArray(p.lead_days_values) && p.lead_days_values.length) return ` ; délais possibles : ${p.lead_days_values.map((x) => plur(x, "jour")).join(", ")} (délais observés)`;
  return ` ; ${esc(p.lead_unknown || "délai inconnu")}`;
}
const LEAD_SOURCE = { declare: "déclaré", mesure: "mesuré sur vos commandes", hypothese: "hypothèse", scenarios_declares: "scénarios déclarés" };
const plur = (v, w) => `${num(v, Number.isInteger(v) ? 0 : 1)} ${w}${Math.abs(v) >= 2 ? "s" : ""}`;
// L10-B : promotions annoncées (déclarées, connues à la date de décision) ; jamais déduites, jamais chiffrées
function promoHtml(r, c) {
  const p = r.promotions;
  const late = p?.announced_after_decision || [];
  const lateHtml = late.length ? `<details open data-promotions-late><summary>Promotions annoncées après la date de décision (${late.length})</summary><ul class="small">${late.map((x) => `<li><b>${esc(x.description || x.promotion_id)}</b> : du ${date(x.start_date)} au ${date(x.end_date)}${x.active ? "" : " — <i>annulée</i>"}<span class="xs muted"> · connue le ${dateTime(x.known_at)}</span></li>`).join("")}</ul><p class="small">${esc(p.after_decision_note)}</p></details>` : "";
  if (!p || !p.declared?.length) return lateHtml;
  const rows = p.declared.map((x) => `<li><b>${esc(x.description || x.promotion_id)}</b> : du ${date(x.start_date)} au ${date(x.end_date)} (${esc(x.scope)})${x.active ? "" : " — <i>annulée, sans effet</i>"}${x.overlaps_closure ? " — chevauche une fermeture déclarée" : ""}<span class="xs muted"> · connue le ${dateTime(x.known_at)}</span></li>`).join("");
  const active = p.declared.some((x) => x.active);
  const nActive = p.declared.filter((x) => x.active).length;
  // L10-BIS §7 : six situations distinctes, jamais une optimisation de l'effet des promotions
  const status = `<dl class="dl small" data-promo-status>
      <dt>Annoncées et connues au moment de la décision</dt><dd>${num(nActive, 0)}${p.declared.length > nActive ? ` (et ${num(p.declared.length - nActive, 0)} annulée(s))` : ""}</dd>
      <dt>Détectées dans les ventes</dt><dd>jamais : aucune promotion n'est déduite d'un pic de ventes</dd>
      <dt>Utilisées par la prévision</dt><dd>aucune : la prévision suppose des ventes sans promotion</dd>
      <dt>Signalées seulement</dt><dd>${active ? "oui : affichées ici et dans les priorités" : "aucune promotion active"}</dd>
      <dt>Lues par le modèle</dt><dd>${p.model_reads_promotions === true ? "le modèle sait lire un plan, mais aucun ne lui est transmis" : p.model_reads_promotions === false ? "non : le modèle ignore les promotions" : "selon les modèles combinés ; aucun plan ne leur est transmis"}</dd>
      <dt>Effet sur la quantité</dt><dd>non évalué : aucune quantité n'est ajustée pour une promotion</dd></dl>`;
  return `<details open data-promotions><summary>Promotions annoncées (${p.declared.length})</summary><ul class="small">${rows}</ul>${status}
    ${active ? `<p class="small"><b>Non prise en compte par la prévision :</b> la quantité suppose des ventes sans promotion. Aucun effet de promotion n'est estimé ; une quantité supplémentaire reste votre décision.</p>` : ""}
    ${c.expert ? `<p class="xs muted">Scénario de prévision : ${esc(p.forecast_scenario)} · modèle : ${esc(p.model || "inconnu")} (${p.model_reads_promotions === true ? "sait lire un plan, non transmis : étalonnage sans plan" : p.model_reads_promotions === false ? "ne lit pas les promotions" : "selon ses membres"}) · ${esc(p.limit)}</p>` : ""}</details>${lateHtml}`;
}
const levelBadge = (lv) => lv && LEVEL[lv] ? `<span class="badge ${LEVEL[lv].cls}" title="${esc(LEVEL[lv].text)}">${esc(LEVEL[lv].short)}</span>`
  : '<span class="badge info" title="Recommandation non calculée">—</span>';
const indisponible = (motif) => `<span class="muted" title="${esc(motif || "")}">indisponible</span>`;

export async function render(el, c, alive) {
  const tab = TABS.some(([k]) => k === c.params.tab) ? c.params.tab : "apercu";
  el.innerHTML = skeleton(2);
  const s = await api.inv.summary(c.space);
  if (!alive()) return;
  el.innerHTML = `
    <div class="page-head">
      <div><h1>Stocks et réapprovisionnement</h1>
        <p>${s.reference_date ? `Situation au ${date(s.reference_date)}` : "Aucune donnée datée"} · ${esc(s.note)}</p></div>
      <div class="row wrap">
        ${exportButton(c, api.inv.exportUrl(c.space, "inventaire"), `inventaire-${c.space}.csv`, "Exporter l'inventaire")}
        ${s.recommendations && c.can?.export ? exportButton(c, api.inv.exportUrl(c.space, "recommandations"), `recommandations-${c.space}.csv`, "Exporter les recommandations") : ""}
      </div>
    </div>
    <div class="seg stk-tabs" role="tablist" aria-label="Rubriques des stocks" style="margin-bottom:16px;flex-wrap:wrap">
      ${TABS.map(([k, l, ic]) => `<a role="tab" class="${k === tab ? "on" : ""}" aria-selected="${k === tab}" href="${c.href("stocks", { tab: k })}">${icon(ic)}${esc(l)}</a>`).join("")}
    </div>
    ${recBanner(s, c)}
    <div id="stk-body"></div>`;
  wireCompute(el, c, alive);
  const body = $("#stk-body", el);
  if (tab === "apercu") overview(body, c, s);
  else if (tab === "produits") await products(body, c, alive);
  else if (tab === "suivi") await followup(body, c, alive);
  else if (tab === "fournisseurs") await suppliers(body, c, alive);
  else if (tab === "preparation") await preparation(body, c, alive, s);
  else await imports(body, c, alive);
  if (c.params.p && alive()) {
    const [store, product] = c.params.p.split("|");
    if (store && product) openItem(c, store, product);
  }
}

// ---------------------------------------------------------------- bandeau des recommandations
function recBanner(s, c) {
  const r = s.recommendations;
  const btn = c.canWrite ? `<button class="btn primary sm" data-act="compute">${icon("refresh")}${r ? "Recalculer" : "Calculer les recommandations"}</button>` : "";
  const job = `<div id="stk-job" role="status" aria-live="polite"></div>`;
  if (!s.settings?.declared) {
    return `<div class="banner warning">${icon("warning", "lg")}<div><b>Réglages de commande non déclarés.</b>
      <div class="small">${esc(s.settings?.text || "")} <a href="${c.href("stocks", { tab: "preparation" })}">Déclarer les réglages</a></div></div></div>`;
  }
  if (!r) {
    return `<div class="banner info">${icon("info", "lg")}<div class="grow"><b>Recommandations non calculées.</b>
      <div class="small">Le calcul part du modèle de prévision actif et des données de stock importées. Il ne se lance jamais seul.</div>${job}</div>${btn}</div>`;
  }
  const f = r.stale?.freshness || {};
  const st = f.status || (r.stale?.stale ? "perimee" : "historique");
  const kind = st === "actuelle" ? "info" : "warning";
  const title = { actuelle: "Décision du jour", historique: "Consultation historique", perimee: "Recommandations périmées" }[st];
  const dates = `Décision au ${date(r.decision_date)} · ventes connues jusqu'au ${f.last_sales_date ? date(f.last_sales_date) : "—"} · dernier relevé de stock : ${f.latest_stock_date ? date(f.latest_stock_date) : "aucun"} · calculé le ${dateTime(r.computed_at)}`;
  const what = st === "actuelle" ? "Ces propositions peuvent servir à préparer les commandes d'aujourd'hui, après vérification."
    : esc(f.message || "Ces recommandations ne peuvent pas servir de décision actuelle.");
  return `<div class="banner ${kind}" data-freshness="${st}">${icon(kind === "info" ? "info" : "warning", "lg")}<div class="grow">
      <b>${title}</b> <span class="small">${dates}</span>
      <div class="small">${what}</div>
      ${r.known_after_decision?.total ? `<div class="small" data-known-after><b>${num(r.known_after_decision.total, 0)} ligne${r.known_after_decision.total >= 2 ? "s" : ""} importée${r.known_after_decision.total >= 2 ? "s" : ""} après le début du jour de décision, non lue${r.known_after_decision.total >= 2 ? "s" : ""} par ce calcul.</b> ${esc(r.known_after_decision.note || "")}${(r.known_after_decision.tables || []).length ? `<ul class="xs" data-known-after-tables>${r.known_after_decision.tables.map((x) => `<li>${esc(x.label)} : ${num(x.rows, 0)} ligne${x.rows >= 2 ? "s" : ""}, la plus récente connue le ${dateTime(x.latest_known_at)} — pas encore utilisée${x.rows >= 2 ? "s" : ""}</li>`).join("")}</ul>` : ""}</div>` : ""}
      <details class="xs muted"><summary>Limites de ces propositions</summary>${esc(r.qualification_simple || "Aide à la décision : aucune commande n'est passée. Une proposition n'est pas une garantie de résultat ; elle n'a pas fait l'objet d'une validation indépendante. Elle n'est qualifiée, à titre expérimental, que pour un commerce de type supermarché.")}
      ${c.expert ? `<div>${esc(r.qualification?.texte || r.qualification || "")}</div><div>${esc(r.warning || "")}</div>` : ""}</details>${job}</div>${btn}</div>`;
}

// L10-D : calcul en tâche de fond ; progression = étapes TERMINÉES (jamais une estimation du temps restant) ;
// annulation entre deux étapes ; le jeu précédent reste affiché et consultable pendant le calcul.
function wireCompute(el, c, alive) {
  const b = $('[data-act="compute"]', el);
  const box = $("#stk-job", el);
  const show = (j) => {
    if (!box) return;
    if (!j || j.state !== "en_cours") { box.innerHTML = j && ["echec", "annule", "interrompu"].includes(j.state) ? `<div class="small" style="margin-top:6px"><span class="badge warning">${esc(j.state_text)}</span> ${esc(j.error?.message || "")}</div>` : ""; return; }
    const pct = Math.round((j.progress || 0) * 100);
    box.innerHTML = `<div class="small" style="margin-top:6px"><b>Calcul en cours</b> · étape : ${esc(j.step_text || "démarrage")} · ${num(pct, 0)} % des étapes terminées
      <progress max="100" value="${pct}" aria-label="Avancement du calcul" style="width:160px;vertical-align:middle"></progress>
      ${c.canWrite ? `<button class="btn ghost sm" data-act="cancel-job" ${j.cancel_requested ? "disabled" : ""}>${icon("x")}${j.cancel_requested ? "Annulation demandée…" : "Annuler"}</button>` : ""}
      <div class="xs muted">Les recommandations affichées restent celles du calcul précédent jusqu'à la fin.</div></div>`;
    const cb = $('[data-act="cancel-job"]', box);
    if (cb) cb.addEventListener("click", async () => { cb.disabled = true; try { await api.inv.cancelJob(c.space); } catch (e) { toastError(e, "annuler le calcul"); } });
  };
  const poll = async () => {
    let j = null;
    try { j = (await api.inv.job(c.space)).job; } catch { return; }
    if (!alive()) return;
    show(j);
    if (j && j.state === "en_cours") { if (b) b.disabled = true; setTimeout(poll, 1500); return; }
    if (j && j.state === "termine" && b && b.dataset.started) {
      toast("Recommandations calculées", `jeu ${j.set_id || ""}`, 4200, "good");
      c.refresh ? c.refresh() : location.reload();
    }
    if (b) { b.disabled = false; }
  };
  poll();
  if (!b) return;
  b.addEventListener("click", async () => {
    b.disabled = true;                                     // double clic : le serveur renvoie la même tâche
    b.dataset.started = "1";
    try {
      const j = await api.inv.computeBackground(c.space);
      show(j);
      setTimeout(poll, 800);
    } catch (e) {
      toastError(e, "calculer les recommandations");
      b.disabled = false;
      b.innerHTML = `${icon("refresh")}Réessayer`;
    }
  });
}

// ---------------------------------------------------------------- vue d'ensemble
function overview(body, c, s) {
  const card = (k) => {
    const v = k.unavailable ? indisponible(k.unavailable) : `<span class="num">${num(k.value, 0)}</span>`;
    const inner = `<div class="label">${esc(k.label)}</div><div class="value">${v}</div>
      <div class="foot"><span>${k.unavailable ? esc(k.unavailable) : `sur ${num(k.perimeter, 0)} référence(s)`}${k.date ? ` · au ${date(k.date)}` : ""}</span></div>`;
    return k.flag && !k.unavailable ? `<a class="card kpi stk-kpi" href="${c.href("stocks", { tab: "produits", flag: k.flag })}" style="text-decoration:none;color:inherit">${inner}</a>`
      : `<div class="card kpi">${inner}</div>`;
  };
  const lv = s.levels || {};
  const q = s.quality || {};
  body.innerHTML = `
    ${prioritiesHtml(s, c)}
    <div class="kpis">${s.indicators.map(card).join("")}</div>
    <div class="grid g-2">
      <div class="card"><div class="card-head"><div><h2>Que signifient les niveaux ?</h2><div class="sub">Aucun score : un niveau dit ce que vous pouvez faire du résultat</div></div></div>
        <div class="card-body stack">${Object.entries(LEVEL).map(([k, v]) => `
          <div class="row" style="gap:10px;align-items:flex-start"><span class="badge ${v.cls}">${k}</span>
            <div class="grow"><b>${esc(v.label.slice(4))}</b> · <span class="num">${num(lv[k] || 0, 0)}</span> produit(s)
              <div class="small muted">${esc(v.text)}</div>
              <a class="small" href="${c.href("stocks", { tab: "produits", level: k })}">Voir ces produits</a></div></div>`).join("")}
        </div></div>
      <div class="card"><div class="card-head"><div><h2>Qualité des données</h2><div class="sub">Ce qui est connu, sans rien inventer</div></div></div>
        <div class="card-body"><dl class="dl">
          <dt>Références suivies</dt><dd class="num">${num(q.total || 0, 0)}</dd>
          <dt>Avec un relevé de stock</dt><dd class="num">${num(q.stock_connu || 0, 0)}</dd>
          <dt>Avec une recommandation</dt><dd class="num">${num(q.recommandation_calculee || 0, 0)}</dd>
          <dt>Sans relevé de stock</dt><dd class="num">${num(q.donnees_manquantes || 0, 0)}</dd>
        </dl>
        <p class="small">${esc(s.settings?.text || "")}</p>
        <a class="btn sm" href="${c.href("stocks", { tab: "preparation" })}">${icon("check")}Ce qu'il manque et comment le compléter</a></div></div>
    </div>`;
}

// L10-C §8 : « Vos priorités aujourd'hui » — règles fixes publiées par le serveur, aucun score ; un produit n'apparaît
// qu'une fois ; chaque ligne mène à la fiche ou à la liste filtrée.
function prioritiesHtml(s, c) {
  const p = s.priorities;
  if (!p) return "";
  const cats = p.categories.filter((x) => x.count > 0);
  const hist = p.actionable === false ? `<div class="small"><span class="badge warning">Consultation historique</span> ces priorités décrivent la date de décision du jeu, pas aujourd'hui.</div>` : "";
  return `<div class="card" style="margin-bottom:16px" data-priorities><div class="card-head"><div><h2>Vos priorités aujourd'hui</h2>
      <div class="sub">${cats.length ? `${num(p.total, 0)} produit(s) à regarder, dans cet ordre` : "Aucune situation prioritaire selon les règles ci-dessous"}</div></div></div>
    <div class="card-body stack">${hist}
      ${cats.map((x) => `<div><div class="row between wrap"><b>${esc(x.title)} · <span class="num">${num(x.count, 0)}</span></b>
          <a class="small" href="${c.href("stocks", { tab: "produits", flag: x.key })}">Voir la liste</a></div>
        <ul class="small stk-links" style="margin:4px 0 0 18px">${x.items.map((it) => `<li><a href="${c.href("stocks", { tab: "produits", flag: x.key, p: `${it.store_id}|${it.product_id}` })}">${esc(it.product_id)}</a> · ${esc(storeName(it.store_id))}${it.also.length ? ` <span class="xs muted">(aussi : ${it.also.map((f) => esc(FLAG_LABEL[f] || f)).join(", ")})</span>` : ""}</li>`).join("")}
          ${x.count > x.items.length ? `<li class="muted">et ${num(x.count - x.items.length, 0)} autre(s)</li>` : ""}</ul></div>`).join("")}
      <details class="xs muted"><summary>Règles utilisées</summary><ol>${p.categories.map((x) => `<li><b>${esc(x.title)}</b> : ${esc(x.rule)}</li>`).join("")}</ol><p>${esc(p.note)}</p></details>
    </div></div>`;
}

// ---------------------------------------------------------------- produits
async function products(body, c, alive) {
  const p = c.params;
  const st = { q: p.q || "", store: p.store || "", supplier: p.supplier || "", level: p.level || "", flag: p.flag || "",
    sort: p.sort || "attention", page: Number(p.page) || 1 };
  body.innerHTML = skeleton(3);
  const d = await api.inv.items(c.space, { ...st, size: 50 });
  if (!alive()) return;
  const opt = (v, l, cur) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(l)}</option>`;
  body.innerHTML = `
    <div class="card">
      <form class="toolbar" id="stk-filters" role="search">
        <div class="search grow" style="max-width:300px">${icon("search")}<input class="input" name="q" placeholder="Rechercher un produit ou un magasin…" value="${esc(st.q)}" aria-label="Rechercher"></div>
        <input type="hidden" name="store" value="${esc(st.store)}">
        <button class="btn ghost sm stk-more-btn" type="button" data-more aria-expanded="false">${icon("plus")}Plus de filtres</button>
        <select class="select stk-secondary" name="supplier" aria-label="Fournisseur">${opt("", "Tous les fournisseurs", st.supplier)}${d.facets.suppliers.map((x) => opt(x, x, st.supplier)).join("")}</select>
        <select class="select" name="level" aria-label="Niveau">${opt("", "Tous les niveaux", st.level)}${["A", "B", "C"].map((x) => opt(x, LEVEL[x].label, st.level)).join("")}${opt("aucun", "Non calculé", st.level)}</select>
        <select class="select stk-secondary" name="flag" aria-label="Situation">${opt("", "Toutes les situations", st.flag)}${d.flags.map((x) => opt(x, FLAG_LABEL[x] || x, st.flag)).join("")}</select>
        <select class="select stk-secondary" name="sort" aria-label="Trier par">${d.sorts.map((x) => opt(x, "Tri : " + (SORT_LABEL[x] || x), st.sort)).join("")}</select>
        <button class="btn sm" type="submit">${icon("search")}Filtrer</button>
        <a class="btn ghost sm" href="${c.href("stocks", st.store ? { tab: "produits", store: st.store } : { tab: "produits" })}">${icon("x")}Effacer</a>
      </form>
      <div class="row between" style="padding:10px 14px;border-bottom:1px solid var(--border)">
        <span class="small"><b>${num(d.total, 0)}</b> produit(s)${d.reference_date ? ` · situation au ${date(d.reference_date)}` : ""}</span>
        <span class="xs muted">Couverture : jours avant la première rupture projetée (si calculée). Aucune quantité n'est additionnée entre produits.</span>
      </div>
      ${d.rows.length ? `<div class="table-wrap"><table class="t stk-table"><caption class="sr-only">Produits : stock, risque et proposition</caption>
        <thead><tr><th scope="col">Produit</th><th scope="col">Magasin</th><th class="r" scope="col">Disponible</th>
          <th class="r stk-opt" scope="col">Réservé</th><th class="r stk-opt" scope="col">En transit</th>
          <th scope="col" class="stk-opt">Prochaine réception</th><th class="r" scope="col">Couverture</th><th scope="col">Risque</th><th scope="col">Action</th></tr></thead>
        <tbody>${d.rows.map((r) => `<tr class="click" tabindex="0" data-s="${esc(r.store_id)}" data-p="${esc(r.product_id)}">
          <td class="strong">${esc(r.product_id)}</td><td>${esc(storeName(r.store_id))}</td>
          <td class="r">${qty(r.available, r.unit)}${r.snapshot_age_days != null ? `<div class="xs muted">relevé il y a ${num(r.snapshot_age_days, 0)} j</div>` : ""}</td>
          <td class="r stk-opt">${qty(r.reserved)}</td><td class="r stk-opt">${qty(r.in_transit)}</td>
          <td class="stk-opt">${r.next_receipt ? date(r.next_receipt) : r.late_orders ? '<span class="muted">attendue, en retard</span>' : r.open_orders ? '<span class="muted">date inconnue</span>' : '<span class="muted">aucune commande connue</span>'}${r.late_orders ? ` <span class="badge serious">${num(r.late_orders, 0)} en retard</span>` : ""}</td>
          <td class="r">${r.coverage_days == null ? '<span class="muted">—</span>' : `${num(r.coverage_days, 0)} j`}</td>
          <td>${r.flags.filter((f) => f !== "proposition").map((f) => `<span class="badge ${f.startsWith("rupture") ? "critical" : f === "retard" ? "serious" : "warning"}">${esc(FLAG_LABEL[f] || f)}</span>`).join(" ") || '<span class="muted">—</span>'}</td>
          <td>${levelBadge(r.level)} <span class="small">${esc(r.situation_text || r.level_text || "")}</span>${r.proposal != null ? ` · <b class="num">${num(r.proposal)}</b>` : ""}</td>
        </tr>`).join("")}</tbody></table></div>
      <div class="pager"><span class="small muted">Page ${num(d.page, 0)} sur ${num(d.pages, 0)}</span>
        <div class="row">${d.page > 1 ? `<a class="btn sm icon" aria-label="Page précédente" href="${c.href("stocks", { ...clean(st), tab: "produits", page: d.page - 1 })}">${icon("left")}</a>` : ""}
        ${d.page < d.pages ? `<a class="btn sm icon" aria-label="Page suivante" href="${c.href("stocks", { ...clean(st), tab: "produits", page: d.page + 1 })}">${icon("right")}</a>` : ""}</div></div>`
    : empty({ ic: "search", title: "Aucun produit", text: "Aucun produit ne correspond à ces filtres, ou aucune donnée de stock n'est importée." })}
    </div>`;
  wireMore(body);
  $("#stk-filters", body).addEventListener("submit", (e) => {
    e.preventDefault();
    const f = Object.fromEntries(new FormData(e.target).entries());
    c.go("stocks", { ...clean(f), tab: "produits" });
  });
  $$("tr.click", body).forEach((tr) => {
    const open = () => openItem(c, tr.dataset.s, tr.dataset.p);
    tr.addEventListener("click", open);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
  });
}
function wireMore(root) {
  $$("[data-more]", root).forEach((b) => b.addEventListener("click", () => {
    const f = b.closest("form");
    const on = f.classList.toggle("show-more");
    b.setAttribute("aria-expanded", String(on));
  }));
}
const clean = (o) => Object.fromEntries(Object.entries(o).filter(([k, v]) => v !== "" && v != null && !(k === "page" && v === 1) && !(k === "sort" && v === "attention")));

// ---------------------------------------------------------------- fiche produit
async function openItem(c, store, product) {
  openDrawer(`<div class="drawer-head"><div><h2>${esc(product)}</h2><div class="sub">${esc(storeName(store))}</div></div>
    <button class="btn ghost icon" data-close aria-label="Fermer">${icon("x")}</button></div><div class="drawer-body" id="stk-item">${skeleton(3)}</div>`);
  let d;
  try { d = await api.inv.item(c.space, store, product); } catch (e) {
    $("#stk-item").innerHTML = empty({ ic: "critical", title: "Fiche indisponible", text: esc(e.message) });
    return;
  }
  const el = $("#stk-item");
  if (!el) return;
  const it = d.item, r = d.recommendation, unit = it.unit;
  const obs = d.snapshots.filter((x) => x.measure === it.available_measure && x.quantity != null)
    .map((x) => ({ date: x.date, y: x.quantity }));
  const days = r?.projection_days || [];
  const proj = days.map((x) => ({ date: x.date, y: x.sellable_end }));
  const arrivals = days.filter((x) => (x.receipts_confirmed || 0) + (x.receipts_planned || 0) > 0).map((x) => x.date);
  el.innerHTML = `
    ${d.stale && d.stale.freshness?.status !== "actuelle" ? `<div class="banner warning">${icon("warning")}<div><b>${d.stale.stale ? "Recommandation périmée" : "Consultation historique"}</b><div class="small">${esc(d.stale.freshness?.message || d.stale.changes.join(", "))}</div></div></div>` : ""}
    <section aria-labelledby="stk-h-now"><h3 id="stk-h-now">Que me reste-t-il ?</h3>
      <dl class="dl">
        <dt>Disponible</dt><dd>${qty(it.available, unit)}${it.available_measure ? ` <span class="xs muted">(${esc(it.available_measure)}, relevé du ${date(it.snapshot_date)})</span>` : ' <span class="xs muted">aucun relevé importé ou saisi</span>'}</dd>
        <dt>Réservé</dt><dd>${qty(it.reserved, unit)}</dd>
        <dt>En transit</dt><dd>${qty(it.in_transit, unit)}</dd>
        <dt>Commandes ouvertes</dt><dd>${num(it.open_orders, 0)}${it.on_order != null ? ` · reste à recevoir ${qty(it.on_order, unit)}` : it.open_orders ? " · reste à recevoir inconnu" : ""}${it.late_orders ? ` · <span class="badge serious">${num(it.late_orders, 0)} en retard</span>` : ""}</dd>
        <dt>Lots proches de la péremption</dt><dd>${it.lots_expiring_soon == null ? '<span class="muted">non renseigné</span>' : num(it.lots_expiring_soon, 0)}</dd>
      </dl></section>
    <section aria-labelledby="stk-h-chart"><h3 id="stk-h-chart">Quand vais-je risquer une rupture ?</h3>
      ${obs.length || proj.length ? `<div id="stk-chart" class="chart" role="img" aria-label="Relevés de stock réels et stock projeté"></div>
        <div class="legend"><span><i class="swatch" style="background:var(--series-1)"></i>Relevé réel (points)</span>
          <span><i class="swatch" style="background:var(--series-2)"></i>Stock projeté (tirets, prévision)</span>
          <span>Traits verticaux : décision, réception, rupture projetée</span>
          ${d.item.first_risk_date ? `<span>Première rupture projetée : <b>${date(d.item.first_risk_date)}</b></span>` : ""}</div>
        <p class="xs muted">${esc(d.chart_note)}</p>
        <details><summary>Voir les données du graphique</summary><div class="table-wrap"><table class="t">
          <caption class="xs muted" style="text-align:left">Relevés réels et stock projeté ; une case vide = aucune valeur (jamais 0)</caption>
          <thead><tr><th scope="col">Date</th><th class="r" scope="col">Relevé réel</th><th class="r" scope="col">Stock projeté</th><th scope="col">Repère</th></tr></thead>
          <tbody>${chartRows(obs, proj, arrivals, d).map((x) => `<tr><td>${date(x.date)}</td><td class="r">${x.obs == null ? "" : qty(x.obs, unit)}</td><td class="r">${x.proj == null ? "" : qty(x.proj, unit)}</td><td class="small">${esc(x.marks.join(", "))}</td></tr>`).join("")}</tbody></table></div></details>`
      : `<p class="small muted">Ni relevé ni projection : rien à tracer (aucun historique n'est reconstitué).</p>`}
    </section>
    <section aria-labelledby="stk-h-act"><h3 id="stk-h-act">Quelle action envisager ?</h3>${action(r, unit, c, d)}</section>
    ${r ? `<section aria-labelledby="stk-h-dec"><h3 id="stk-h-dec">Qu'avez-vous décidé ?</h3><div id="stk-decision">${skeleton(1)}</div></section>` : ""}
    ${r && r.projection_days ? simulatorHtml(r, c) : ""}
    ${d.orders.length ? `<details><summary>Commandes fournisseurs (${num(d.orders.length, 0)})</summary><div class="table-wrap"><table class="t"><caption class="sr-only">Commandes fournisseurs</caption>
      <thead><tr><th>Commande</th><th>Fournisseur</th><th class="r">Commandé</th><th class="r">Reçu</th><th class="r">Reste</th><th>Prévue le</th><th>Statut</th></tr></thead>
      <tbody>${d.orders.map((o) => `<tr><td class="mono">${esc(o.order_id)}/${esc(o.line_id)}</td><td>${esc(o.supplier_id || "")}</td>
        <td class="r">${qty(o.ordered_quantity)}</td><td class="r">${qty(o.received)}</td><td class="r">${qty(o.remaining)}</td>
        <td>${o.expected_receipt_date ? date(o.expected_receipt_date) : '<span class="muted">inconnue</span>'}</td><td>${esc(o.status || "")}</td></tr>`).join("")}</tbody></table></div></details>` : ""}
    ${d.snapshots.length ? `<details><summary>Relevés de stock (${num(d.snapshots.length, 0)})</summary><div class="table-wrap"><table class="t"><caption class="sr-only">Relevés de stock</caption>
      <thead><tr><th>Date</th><th>Mesure</th><th class="r">Quantité</th><th>Connu le</th><th>Origine</th></tr></thead>
      <tbody>${d.snapshots.slice(-60).reverse().map((x) => `<tr><td>${date(x.date)}</td><td>${esc(x.measure)}</td><td class="r">${qty(x.quantity, x.unit)}</td>
        <td class="xs">${esc(x.known_at)}</td><td class="xs">${esc(x.source || "")}</td></tr>`).join("")}</tbody></table></div></details>` : ""}
    ${c.expert && r ? `<details><summary>Détails experts</summary><pre class="mono xs" style="white-space:pre-wrap">${esc(JSON.stringify({ politique: r.policy, protection: r.protection, chaine: r.chain, contrat_m04: r.contract_m04, contraintes: r.constraints, faisabilite: r.feasibility, empreinte: r.digest }, null, 1))}</pre></details>` : ""}`;
  if (obs.length || proj.length) {
    stockChart($("#stk-chart", el), { observed: obs, projected: proj, decisionDate: d.reference_date, arrivals,
      firstRisk: d.item.first_risk_date, unit });
  }
  wireItem(el, c, r, d, { obs, proj, arrivals });
  if (r) decisionSection($("#stk-decision", el), c, d, r);
}

function chartRows(obs, proj, arrivals, d) {
  const m = new Map();
  const at = (dt) => { if (!m.has(dt)) m.set(dt, { date: dt, obs: null, proj: null, marks: [] }); return m.get(dt); };
  obs.forEach((x) => { at(x.date).obs = x.y; });
  proj.forEach((x) => { at(x.date).proj = x.y; });
  if (d.reference_date) at(d.reference_date).marks.push("décision");
  arrivals.forEach((x) => at(x).marks.push("réception attendue"));
  if (d.item.first_risk_date) at(d.item.first_risk_date).marks.push("rupture projetée");
  return [...m.values()].sort((a, b) => (a.date < b.date ? -1 : 1));
}

// L10-E §15/19 : retour de l'utilisateur et chronologie réelle du produit. « Suivie » n'est pas une commande ;
// une correction est un nouveau retour (l'ancien reste visible) ; rien n'est transmis à un fournisseur.
const STATUS_OPTS = [["suivie", "Suivie : je retiens la quantité proposée"], ["modifiee", "Modifiée : je retiens une autre quantité"],
  ["refusee", "Refusée"], ["reportee", "Reportée"], ["commande_externe", "Commande passée hors proposition"]];
async function decisionSection(box, c, d, r) {
  if (!box) return;
  let j;
  try { j = await api.inv.journalItem(c.space, d.item.store_id, d.item.product_id); } catch (e) {
    box.innerHTML = `<p class="small muted">Suivi indisponible : ${esc(e.message)}</p>`;
    return;
  }
  const cur = j.decisions.find((x) => x.series_key === r.series_key && x.decision_date === d.reference_date) || j.decisions[0];
  const motifs = (await api.inv.journal(c.space, { size: 1 }).catch(() => ({ motifs: {} }))).motifs || {};
  const tl = j.timeline.slice().reverse();
  const form = cur && c.canWrite ? `<form id="stk-fb" class="map-grid" style="grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:8px">
      <label class="small">Votre décision<select class="select" name="status" required>${STATUS_OPTS.map(([k, l]) => `<option value="${k}">${esc(l)}</option>`).join("")}</select></label>
      <label class="small">Quantité retenue${cur.unit ? ` (${esc(unitWord(2, cur.unit))})` : ""}<input class="input" name="quantity" type="number" min="0" step="any" placeholder="${cur.proposal != null ? esc(num(cur.proposal)) : "à saisir"}"></label>
      <label class="small">Motif (facultatif)<select class="select" name="motif"><option value="">—</option>${Object.entries(motifs).map(([k, l]) => `<option value="${esc(k)}">${esc(l)}</option>`).join("")}</select></label>
      <label class="small">Commentaire (facultatif)<input class="input" name="comment" maxlength="300"></label>
      <div style="align-self:end"><button class="btn primary sm" type="submit">${icon("check")}${cur.feedback_id ? "Corriger ma décision" : "Enregistrer"}</button></div>
    </form><p class="xs muted">${esc(j.note)}</p><div id="stk-fb-out" role="status" aria-live="polite"></div>` : "";
  box.innerHTML = `${cur ? `<p class="small">Décision du ${date(cur.decision_date)} : <b>${esc(cur.status_text)}</b>${cur.retained_quantity != null ? ` · ${qty(cur.retained_quantity, cur.unit)}` : ""}${cur.feedback_corrections ? ` <span class="xs muted">(${num(cur.feedback_corrections, 0)} correction(s), historique conservé)</span>` : ""}
      · rapprochement : ${esc({ rapprochee: "commande rapprochée", rapprochement_propose: "une commande pourrait correspondre (à confirmer)", rapprochement_ambigu: "plusieurs commandes possibles (à confirmer)", aucune_commande_rapprochee: "aucune commande rapprochée" }[cur.reconciliation] || cur.reconciliation)}</p>` : '<p class="small muted">Aucune décision journalisée pour ce produit (recalculez les recommandations).</p>'}
    ${form}
    <details ${tl.length ? "open" : ""}><summary>Chronologie (${num(tl.length, 0)} événement(s) réel(s))</summary>
      ${tl.length ? `<ol class="small" style="margin-left:18px">${tl.map((x) => `<li>${date(x.date)} — ${esc(x.text)}${x.by && c.expert ? ` <span class="xs muted">(${esc(x.by)})</span>` : ""}</li>`).join("")}</ol>` : '<p class="small muted">Aucun événement.</p>'}
    </details>`;
  const f = $("#stk-fb", box);
  if (!f) return;
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = Object.fromEntries(new FormData(f).entries());
    const body = { decision_id: cur.decision_id, status: fd.status, request_id: crypto.randomUUID().replace(/-/g, "") };
    if (fd.quantity !== "") body.quantity = Number(fd.quantity);
    if (fd.motif) body.motif = fd.motif;
    if (fd.comment) body.comment = fd.comment;
    if (cur.feedback_id) body.corrects = cur.feedback_id;
    const btn = $("button[type=submit]", f);
    btn.disabled = true;
    try {
      await api.inv.feedback(c.space, body);
      toast("Décision enregistrée", "Aucune commande n'a été passée ni transmise.", 3600, "good");
      decisionSection(box, c, d, r);
    } catch (err) {
      $("#stk-fb-out", box).innerHTML = `<div class="banner warning" style="margin-top:8px">${icon("warning")}<div>${esc(err.message)}</div></div>`;
      btn.disabled = false;
    }
  });
}

function action(r, unit, c, d) {
  if (!r) {
    return `<p class="small">Aucune recommandation pour ce produit.</p>${d.missing.map(reasonHtml(c)).join("")}`;
  }
  const L = LEVEL[r.level];
  const qn = r.quantities;
  const proposal = r.level === "A" && r.situation === "proposition_calculee" ? qn?.proposal : null;
  const risk = r.risk_before_receipt;
  const missing = (r.reasons || []).filter((x) => x.missing);
  const head = `<div class="row" style="gap:10px;align-items:flex-start;margin-bottom:8px"><span class="badge ${L.cls}">${esc(r.level)}</span>
    <div class="grow"><b>${esc(r.situation_text)}</b><div class="small muted">${esc(L.text)}</div></div></div>`;
  const quantities = qn ? `<dl class="dl">
      <dt>Besoin théorique</dt><dd>${qtyWhy(qn, "theoretical_need", unit)}</dd>
      <dt>Quantités commandables</dt><dd>${admissibleHtml(qn, unit)}</dd>
      <dt>${r.level === "A" ? "Quantité proposée" : "Quantité indicative"}</dt><dd>${proposal != null ? `<b>${qty(proposal, unit)}</b>` : qn.proposal != null && r.level !== "C" ? `${qty(qn.proposal, unit)} <span class="xs muted">(hypothèse, non qualifiée)</span>` : '<span class="muted">aucune quantité proposée</span>'}</dd>
      ${qn.excess != null ? `<dt>Excédent dû au conditionnement</dt><dd>${qty(qn.excess, unit)}</dd>` : ""}
      ${qn.deficit != null ? `<dt>Déficit de l'alternative inférieure</dt><dd>${qty(qn.deficit, unit)}</dd>` : ""}
    </dl>${typeof qn.question === "string" ? `<p class="small"><b>Question :</b> ${esc(qn.question)}</p>` : ""}` : "";
  const why = `${promoHtml(r, c)}
    <details open><summary>Pourquoi cette quantité ?</summary><ul class="small">${(r.explanation || []).map((x) => `<li>${esc(typeof x === "string" ? x : x.text || JSON.stringify(x))}</li>`).join("") || "<li>Aucune quantité calculée.</li>"}</ul></details>
    <details><summary>Pourquoi cette date ?</summary><p class="small">Décision au ${date(d.reference_date)}${leadText(r.protection)}${r.expected_arrival?.length ? ` ; arrivée attendue : ${r.expected_arrival.map(date).join(", ")}` : ""}.</p></details>
    <details><summary>Risque avant la réception</summary><p class="small">${risk && risk.measured ? (risk.projected_shortfall ? `Manque projeté de ${qty(risk.projected_shortfall, unit)} avant le ${date(risk.until)}${risk.first_date ? `, dès le ${date(risk.first_date)}` : ""} : une commande passée aujourd'hui n'arrive pas à temps.` : `Aucun manque projeté avant le ${date(risk.until)}.`) : "Non mesuré (projection indisponible)."}</p></details>
    <details><summary>Ce qui pourrait changer</summary><ul class="small">${(r.warnings || []).map((w) => `<li>${esc(w.text || w.message || "Point d'attention technique")}${c.expert && w.code ? ` <span class="xs muted mono">${esc(w.code)}</span>` : ""}</li>`).join("") || "<li>Une nouvelle prévision, un nouveau relevé ou une réception modifient le calcul : il est alors signalé périmé.</li>"}</ul></details>
    <details ${missing.length ? "open" : ""}><summary>Ce que le système ignore</summary>${missing.length ? missing.map(reasonHtml(c)).join("") : '<p class="small">Aucune information manquante signalée pour ce produit.</p>'}</details>`;
  const verify = c.canWrite && r.digest ? `<button class="btn sm" data-act="verify">${icon("check")}Vérifier que cette proposition est à jour</button> <span class="small" id="stk-verify" role="status" aria-live="polite"></span>` : "";
  return head + quantities + why + `<p class="xs muted">Aide à la décision : rien n'est transmis à un fournisseur.</p>` + verify;
}

const reasonHtml = (c) => (x) => `<div class="alert ${x.level === "C" ? "serious" : "warning"}" style="margin:6px 0"><div>
  <div class="t">${esc(x.text)}</div>
  ${x.missing ? `<div class="small">Information manquante : ${esc(x.missing)}</div>` : ""}
  ${x.action ? `<div class="small">Action suivante : ${esc(x.action)} · <a href="${c.href("stocks", { tab: "preparation" })}">compléter</a></div>` : ""}
  <div class="xs muted">Compléter rend le calcul possible ; cela ne garantit pas une proposition A.</div></div></div>`;

function simulatorHtml(r, c) {
  return `<section aria-labelledby="stk-h-sim"><h3 id="stk-h-sim">Simulateur « et si… »</h3>
    <p class="xs muted">Hypothèses seulement : aucune donnée, aucune commande ni décision n'est modifiée. Seule la politique de référence est simulée (aucune politique alternative qualifiée).</p>
    <form id="stk-sim" class="map-grid" style="grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px">
      <label class="small">Quantité commandée<input class="input" name="quantity" type="number" min="0" step="any" placeholder="${r.quantities?.proposal != null ? esc(r.quantities.proposal) : "à saisir"}"></label>
      <label class="small">Délai (jours)<input class="input" name="lead_days" type="number" min="0" max="365" step="1"></label>
      <label class="small">Retard de réception (jours)<input class="input" name="receipt_delay_days" type="number" min="0" max="365" step="1"></label>
      <label class="small">Stock de départ (hypothèse)<input class="input" name="stock" type="number" step="any"></label>
      <label class="small">Conditionnement<input class="input" name="pack_size" type="number" min="0" step="any"></label>
      <label class="small">Stock minimal<input class="input" name="minimum_stock" type="number" min="0" step="any"></label>
      <div style="align-self:end">${c.canWrite ? `<button class="btn primary sm" type="submit">${icon("play")}Simuler</button>` : '<span class="small muted">Simulation réservée aux analystes.</span>'}</div>
    </form><div id="stk-sim-out" role="status" aria-live="polite"></div></section>`;
}

function wireItem(el, c, r, d, chart) {
  const vb = $('[data-act="verify"]', el);
  if (vb) {
    vb.addEventListener("click", async () => {
      const out = $("#stk-verify", el);
      try {
        const sets = await api.inv.recommendations(c.space);
        await api.inv.verify(c.space, { set_id: sets.set?.set_id, series_key: r.series_key, digest: r.digest });
        out.innerHTML = `<span class="badge good">À jour</span> empreinte vérifiée par le serveur.`;
      } catch (e) {
        out.innerHTML = `<span class="badge serious">Refusée</span> ${esc(e.message)}`;
      }
    });
  }
  const f = $("#stk-sim", el);
  if (!f) return;
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const body = { store: d.item.store_id, product: d.item.product_id };
    for (const [k, v] of new FormData(f).entries()) if (v !== "") body[k] = Number(v);
    const out = $("#stk-sim-out", el);
    try {
      const s = await api.inv.simulate(c.space, body);
      const m = (x, k, u = true) => x == null || x[k] == null ? '<span class="muted">inconnu</span>' : u ? qty(x[k], s.unit) : num(x[k], 0);
      const cmp = (label, k, u) => `<tr><td>${label}</td><td class="r">${m(s.base, k, u)}</td><td class="r">${m(s.scenario, k, u)}</td></tr>`;
      out.innerHTML = `<div class="card" style="margin-top:8px"><div class="card-body">
        <p class="small"><b>Hypothèses :</b> ${s.hypotheses.length ? s.hypotheses.map(esc).join(" ; ") : "aucune (référence seule)"}</p>
        <div class="table-wrap"><table class="t"><caption class="sr-only">Référence et scénario simulé</caption><thead><tr><th></th><th class="r">Référence</th><th class="r">Scénario</th></tr></thead><tbody>
          ${cmp("Stock minimal projeté", "min_stock")}${cmp("Stock en fin de période", "end_stock")}${cmp("Ventes manquées projetées", "shortfall")}
          ${cmp("Jours de rupture", "stockout_days", false)}${s.scenario?.days_below_minimum != null ? cmp("Jours sous le stock minimal", "days_below_minimum", false) : ""}
          <tr><td>Première rupture</td><td class="r">${s.base?.first_stockout ? date(s.base.first_stockout) : "aucune"}</td><td class="r">${s.scenario?.first_stockout ? date(s.scenario.first_stockout) : "aucune"}</td></tr>
        </tbody></table></div>
        <p class="small">Coût d'achat : ${s.cost.status === "connu" ? `${num(s.cost.purchase)} ${esc(s.cost.currency)}` : "inconnu (coût unitaire ou devise non renseignés)"} · Gaspillage : non calculable (${esc(s.waste.reason)}).</p>
        <p class="xs muted">${esc(s.note)} ${esc(s.policy_note)}</p></div></div>`;
      stockChart($("#stk-chart", el), { observed: chart.obs, projected: chart.proj, arrivals: chart.arrivals,
        decisionDate: d.reference_date, firstRisk: d.item.first_risk_date, unit: d.item.unit,
        minimum: body.minimum_stock ?? null, scenario: s.days.map((x) => ({ date: x.date, y: x.scenario })) });
    } catch (err) {
      out.innerHTML = `<div class="banner warning" style="margin-top:8px">${icon("warning")}<div>${esc(err.message)}</div></div>`;
    }
  });
}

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
const RECON_TEXT = { rapprochee: "Commande rapprochée", rapprochement_propose: "À confirmer (une commande possible)",
  rapprochement_ambigu: "À confirmer (plusieurs commandes)", aucune_commande_rapprochee: "Aucune" };
const ALERT_KIND = { incident_operationnel: ["serious", "Incident"], qualite_donnees: ["warning", "Qualité des données"],
  information_preventive: ["info", "Information"], alerte_statistique: ["critical", "Alerte statistique"] };
async function followup(body, c, alive) {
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
    ${d.illisibles || d.chaine_rompue ? `<div class="banner warning">${icon("warning")}<div class="small">${num(d.illisibles, 0)} enregistrement(s) illisible(s) et ${num(d.chaine_rompue, 0)} rupture(s) d'intégrité détectés dans le journal : ils ne sont jamais interprétés.</div></div>` : ""}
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
    <div class="card" style="margin-top:16px"><div class="row between" style="padding:10px 14px;border-bottom:1px solid var(--border)"><span class="small"><b>${num(d.total, 0)}</b> décision(s)</span></div>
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
    const open = () => openItem(c, tr.dataset.s, tr.dataset.p);
    tr.addEventListener("click", open);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
  });
}

// ---------------------------------------------------------------- fournisseurs
async function suppliers(body, c, alive) {
  body.innerHTML = skeleton(2);
  const d = await api.inv.suppliers(c.space);
  if (!alive()) return;
  if (!d.suppliers.length) {
    body.innerHTML = empty({ ic: "box", title: "Aucun fournisseur connu", text: "Importez des commandes, des délais ou des contraintes de commande (rubrique Imports et saisie)." });
    return;
  }
  const lead = (o) => o.n === 0 ? `<span class="muted">${esc(o.statut)}</span>`
    : o.statut === "mesuré" ? `médiane ${num(o.mediane)} j · de ${num(o.min)} à ${num(o.max)} j · n = ${num(o.n, 0)}`
      : `de ${num(o.min)} à ${num(o.max)} j · n = ${num(o.n, 0)} <span class="xs muted">(${esc(o.statut)})</span>`;
  body.innerHTML = `<div class="card"><div class="card-head"><div><h2>Fournisseurs</h2><div class="sub">${esc(d.note)}</div></div></div>
    <div class="table-wrap"><table class="t"><caption class="sr-only">Fournisseurs : lignes en attente et délais</caption><thead><tr><th>Fournisseur</th><th class="r">Lignes en attente</th><th class="r">Partielles</th><th class="r">En retard</th>
      <th>Délai déclaré</th><th>Délai observé</th></tr></thead>
    <tbody>${d.suppliers.map((s) => `<tr><td class="strong">${esc(s.supplier_id)}</td>
      <td class="r">${s.open_lines == null ? '<span class="muted">inconnu</span>' : num(s.open_lines, 0)}</td>
      <td class="r">${s.partial_lines == null ? '<span class="muted">inconnu</span>' : num(s.partial_lines, 0)}</td>
      <td class="r">${s.late_lines == null ? '<span class="muted">inconnu</span>' : num(s.late_lines, 0)}</td>
      <td>${s.declared_lead_days ? s.declared_lead_days.map((x) => `${num(x)} j`).join(" · ") : '<span class="muted">non déclaré</span>'}</td>
      <td class="small">${lead(s.observed_lead)}</td></tr>`).join("")}</tbody></table></div></div>`;
}

// ---------------------------------------------------------------- préparation des données
async function preparation(body, c, alive, s) {
  body.innerHTML = skeleton(2);
  const [d, cfg, sch] = await Promise.all([api.inv.readiness(c.space), api.inv.settings(c.space).catch((e) => ({ error: e })), api.inv.schema(c.space)]);
  if (!alive()) return;
  const set = cfg.settings || {};
  const days = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"];
  body.innerHTML = `
    <div class="grid g-2">
      <div class="card"><div class="card-head"><div><h2>Ce qui permet le calcul</h2><div class="sub">${esc(d.note)}</div></div></div>
        <div class="card-body"><ul class="list">${d.checks.map((k) => `<li class="list-item">${icon(k.ok ? "good" : "warning")} <span>${esc(k.text)}</span></li>`).join("")}</ul>
        ${d.reasons.length ? `<h3>Pourquoi certains calculs sont indisponibles</h3>${d.reasons.map((x) => `<div class="alert ${x.level === "C" ? "serious" : "warning"}"><div>
          <div class="t">${esc(x.text)} · <span class="num">${num(x.count, 0)}</span> produit(s)</div>
          ${x.missing ? `<div class="small">Information manquante : ${esc(x.missing)}</div>` : ""}
          <div class="small">${x.user_fixable ? `Action : ${esc(x.next_action)}${x.form ? ` · <button class="btn ghost sm" data-form="${esc(x.form)}">Formulaire</button>` : ""}` : `Limite du moteur ou de l'historique : ${esc(x.next_action || "aucune action de votre part ne la lève")}`}</div></div></div>`).join("")}`
          : d.computed ? '<p class="small">Aucun motif d\'indisponibilité dans le dernier calcul.</p>' : '<p class="small muted">Les motifs apparaissent après un premier calcul.</p>'}</div></div>
      <div class="card"><div class="card-head"><div><h2>Réglages de commande</h2><div class="sub">${esc(cfg.description?.text || s.settings?.text || "")}</div></div></div>
        <div class="card-body">${c.canWrite ? `<form id="stk-settings" class="stack">
          <label class="small">Révision des commandes<select class="select" name="review">
            <option value="periodique" ${set.review !== "continue" ? "selected" : ""}>Une fois par semaine</option>
            <option value="continue" ${set.review === "continue" ? "selected" : ""}>Dès que nécessaire (continue)</option></select></label>
          <label class="small">Jour de commande<select class="select" name="review_weekday">${days.map((x, i) => `<option value="${i}" ${set.review_weekday === i ? "selected" : ""}>${x}</option>`).join("")}</select></label>
          <label class="small">En cas de rupture<select class="select" name="stock_mode">
            <option value="ventes_perdues" ${set.stock_mode !== "commandes_en_attente" ? "selected" : ""}>la vente est perdue</option>
            <option value="commandes_en_attente" ${set.stock_mode === "commandes_en_attente" ? "selected" : ""}>le client attend (commande en attente)</option></select></label>
          <label class="small">Réentraîner le modèle tous les… (jours, facultatif)<input class="input" name="refit_every_days" type="number" min="7" max="365" value="${set.refit_every_days ?? ""}"></label>
          <p class="xs muted">Niveau de service visé : ${num(cfg.qualified_level ?? 0.9, 2)} (seul niveau qualifié, non modifiable).</p>
          <div><button class="btn primary sm" type="submit">${icon("check")}Enregistrer</button></div></form>`
          : '<p class="small muted">Consultation seule : seuls les analystes et administrateurs modifient les réglages.</p>'}
          ${cfg.history?.length ? `<details><summary>Historique (${num(cfg.history.length, 0)})</summary><ul class="xs">${cfg.history.slice().reverse().map((h) => `<li>${esc(h.at || h.updated_at || "")} · ${esc(h.by || h.author || "")} · révision ${esc(h.revision ?? "")}</li>`).join("")}</ul></details>` : ""}
        </div></div>
    </div>
    <div class="card" style="margin-top:16px" id="stk-entry-card"><div class="card-head"><div><h2>Saisie manuelle</h2><div class="sub">Une saisie est une information nouvelle, datée et attribuée ; elle n'efface jamais l'historique.</div></div></div>
      <div class="card-body">${c.canWrite ? entryForm(sch, c.params.form) : '<p class="small muted">Consultation seule.</p>'}</div></div>`;
  $$("[data-form]", body).forEach((b) => b.addEventListener("click", () => c.go("stocks", { tab: "preparation", form: b.dataset.form })));
  const sf = $("#stk-settings", body);
  if (sf) {
    sf.addEventListener("submit", async (e) => {
      e.preventDefault();
      const f = Object.fromEntries(new FormData(sf).entries());
      const payload = { review: f.review, stock_mode: f.stock_mode, review_weekday: f.review === "periodique" ? Number(f.review_weekday) : null,
        review_period_days: f.review === "periodique" ? 7 : null, refit_every_days: f.refit_every_days ? Number(f.refit_every_days) : null };
      try { await api.inv.saveSettings(c.space, payload); toast("Réglages enregistrés", "Les recommandations existantes sont désormais signalées périmées.", 4200, "good"); c.refresh ? c.refresh() : null; }
      catch (err) { toastError(err, "enregistrer les réglages"); }
    });
  }
  wireEntry(body, c, sch);
}

function entryForm(sch, selected) {
  const tables = sch.manual_tables.filter((t) => sch.tables[t]);
  const t = tables.includes(selected) ? selected : tables[0];
  const fields = sch.tables[t].fields.filter((f) => !["organization_id", "known_at", "source"].includes(f.name));
  return `<form id="stk-entry" class="stack">
    <label class="small">Type d'information<select class="select" name="__table">${tables.map((x) => `<option value="${x}" ${x === t ? "selected" : ""}>${esc(TABLE_LABEL[x] || sch.tables[x].label)}</option>`).join("")}</select></label>
    <div class="map-grid" style="grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px">
    ${fields.map((f) => `<label class="small">${esc(f.name)}${f.required ? ' <span class="req" aria-label="obligatoire">*</span>' : ""}
      ${f.choices ? `<select class="select" name="${esc(f.name)}"><option value="">—</option>${f.choices.map((ch) => `<option>${esc(ch)}</option>`).join("")}</select>`
        : `<input class="input" name="${esc(f.name)}" ${f.type === "date" ? 'type="date"' : ""} ${f.required ? "required" : ""}>`}
      <span class="xs muted">${esc(f.description || "")}</span></label>`).join("")}
    </div>
    <label class="small">Motif (facultatif)<input class="input" name="__reason" maxlength="300"></label>
    <p class="xs muted">Une case vide reste inconnue : elle n'est jamais enregistrée comme 0.</p>
    <div><button class="btn primary sm" type="submit">${icon("check")}Enregistrer la saisie</button> <span class="small" id="stk-entry-out" role="status" aria-live="polite"></span></div></form>`;
}

function wireEntry(body, c, sch) {
  const f = $("#stk-entry", body);
  if (!f) return;
  f.__table.addEventListener("change", () => c.go("stocks", { tab: "preparation", form: f.__table.value }));
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const values = {};
    for (const [k, v] of new FormData(f).entries()) if (!k.startsWith("__") && v !== "") values[k] = v;
    const out = $("#stk-entry-out", body);
    try {
      const r = await api.inv.entry(c.space, { table: f.__table.value, values, reason: f.__reason.value || null });
      out.innerHTML = `<span class="badge good">${r.status === "deja_importe" ? "Déjà connue" : "Enregistrée"}</span> ${issues(r)}`;
    } catch (err) {
      out.innerHTML = `<span class="badge serious">Refusée</span> ${esc(err.message)}`;
    }
  });
}

const issues = (r) => (r.issues || []).map((i) => `<div class="xs">${esc(i.message)}${i.count ? ` (${num(i.count, 0)})` : ""}</div>`).join("");

// ---------------------------------------------------------------- imports
async function imports(body, c, alive) {
  body.innerHTML = skeleton(2);
  const [d, sch] = await Promise.all([api.inv.imports(c.space), api.inv.schema(c.space)]);
  if (!alive()) return;
  body.innerHTML = `
    <div class="card"><div class="card-head"><div><h2>Importer un fichier de stock</h2><div class="sub">CSV ou Excel · une table par fichier · rien n'est publié avant votre confirmation · un fichier de ventes ne devient jamais un inventaire</div></div></div>
      <div class="card-body">${c.canWrite ? `<form id="stk-up" class="row wrap" style="gap:8px;align-items:end">
        <label class="small">Ce fichier contient<select class="select" name="kind" required>${Object.entries(sch.tables).map(([k, t]) => `<option value="${k}">${esc(TABLE_LABEL[k] || t.label)}</option>`).join("")}</select></label>
        <label class="small">Fichier<input class="input" type="file" name="file" accept=".csv,.txt,.tsv,.xlsx,.xlsm" required></label>
        <button class="btn primary sm" type="submit">${icon("upload")}Aperçu</button></form><div id="stk-prev"></div>`
        : '<p class="small muted">Consultation seule : l\'import est réservé aux analystes et administrateurs.</p>'}</div></div>
    <div class="card" style="margin-top:16px"><div class="card-head"><div><h2>Historique</h2><div class="sub">Contrat ${esc(d.contract)} · chaque lot est immuable ; un réimport identique ne crée aucun doublon</div></div></div>
      ${d.journal.length ? `<div class="table-wrap"><table class="t"><caption class="sr-only">Historique des imports de stock</caption><thead><tr><th>Date</th><th>Action</th><th>Table</th><th>Par</th><th>Résultat</th><th class="r">Lignes</th></tr></thead>
        <tbody>${d.journal.map((j) => `<tr><td class="xs">${esc(j.at)}</td><td>${esc(j.action)}</td><td>${esc(TABLE_LABEL[j.table] || j.table)}</td><td class="xs">${esc(j.by || "")}</td>
          <td>${esc(j.status || "")}</td><td class="r">${j.accepted == null ? "" : num(j.accepted, 0)}</td></tr>`).join("")}</tbody></table></div>`
        : `<div class="card-body">${empty({ ic: "upload", title: "Aucun import", text: "Aucune donnée de stock n'a encore été importée ni saisie." })}</div>`}</div>`;
  const f = $("#stk-up", body);
  if (!f) return;
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const out = $("#stk-prev", body);
    out.innerHTML = skeleton(1);
    try {
      const p = await api.inv.preview(c.space, f.kind.value, f.file.files[0]);
      out.innerHTML = previewHtml(p);
      wirePublish(out, c, p);
    } catch (err) {
      out.innerHTML = `<div class="banner warning">${icon("warning")}<div>${esc(err.message)}</div></div>`;
    }
  });
}

function previewHtml(p) {
  const prop = Object.fromEntries((p.proposal || []).map((x) => [x.field, x]));
  return `<div style="margin-top:12px"><p class="small"><b>${esc(p.label)}</b> · ${num(p.rows, 0)} ligne(s) lue(s) · ${p.notes.map(esc).join(" ")}</p>
    <form id="stk-pub" class="stack">
    <div class="table-wrap"><table class="t"><caption class="sr-only">Correspondance des champs du fichier</caption><thead><tr><th>Champ</th><th>Colonne du fichier</th><th>Ou valeur pour toutes les lignes</th><th>Proposition</th></tr></thead>
    <tbody>${p.fields.filter((f) => f.name !== "known_at").map((f) => `<tr><td>${esc(f.name)}${f.required ? ' <span class="req">*</span>' : ""}<div class="xs muted">${esc(f.description || "")}</div></td>
      <td><select class="select" name="m:${esc(f.name)}"><option value="">—</option>${p.columns.map((col) => `<option ${prop[f.name]?.column === col ? "selected" : ""}>${esc(col)}</option>`).join("")}</select></td>
      <td><input class="input" name="k:${esc(f.name)}" ${f.choices?.length ? `list="stk-ch-${esc(f.name)}"` : ""}>${f.choices?.length ? `<datalist id="stk-ch-${esc(f.name)}">${f.choices.map((x) => `<option value="${esc(x)}">`).join("")}</datalist>` : ""}</td>
      <td class="xs">${prop[f.name] ? `${esc(prop[f.name].level)}${prop[f.name].reason ? ` · ${esc(prop[f.name].reason)}` : ""}` : ""}</td></tr>`).join("")}</tbody></table></div>
    <label class="small">Date de connaissance (si le fichier n'a pas de colonne « known_at »)<select class="select" name="m:known_at"><option value="">—</option>${p.columns.map((col) => `<option ${prop.known_at?.column === col ? "selected" : ""}>${esc(col)}</option>`).join("")}</select>
      <input class="input" name="known_at" type="datetime-local"></label>
    <p class="xs muted">La date de connaissance n'est jamais devinée : elle sert à ne jamais réécrire une décision passée.</p>
    <details><summary>Aperçu des 5 premières lignes</summary><div class="table-wrap"><table class="t"><caption class="sr-only">Aperçu des 5 premières lignes</caption><thead><tr>${p.columns.map((x) => `<th>${esc(x)}</th>`).join("")}</tr></thead>
      <tbody>${p.sample.map((r) => `<tr>${p.columns.map((x) => `<td class="xs">${esc(r[x])}</td>`).join("")}</tr>`).join("")}</tbody></table></div></details>
    <div><button class="btn primary sm" type="submit">${icon("check")}Valider et publier</button></div></form><div id="stk-pub-out" role="status" aria-live="polite"></div></div>`;
}

function wirePublish(out, c, p) {
  const f = $("#stk-pub", out);
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const mapping = {}, constants = {};
    let knownAt = null;
    for (const [k, v] of new FormData(f).entries()) {
      if (k.startsWith("m:") && v) mapping[v] = k.slice(2);
      else if (k.startsWith("k:") && v) constants[k.slice(2)] = v;
      else if (k === "known_at" && v) knownAt = v;
    }
    const res = $("#stk-pub-out", out);
    try {
      const r = await api.inv.publish(c.space, { upload_id: p.upload_id, mapping, constants, known_at: knownAt });
      res.innerHTML = `<div class="banner ${r.status === "importe" ? "info" : "warning"}">${icon(r.status === "importe" ? "good" : "info")}<div>
        <b>${r.status === "importe" ? `${num(r.accepted, 0)} ligne(s) publiée(s)` : "Déjà importé à l'identique : rien n'a changé"}</b>${r.rejected ? ` · ${num(r.rejected, 0)} ligne(s) rejetée(s)` : ""}${issues(r)}</div></div>`;
      f.querySelector("button[type=submit]").disabled = true;
    } catch (err) {
      res.innerHTML = `<div class="banner warning">${icon("warning")}<div><b>Rien n'a été publié.</b> ${esc(err.message)}</div></div>`;
    }
  });
}


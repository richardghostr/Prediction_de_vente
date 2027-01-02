// M06-L05 (L05-C) : « Situation des stocks » — périmètre, date de décision, fraîcheur, dernier calcul, état du calcul,
// recalcul selon les droits, accès à la file. Les situations À DÉCIDER sont exclusives (une référence une fois,
// règle fixe du serveur) ; les indicateurs, eux, peuvent se recouvrir et ne sont JAMAIS additionnés. Aucun calcul
// lourd à l'ouverture : seul le résumé déjà calculé est lu (`/inventory/summary`).
import { api } from "../../api.js";
import { $, date, dateTime, esc, exportButton, icon, num, storeName, toast, toastError } from "../../ui.js";
import { LEVELS } from "../../motifs.js";
import { plur } from "./common.js";

// ---------------------------------------------------------------- bandeau des recommandations
export function recBanner(s, c, compact = false) {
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
  // M06-L05 (UX-10) : bandeau court — état, une phrase, dates ; le détail (lignes connues après la décision, limites)
  // reste publié dans des repliables natifs, son résumé toujours visible.
  // M06-L10-BIS (UX-115) : hors « Situation », bandeau d'UNE ligne (état, phrase, date de calcul, lien vers le détail) ;
  // le détail complet (dates, lignes connues après la décision, limites) reste sur « Situation des stocks ».
  if (compact) {
    return `<div class="banner ${kind} stk-banner compact" data-freshness="${st}">${icon(kind === "info" ? "info" : "warning")}<div class="grow">
      <b>${title}</b> <span class="small">${what}</span> <span class="xs muted">Calculé le ${dateTime(r.computed_at)}.</span>
      <a class="small" href="${c.href("stocks", { tab: "apercu" })}">Détail et limites</a>${job}</div>${btn}</div>`;
  }
  const ka = r.known_after_decision;
  return `<div class="banner ${kind} stk-banner" data-freshness="${st}">${icon(kind === "info" ? "info" : "warning", "lg")}<div class="grow">
      <b>${title}</b> <span class="small">${what}</span>
      <div class="xs muted">${dates}</div>
      ${ka?.total ? `<details class="small" data-known-after><summary><b>${num(ka.total, 0)} ligne${ka.total >= 2 ? "s" : ""} importée${ka.total >= 2 ? "s" : ""} après le début du jour de décision, non lue${ka.total >= 2 ? "s" : ""} par ce calcul</b></summary> ${esc(ka.note || "")}${(ka.tables || []).length ? `<ul class="xs" data-known-after-tables>${r.known_after_decision.tables.map((x) => `<li>${esc(x.label)} : ${num(x.rows, 0)} ligne${x.rows >= 2 ? "s" : ""}, la plus récente connue le ${dateTime(x.latest_known_at)} — pas encore utilisée${x.rows >= 2 ? "s" : ""}</li>`).join("")}</ul>` : ""}</details>` : ""}
      <details class="xs muted"><summary>Limites de ces propositions</summary>${esc(r.qualification_simple || "Aide à la décision : aucune commande n'est passée. Une proposition n'est pas une garantie de résultat ; elle n'a pas fait l'objet d'une validation indépendante. Elle n'est qualifiée, à titre expérimental, que pour un commerce de type supermarché.")}
      ${c.expert ? `<div>${esc(r.qualification?.texte || r.qualification || "")}</div><div>${esc(r.warning || "")}</div>` : ""}</details>${job}</div>${btn}</div>`;
}

// L10-D : calcul en tâche de fond ; progression = étapes TERMINÉES (jamais une estimation du temps restant) ;
// annulation entre deux étapes ; le jeu précédent reste affiché et consultable pendant le calcul.
export function wireCompute(el, c, alive) {
  const b = $('[data-act="compute"]', el);
  const box = $("#stk-job", el);
  const show = (j) => {
    if (!box) return;
    // un seul message par état (UX-10 : jamais deux phrases « annulé » côte à côte)
    if (!j || j.state !== "en_cours") { box.innerHTML = j && ["echec", "annule", "interrompu"].includes(j.state) ? `<div class="small" style="margin-top:6px" data-job-state="${esc(j.state)}"><span class="badge warning">Dernier calcul : ${esc(j.state === "annule" ? "annulé" : j.state === "echec" ? "en échec" : "interrompu")}</span> ${esc(j.error?.message || j.state_text || "")}</div>` : ""; return; }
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

// Unités de décompte, écrites à côté de chaque indicateur (références ≠ lignes de commande ≠ lots).
const COUNT_UNIT = { references: "références", rupture: "références", rupture_avant_livraison: "références", surstock: "références",
  commandes: "références", retard: "lignes de commande", peremption: "lots", a_examiner: "références", propositions: "références" };

export function situation(body, c, s) {
  const p = s.priorities;
  const q = s.quality || {};
  const cats = (p?.categories || []).filter((x) => x.count > 0);
  const r = s.recommendations;
  const f = r?.stale?.freshness;
  const scope = c.params.store ? storeName(c.params.store) : "tout le réseau";
  const toQueue = (extra = {}) => c.href("stocks", { tab: "produits", ...extra });
  // 1. Contexte : ce que décrit la page (périmètre, dates, fraîcheur, calcul)
  const facts = `<dl class="sit-facts">
      <div><dt>Périmètre</dt><dd>${esc(scope)} · ${num(q.total || 0, 0)} référence${(q.total || 0) >= 2 ? "s" : ""} magasin × produit</dd></div>
      <div><dt>Date de décision</dt><dd>${r ? date(r.decision_date) : s.reference_date ? `${date(s.reference_date)} <span class="muted">(aucun calcul)</span>` : "—"}</dd></div>
      <div><dt>Recommandations</dt><dd>${r ? `<span class="tag ${f?.status === "actuelle" ? "good" : "warning"}">${esc({ actuelle: "du jour", historique: "historiques", perimee: "périmées" }[f?.status] || "état inconnu")}</span> calculées le ${dateTime(r.computed_at)}` : '<span class="muted">non calculées</span>'}</dd></div>
      <div><dt>Relevés de stock</dt><dd>${num(q.stock_connu || 0, 0)} sur ${num(q.total || 0, 0)} références${f?.latest_stock_date ? ` · dernier : ${date(f.latest_stock_date)}` : ""}</dd></div>
    </dl>`;
  // 2. À décider : catégories exclusives (somme = total, sans double comptage)
  const decide = p ? `<section class="card sit-decide" aria-labelledby="sit-d"><div class="card-head"><div><h2 id="sit-d">À décider</h2>
      <div class="sub">${p.total ? `${num(p.total, 0)} référence${p.total >= 2 ? "s" : ""} à examiner, chacune comptée une seule fois, dans cet ordre` : "Aucune référence à examiner selon les règles publiées"}${p.actionable === false ? " · <b>consultation historique</b> : ces situations décrivent la date de décision du jeu, pas aujourd'hui" : ""}</div></div>
      ${p.total ? `<a class="btn primary" href="${toQueue()}">${icon("table")}Ouvrir la file de travail</a>` : ""}</div>
      ${cats.length ? `<ul class="sit-cats">${cats.map((x) => `<li><a href="${toQueue({ flag: x.key })}"><span class="sit-n num">${num(x.count, 0)}</span><span class="sit-l">${esc(x.title)}</span></a>
        <span class="xs muted">${esc(x.rule)}</span></li>`).join("")}</ul>` : `<div class="card-body"><p class="small">${q.total ? "Rien à décider selon les règles publiées. Cela ne garantit pas l'absence de risque : seules les situations calculables sont évaluées." : "Aucune référence suivie : importez des relevés de stock (Données et modèles)."}</p></div>`}
      <details class="xs muted sit-rules"><summary>Règles utilisées</summary><ol>${p.categories.map((x) => `<li><b>${esc(x.title)}</b> : ${esc(x.rule)}</li>`).join("")}</ol><p>${esc(p.note)}</p></details>
    </section>` : "";
  // 3. Indicateurs : uniquement les calculables, chacun ouvre la file filtrée ; ils peuvent se recouvrir
  const ind = (k) => {
    const unit = COUNT_UNIT[k.key] || "";
    const v = k.unavailable ? `<span class="muted">indisponible</span> <span class="xs muted">— ${esc(k.unavailable)}</span>` : `<b class="num">${num(k.value, 0)}</b> <span class="muted">${esc(Math.abs(k.value) < 2 ? unit.replace(/s\b/g, "") : unit)}</span>`;
    const inner = `<span class="sit-il">${esc(k.label)}</span><span class="sit-iv">${v}</span>`;
    return k.flag && !k.unavailable ? `<li><a href="${toQueue({ flag: k.flag })}">${inner}</a></li>` : `<li><span>${inner}</span></li>`;
  };
  const inds = `<section class="card sit-ind" aria-labelledby="sit-i"><div class="card-head"><div><h2 id="sit-i">Indicateurs</h2>
      <div class="sub">Une référence peut figurer dans plusieurs indicateurs : ils ne s'additionnent pas.</div></div></div>
      <ul class="sit-list">${(s.indicators || []).map(ind).join("")}</ul></section>`;
  // 4. Niveaux et données
  const lv = s.levels || {};
  const levels = `<section class="card sit-lv" aria-labelledby="sit-l"><div class="card-head"><div><h2 id="sit-l">Niveaux du calcul</h2>
      <div class="sub">Ce que vous pouvez faire du résultat ; un niveau n'est pas une garantie de réussite</div></div></div>
      <ul class="sit-list">${["A", "B", "C"].map((k) => `<li><a href="${toQueue({ level: k })}"><span class="sit-il"><span class="badge ${LEVELS[k].cls}">${k}</span> ${esc(LEVELS[k].name)}</span><span class="sit-iv"><b class="num">${num(lv[k] || 0, 0)}</b> <span class="muted">référence${(lv[k] || 0) === 1 ? "" : "s"}</span></span></a>
        <span class="xs muted">${esc(LEVELS[k].text)}</span></li>`).join("")}</ul>
      <p class="small sit-data">${plur(q.recommandation_calculee || 0, "référence")} avec une recommandation · ${num(q.donnees_manquantes || 0, 0)} sans relevé de stock.
        ${c.canWrite ? `<a href="${c.href("stocks", { tab: "preparation" })}">Ce qu'il manque et comment le compléter</a>` : ""}</p></section>`;
  body.innerHTML = `${facts}<div class="sit-grid">${decide}<div class="sit-side">${inds}${levels}</div></div>
    <p class="xs muted">${esc(s.note || "")} Horizon ne passe aucune commande.</p>`;
}

/** En-tête commun : titre, exports, bandeau du calcul (fraîcheur, recalcul selon les droits). */
export function headHtml(c, s, title, compact = false) {
  return `<div class="page-head">
      <div><h1>${esc(title)}</h1></div>
      <div class="row wrap">
        ${exportButton(c, api.inv.exportUrl(c.space, "inventaire"), `inventaire-${c.space}.csv`, "Exporter l'inventaire")}
        ${s.recommendations && c.can?.export ? exportButton(c, api.inv.exportUrl(c.space, "recommandations"), `recommandations-${c.space}.csv`, "Exporter les recommandations") : ""}
      </div>
    </div>
    ${recBanner(s, c, compact)}`;
}



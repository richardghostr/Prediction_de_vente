// Prévoir › Événements à venir (M06-L02, enrichi en M06-L07). Ce que le modèle ACTIF lit réellement d'un plan
// (capacités déclarées par le registre des modèles, contrat d'information M04), statut de chaque promotion déclarée
// (déclarée → prise en compte, ou ignorée), puis la carte du plan (`plan.js`, inchangée : dépôt réservé aux rôles
// autorisés, aucun accès pour un espace de démonstration ; le serveur reste l'autorité, 403).
// Un prix saisi dans un plan n'est jamais lu par la prévision (dernier prix connu prolongé, D-M04-21).
import { api } from "../api.js";
import { planSlot, wirePlan } from "./plan.js";
import { dateWeek, empty, esc, num, plural } from "../ui.js";

const STATUS = [
  ["Déclaré", "présent dans votre plan."],
  ["Connu à l'origine", "sa date tombe dans la période prévue, après vos dernières ventes."],
  ["Utilisable", "le modèle actif sait lire ce type d'information."],
  ["Pris en compte", "déclaré, connu et utilisable : il change la prévision."],
  ["Ignoré", "le modèle actif ne lit pas cette information (ou c'est un prix : jamais lu d'un plan)."],
  ["Simulation", "testé seulement dans un scénario d'une fiche produit, comparé à la prévision de référence ; rien n'est enregistré."],
];

export async function render(el, c, alive = () => true) {
  const head = `<div class="page-head"><div><h1>Événements à venir</h1>
    <p>Promotions annoncées pour les jours à venir, et ce que la prévision en fait réellement.</p></div></div>`;
  if (!c.summary?.has_data) {
    el.innerHTML = head + `<div class="card">${empty({ ic: "calendar", title: "Aucune donnée de ventes", text: "Importez d'abord l'historique des ventes : le plan s'applique aux produits connus de l'espace." })}</div>`;
    return;
  }
  const canPlan = !c.readOnly && c.can?.write;
  el.innerHTML = head + '<div id="ev-reading"></div>' + (canPlan ? planSlot() : `<div class="card">${empty({ ic: "shield", title: "Consultation seulement",
    text: c.readOnly ? "Un espace de démonstration ne reçoit pas de plan." : "Le dépôt et le retrait d'un plan sont réservés aux analystes et aux administrateurs de l'organisation." })}</div>`);
  const plan = canPlan ? wirePlan(el, c) : null;
  if (c.summary?.run) {
    try {
      const o = await api.forecastOverview(c.space, 28);
      const box = alive() ? el.querySelector("#ev-reading") : null;
      if (box) box.innerHTML = readingHtml(o, c);
    } catch { /* lecture indisponible : la carte du plan reste utilisable */ }
  }
  await plan;
}

function readingHtml(o, c) {
  const p = o.context?.plan || {};
  const used = !!p.promotions_used;
  const unknown = p.model_reads_plan === null;
  const ev = o.events || [];
  const verdict = unknown ? ["warning", "Usage des promotions inconnu", "Les capacités du modèle actif n'ont pas pu être lues."]
    : p.promotions_learnable === false ? ["", "Aucune promotion dans l'historique", "Vos ventes ne contiennent aucun jour de promotion : aucun effet n'a pu être appris, quel que soit le modèle. Une promotion déclarée ne changerait pas la prévision."]
    : used ? ["good", "Promotions prises en compte", "Le modèle actif lit les promotions déclarées : elles changent la prévision des jours concernés."]
      : ["warning", "Promotions ignorées par le modèle actif", "Le modèle actif n'utilise pas les promotions : une promotion déclarée ne change pas sa prévision. Elle reste signalée sur le graphique et dans la liste."];
  const cat = p.catalog || [];
  return `<div class="grid g-main" style="align-items:start;margin-bottom:16px">
    <div class="card"><div class="card-head"><div><h2>Ce que la prévision lit</h2><div class="sub">Modèle actif : ${esc(o.context?.model?.label || p.model || "—")}</div></div>
      <span class="badge ${verdict[0]}">${esc(verdict[1])}</span></div>
      <div class="card-body"><p>${esc(verdict[2])}</p>
        <p class="small muted" style="margin-top:8px">${esc(p.price_note || "Un prix saisi dans un plan n'est pas lu par la prévision.")}</p>
        <h3 class="small strong" style="margin-top:14px">Promotions déclarées, 28 prochains jours</h3>
        ${ev.length ? `<ul class="ev-list">${ev.map((e) => `<li><span>${esc(dateWeek(e.date))}</span><span class="muted small">${plural(e.promo_series, "série", "séries")}</span>
          <span class="badge ${used ? "good" : unknown ? "warning" : ""}">${used ? "pris en compte" : unknown ? "inconnu" : "ignoré"}</span></li>`).join("")}</ul>`
          : '<p class="small muted">Aucune promotion déclarée sur cette période.</p>'}
        <p class="xs muted" style="margin-top:10px">Tester l'effet d'une promotion sur un produit : ouvrez sa fiche depuis <a href="${c.href("forecasts")}">Prévisions</a> (simulation comparée à la prévision de référence, sans rien enregistrer)${used ? "" : " ; avec ce modèle, le scénario ne changera pas la prévision"}.</p>
      </div></div>
    <div class="card"><div class="card-head"><div><h2>Capacités des modèles</h2><div class="sub">Déclarées par le catalogue des modèles ; la sélection reste celle des vérifications.</div></div></div>
      <div class="card-body flush"><div class="table-wrap"><table class="t"><caption class="sr-only">Lecture des promotions et des prix d'un plan, par modèle</caption>
        <thead><tr><th scope="col">Modèle</th><th scope="col">Promotions d'un plan</th><th scope="col">Prix d'un plan</th></tr></thead>
        <tbody>${cat.map((m) => `<tr><th scope="row">${esc(m.label)}${m.model === p.model ? ' <span class="badge accent">actif</span>' : ""}</th>
          <td>${m.reads_promotions === "si_membre" ? "si l'un de ses membres les lit" : m.reads_promotions ? "lues" : "non lues"}</td><td class="muted">non lus</td></tr>`).join("")}</tbody></table></div></div>
      <details class="card-body" style="border-top:1px solid var(--border)"><summary class="small strong" style="cursor:pointer">Statuts d'un événement</summary>
        <dl class="fq-list" style="margin-top:8px">${STATUS.map(([t, d]) => `<div class="fq"><dt>${esc(t)}</dt><dd class="small">${esc(d)}</dd></div>`).join("")}</dl></details></div>
  </div>`;
}

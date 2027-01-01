// Approvisionner (M05-L09 → M06-L05). Routeur des quatre fonctions — Situation des stocks, Produits à suivre (file de
// travail), Suivi des décisions, Fournisseurs — et des deux rubriques rattachées à « Données et modèles »
// (préparation, imports et saisie). Les anciennes adresses `?tab=…` restent valides (mêmes clés) ; `p=magasin|produit`
// ouvre la fiche unique depuis n'importe quelle rubrique, la page d'origine restant en place derrière elle.
//
// Règles (inchangées depuis M05) : tout chiffre vient du serveur (aucune règle de décision ici) ; l'interface n'envoie
// jamais un niveau, une qualification, un quantile ni une quantité retenue (seulement des hypothèses de simulation et
// des déclarations) ; une donnée indisponible s'affiche « inconnue », jamais 0 ; aucune somme d'unités ni de devises.
import { api } from "../api.js";
import { $, empty, esc, skeleton } from "../ui.js";
import { parseRef } from "../stock_queue.js";
import { headHtml, situation, wireCompute } from "./stk/situation.js";
import * as queue from "./stk/queue.js";
import { renderItem } from "./stk/item.js";
import { followup, suppliers } from "./stk/followup.js";
import { imports, preparation } from "./stk/prep.js";

const TABS = {
  apercu: "Situation des stocks", produits: "Produits à suivre", suivi: "Suivi des décisions", fournisseurs: "Fournisseurs",
  preparation: "Stocks : préparation des données", imports: "Stocks : imports et saisie",
};
const BACK = { apercu: "Retour à la situation", suivi: "Retour au suivi", fournisseurs: "Retour aux fournisseurs",
  preparation: "Retour à la préparation", imports: "Retour aux imports" };

let cur = null;              // { tab, el }

export async function render(el, c, alive) {
  const tab = TABS[c.params.tab] ? c.params.tab : "apercu";
  cur = { tab, el };
  if (tab === "produits") { await queue.render(el, c, alive); return; }
  el.innerHTML = skeleton(2);
  const s = await api.inv.summary(c.space);
  if (!alive()) return;
  el.innerHTML = `<div id="stk-main">${headHtml(c, s, TABS[tab], tab !== "apercu")}<div id="stk-body"></div></div>
    <section id="stk-detail" class="stk-full" aria-label="Fiche de la référence" tabindex="-1" hidden></section>`;
  wireCompute(el, c, alive);
  const body = $("#stk-body", el);
  try {
    if (tab === "apercu") situation(body, c, s);
    else if (tab === "suivi") await followup(body, c, alive);
    else if (tab === "fournisseurs") await suppliers(body, c, alive);
    else if (tab === "preparation") await preparation(body, c, alive, s);
    else await imports(body, c, alive);
  } catch (e) {
    if (e?.aborted || !alive()) return;
    body.innerHTML = empty({ ic: "critical", title: "Rubrique indisponible", text: esc(e.message) });
  }
  if (alive()) select(c);
}

/** Changement du seul paramètre `p` (app.js) : la page reste, la fiche s'ouvre ou se ferme. */
export function select(c) {
  if (!cur || !document.body.contains(cur.el)) return;
  if (cur.tab === "produits") { queue.select(c); return; }
  const main = $("#stk-main", cur.el), det = $("#stk-detail", cur.el);
  if (!main || !det) return;
  const ref = parseRef(c.params.p);
  if (!ref) {
    const last = det.dataset.ref;
    det.hidden = true; main.hidden = false; det.innerHTML = ""; delete det.dataset.ref;
    if (last) {
      const y = Number(det.dataset.y || 0);
      const [s, p] = last.split("|");
      requestAnimationFrame(() => {
        window.scrollTo(0, y);
        main.querySelector(`tr[data-s="${CSS.escape(s)}"][data-p="${CSS.escape(p || "")}"]`)?.focus({ preventScroll: true });
      });
    }
    return;
  }
  if (det.hidden) det.dataset.y = String(window.scrollY);
  main.hidden = true; det.hidden = false;
  window.scrollTo(0, 0);
  renderItem(det, c, ref, { nav: { onBack: () => c.setParams({ p: null }), backLabel: BACK[cur.tab] || "Retour", level: 1 } })
    .then(() => $("#fi-title", det)?.focus({ preventScroll: true }));
}

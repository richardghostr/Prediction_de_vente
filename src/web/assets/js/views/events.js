// M06-L02 : Prévoir › Événements à venir. Page dédiée au plan des promotions et des prix annoncés (carte de
// `plan.js`, inchangée, auparavant rangée dans Données). Mêmes droits qu'avant : dépôt réservé aux rôles
// autorisés, aucun accès pour un espace de démonstration ; le serveur reste l'autorité (403).
import { planSlot, wirePlan } from "./plan.js";
import { empty } from "../ui.js";

export async function render(el, c) {
  const head = `<div class="page-head"><div><h1>Événements à venir</h1>
    <p>Promotions et prix annoncés pour les jours à venir. Ils servent à signaler les périodes particulières ; leur prise en compte par la prévision est indiquée dans la carte.</p></div></div>`;
  if (!c.summary?.has_data) {
    el.innerHTML = head + `<div class="card">${empty({ ic: "calendar", title: "Aucune donnée de ventes", text: "Importez d'abord l'historique des ventes : le plan s'applique aux produits connus de l'espace." })}</div>`;
    return;
  }
  if (c.readOnly || !c.can?.write) {
    el.innerHTML = head + `<div class="card">${empty({ ic: "shield", title: "Consultation seulement",
      text: c.readOnly ? "Un espace de démonstration ne reçoit pas de plan." : "Le dépôt et le retrait d'un plan sont réservés aux analystes et aux administrateurs de l'organisation." })}</div>`;
    return;
  }
  el.innerHTML = head + planSlot();
  await wirePlan(el, c);
}

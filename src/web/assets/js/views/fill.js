// M06-L02 : Données et modèles › Compléter un fichier. Page dédiée à la carte de `fillfile.js` (inchangée,
// auparavant dans Prévisions). Disponible quand des prévisions existent ; le serveur reste l'autorité.
import { fillSlot, wireFill } from "./fillfile.js";
import { empty } from "../ui.js";

export async function render(el, c) {
  const head = `<div class="page-head"><div><h1>Compléter un fichier</h1>
    <p>Déposez votre liste de produits avec une colonne de quantités vide : Horizon la remplit avec ses prévisions. Le fichier déposé n'est pas modifié.</p></div></div>`;
  const s = c.summary || {};
  if (!s.has_data || !s.run) {
    el.innerHTML = head + `<div class="card">${empty({ ic: "upload", title: "Pas encore de prévisions",
      text: !s.has_data ? "Importez d'abord l'historique des ventes, puis lancez un entraînement." : "Lancez un entraînement : le fichier est rempli avec les prévisions du modèle en service." })}</div>`;
    return;
  }
  el.innerHTML = head + fillSlot();
  wireFill(el, { ...c, params: { ...c.params, fill: "1" } });
}

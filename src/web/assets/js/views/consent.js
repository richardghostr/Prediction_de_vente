// M03-L09 — Autorisation d'entraînement liée à UNE version de données.
//
// Le serveur décide (POST /train refuse `training_consent_required` tant que la version ACTIVE n'est pas
// autorisée) ; cette fenêtre ne fait que recueillir l'accord explicite et l'enregistrer pour cette version-là.
// Elle n'est jamais une protection : masquer le bouton ne changerait rien côté serveur.
import { api } from "../api.js";
import { $, closeLayer, esc, icon, openModal } from "../ui.js";

/** Demande l'accord pour la version `vid` ; rend une promesse : true (accord enregistré) ou false (annulé).
 *  `vid` absent : espace antérieur sans version ; le serveur crée d'abord une version « historique » qui décrit
 *  les données actuelles (rien n'est modifié), puis enregistre l'accord pour elle. */
export function askTrainingConsent(c, vid, { start, end } = {}) {
  return new Promise((resolve) => {
    let done = false;
    const finish = (v) => { if (!done) { done = true; resolve(v); } };
    const p = openModal(`<form id="consent-form">
      <div class="modal-head"><h2>Autoriser la préparation des prévisions</h2>
        <p class="muted small" style="margin-top:4px">Une autorisation vaut pour <b>cette version</b> de vos ventes uniquement.</p></div>
      <div class="modal-body stack tight">
        <p class="small">Horizon va apprendre sur vos ventes${start && end ? ` du <b>${esc(start)}</b> au <b>${esc(end)}</b>` : ""} pour préparer vos prévisions.
          Les calculs restent sur ce serveur, dans l'espace de votre entreprise.</p>
        ${vid ? "" : `<p class="small muted">Vos données actuelles seront d'abord enregistrées comme une version (sans être modifiées) : c'est cette version que vous autorisez.</p>`}
        <p class="small muted">Si vous importez plus tard de nouvelles ventes (ou une correction), une nouvelle autorisation vous sera demandée : elle n'est jamais reportée d'office sur d'autres données.</p>
        <label class="small" style="display:flex;gap:8px;align-items:flex-start;margin-top:6px"><input type="checkbox" id="consent-ok">
          J'autorise l'utilisation de cette version de nos ventes pour préparer les prévisions.</label>
        <div id="consent-err" class="small" role="alert" style="color:var(--critical-ink)"></div></div>
      <div class="modal-foot"><button type="button" class="btn" data-close>Annuler</button>
        <button class="btn primary" type="submit" disabled>${icon("check")}Autoriser et préparer</button></div></form>`, () => finish(false));
    const f = $("#consent-form", p), ok = $("#consent-ok", p), btn = $("button[type=submit]", f);
    setTimeout(() => ok.focus(), 50);
    ok.addEventListener("change", () => { btn.disabled = !ok.checked; });
    f.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (btn.disabled) return;
      btn.disabled = true;                                   // pas de double envoi
      try {
        await api.grantTrainingConsent(c.space, vid);
        done = true; resolve(true);
        closeLayer();
      } catch (err) {
        $("#consent-err", p).textContent = err.message || "Autorisation non enregistrée.";
        btn.disabled = false;
      }
    });
  });
}

/** Lance la préparation ; si la version active n'est pas encore autorisée, demande l'accord d'abord.
 *  Rend true si la préparation est lancée, false si l'utilisateur a renoncé. Toute autre erreur remonte. */
export async function trainWithConsent(c, period) {
  try {
    await api.train(c.space);
    return true;
  } catch (e) {
    if (e.code !== "training_consent_required") throw e;
    const vid = e.detail?.dataset_version_id || null;
    if (!vid && !e.detail?.needs_initialization) throw e;
    if (!(await askTrainingConsent(c, vid, period))) return false;
    await api.train(c.space);
    return true;
  }
}

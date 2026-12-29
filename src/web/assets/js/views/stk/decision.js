// M06-L05 (L05-H) : décision humaine et suivi, depuis la fiche, par le SEUL journal M05 (`/inventory/journal/*`).
// Proposé (calcul) ≠ simulé (hypothèse) ≠ déclaré (votre retour) ≠ commandé / reçu (données importées) ≠ observé
// (relevés). Une déclaration n'est pas une preuve de commande. Aucune acceptation en masse ; double soumission
// empêchée (bouton désactivé + identifiant de requête réutilisé : le serveur rend le même événement) ; un conflit
// (retour existant, déjà corrigé, jeu périmé) demande un rechargement, jamais un écrasement.
import { api } from "../../api.js";
import { $, date, esc, icon, num, toast } from "../../ui.js";
import { RECON } from "../../motifs.js";
import { plur, qty, unitWord } from "./common.js";

export const STATUS_OPTS = [["suivie", "Suivie : je retiens la quantité proposée"], ["modifiee", "Modifiée : je retiens une autre quantité"],
  ["refusee", "Refusée : je ne commande pas"], ["reportee", "Reportée : je décide plus tard"], ["commande_externe", "Commande passée hors proposition"]];
const NEEDS_QTY = { modifiee: true, commande_externe: false, suivie: false, refusee: null, reportee: null };

const rid = () => (crypto.randomUUID ? crypto.randomUUID().replace(/-/g, "") : Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join(""));

/**
 * Section « décision et suivi ». `j` = réponse de `journalItem` ; `onDone(cur)` : appelée après un enregistrement
 * réussi (la file passe à la référence suivante). Renvoie une promesse résolue quand le formulaire est posé.
 */
export function decisionHtml(c, d, r, j, motifs) {
  const cur = currentDecision(d, r, j);
  const fresh = d.stale?.freshness;
  const notToday = fresh && fresh.status !== "actuelle";
  const state = cur ? `<dl class="dl small dec-state" data-dec-status="${esc(cur.status || "")}">
      <dt>Proposé (calcul du ${date(cur.decision_date)})</dt><dd>${cur.proposal != null ? qty(cur.proposal, cur.unit) : '<span class="muted">aucune quantité proposée</span>'}</dd>
      <dt>Déclaré (votre retour)</dt><dd><b>${esc(cur.status_text)}</b>${cur.retained_quantity != null ? ` · ${qty(cur.retained_quantity, cur.unit)}` : ""}${cur.feedback_corrections ? ` <span class="xs muted">(${plur(cur.feedback_corrections, "correction")}, historique conservé)</span>` : ""}</dd>
      <dt>Commandé (commandes importées)</dt><dd>${esc(RECON[cur.reconciliation] || cur.reconciliation || "inconnu")}</dd>
    </dl>` : `<p class="small muted">Aucune décision figée pour cette référence dans le jeu affiché${r ? "" : " (recommandations non calculées)"} : rien à déclarer.</p>`;
  let form = "";
  if (cur && !c.canWrite) form = `<p class="small muted" data-dec-readonly>Consultation seule : la déclaration d'une décision est réservée aux analystes et administrateurs.</p>`;
  else if (cur) {
    form = `<form id="stk-fb" class="dec-form" novalidate>
      <fieldset><legend class="small">Votre décision</legend>
        ${STATUS_OPTS.map(([k, l]) => {
          const off = k === "suivie" && cur.proposal == null;           // aucune quantité proposée : rien à « suivre »
          return `<label class="check-row${off ? " is-off" : ""}"><input type="radio" name="status" value="${k}" ${cur.status === k && !off ? "checked" : ""} ${off ? "disabled" : ""} required><span>${esc(l)}${off ? ' <span class="xs muted">(aucune quantité proposée)</span>' : ""}</span></label>`;
        }).join("")}
      </fieldset>
      <div class="dec-grid">
        <label class="small" for="fb-q">Quantité retenue${cur.unit ? ` (${esc(unitWord(2, cur.unit))})` : ""}<input class="input" id="fb-q" name="quantity" type="number" min="0" step="any" inputmode="decimal" placeholder="${cur.proposal != null ? esc(num(cur.proposal)) : "à saisir"}" aria-describedby="fb-q-h"><span class="xs muted" id="fb-q-h">Obligatoire si « modifiée » ; sans objet si refusée ou reportée.</span></label>
        <label class="small" for="fb-m">Motif (facultatif)<select class="select" id="fb-m" name="motif"><option value="">—</option>${Object.entries(motifs || {}).map(([k, l]) => `<option value="${esc(k)}">${esc(l)}</option>`).join("")}</select></label>
        <label class="small" for="fb-c">Commentaire (facultatif)<input class="input" id="fb-c" name="comment" maxlength="300"></label>
      </div>
      ${notToday ? `<p class="small"><span class="badge warning">${fresh.status === "perimee" ? "Recommandation périmée" : "Consultation historique"}</span> votre déclaration sera enregistrée avec cet état ; elle ne vaut pas décision du jour.</p>` : ""}
      <div class="dec-actions"><button class="btn primary sm" type="submit">${icon("check")}${cur.feedback_id ? "Enregistrer une correction" : "Enregistrer ma décision"}</button>
        <span class="xs muted">Aucune commande n'est passée ni transmise à un fournisseur.</span></div>
      <div id="stk-fb-out" role="status" aria-live="polite"></div>
    </form>`;
  }
  // événements identiques consécutifs (même jour, même texte : un recalcul du même jour) regroupés avec leur nombre
  const tl = [];
  for (const x of (j?.timeline || []).slice().reverse()) {
    const p = tl[tl.length - 1];
    if (p && p.date === x.date && p.text === x.text && p.kind === x.kind) p.n += 1; else tl.push({ ...x, n: 1 });
  }
  const nEvents = tl.reduce((s, x) => s + x.n, 0);
  const timeline = `<details class="dec-tl" ${tl.length ? "open" : ""}><summary>Historique de la référence (${num(nEvents, 0)} événement${nEvents >= 2 ? "s" : ""} réel${nEvents >= 2 ? "s" : ""})</summary>
    ${tl.length ? `<ol class="small tl">${tl.map((x) => `<li data-kind="${esc(x.kind)}"><span class="tl-d">${date(x.date)}</span> ${esc(x.text)}${x.n > 1 ? ` <span class="xs muted">(× ${num(x.n, 0)}${x.kind === "decision" ? ", un par calcul du même jour" : ""})</span>` : ""}${x.by && c.expert ? ` <span class="xs muted">(${esc(x.by)})</span>` : ""}</li>`).join("")}</ol>` : '<p class="small muted">Aucun événement.</p>'}
    <p class="xs muted">${esc(j?.note || "Seuls des événements réels apparaissent : décisions figées, vos retours, rapprochements, commandes et réceptions déclarées.")}</p></details>`;
  return { html: state + form + timeline, cur };
}

export function currentDecision(d, r, j) {
  if (!j || !r) return null;
  return j.decisions.find((x) => x.series_key === r.series_key && x.decision_date === d.reference_date) || j.decisions[0] || null;
}

/** Câblage du formulaire. `reload()` relit la fiche ; `onDone(cur)` après succès. */
export function wireDecision(box, c, cur, { reload, onDone }) {
  const f = $("#stk-fb", box);
  if (!f || !cur) return;
  let pending = null;                          // identifiant réutilisé tant que la même saisie est renvoyée
  let lastKey = "";
  const q = f.quantity;
  const sync = () => {
    const st = f.status.value;
    q.disabled = NEEDS_QTY[st] === null;
    if (q.disabled) q.value = "";
    q.required = NEEDS_QTY[st] === true;
  };
  f.addEventListener("change", sync);
  sync();
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const out = $("#stk-fb-out", f);
    const fd = Object.fromEntries(new FormData(f).entries());
    if (!fd.status) { out.innerHTML = `<p class="small"><span class="badge warning">Choix requis</span> indiquez votre décision.</p>`; f.querySelector("input[name=status]")?.focus(); return; }
    if (fd.status === "modifiee" && (fd.quantity ?? "") === "") { out.innerHTML = `<p class="small"><span class="badge warning">Quantité requise</span> indiquez la quantité retenue.</p>`; q.focus(); return; }
    const body = { decision_id: cur.decision_id, status: fd.status };
    if (fd.quantity != null && fd.quantity !== "") body.quantity = Number(String(fd.quantity).replace(",", "."));
    if (fd.motif) body.motif = fd.motif;
    if (fd.comment) body.comment = fd.comment;
    if (cur.feedback_id) body.corrects = cur.feedback_id;
    const key = JSON.stringify(body);
    if (key !== lastKey) { pending = rid(); lastKey = key; }
    body.request_id = pending;
    const btn = $("button[type=submit]", f);
    if (btn.disabled) return;
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    out.innerHTML = `<p class="small">Enregistrement…</p>`;
    try {
      await api.inv.feedback(c.space, body);
      pending = null; lastKey = "";
      toast("Décision enregistrée", "Déclaration seulement : aucune commande n'a été passée ni transmise.", 3600, "good");
      onDone?.(cur);
    } catch (err) {
      btn.disabled = false;
      btn.removeAttribute("aria-busy");
      const conflict = err?.status === 409 || err?.status === 404;
      out.innerHTML = `<div class="banner warning">${icon("warning")}<div><b>${conflict ? "Non enregistré : la situation a changé" : "Non enregistré"}</b> ${esc(err.message)}
        ${conflict ? ` <button class="btn sm" type="button" data-dec-reload>${icon("refresh")}Recharger la fiche</button>` : ""}</div></div>`;
      $("[data-dec-reload]", out)?.addEventListener("click", () => reload());
    }
  });
}

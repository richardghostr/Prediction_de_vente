// M06-L05 (L05-G) : simulateur « et si… » de la fiche. Seuls les paramètres RÉELS du service sont proposés
// (`ScenarioBody` : quantité, délai, retard de réception, stock de départ, conditionnement, stock minimal) ; le calcul
// est fait par le serveur (`views.simulate` → `position.project`), jamais ici. Aucune donnée, commande ni décision
// n'est modifiée ; aucun niveau n'est promu (un scénario n'est pas une proposition A).
// États : disponible · invalide · incompatible · en cours · ancien · erreur · non autorisé. Une réponse ancienne ne
// remplace jamais une plus récente (séquenceur) ; « Rétablir l'initial » efface le scénario et redessine la référence.
import { api } from "../../api.js";
import { $, date, esc, icon, num } from "../../ui.js";
import { SCENARIO_FIELDS as FIELDS, latest, simulationSummary, validateScenario as validate } from "../../stock_queue.js";
import { isNum, qty } from "./common.js";

export function simulatorHtml(c, r) {
  if (!c.can?.simulate) {
    return `<p class="small muted" data-sim-state="non_autorise">Simulation réservée aux analystes et administrateurs : votre rôle permet la consultation seule.</p>`;
  }
  if (!r?.projection_days) {
    return `<p class="small muted" data-sim-state="incompatible">Simulation impossible : aucune projection pour cette référence (voir les motifs ci-dessus).</p>`;
  }
  const prop = r.quantities?.proposal;
  const lead = r.protection?.lead_days;
  return `<form id="stk-sim" class="sim-form" novalidate>
      ${FIELDS.map(([k, label, o]) => `<label class="small" for="sim-${k}">${esc(label)}
        <input class="input" id="sim-${k}" name="${k}" type="number" inputmode="decimal" ${o.min != null && o.min > -1e9 ? `min="${o.min}"` : ""} ${o.max != null && o.max < 1e9 ? `max="${o.max}"` : ""} step="${o.step}"
          placeholder="${k === "quantity" && isNum(prop) ? esc(num(prop)) : k === "lead_days" && isNum(lead) ? esc(num(lead)) : "inchangé"}" aria-describedby="sim-e-${k}">
        <span class="xs field-err" id="sim-e-${k}"></span></label>`).join("")}
      <div class="sim-actions">
        <button class="btn primary sm" type="submit">${icon("play")}Simuler</button>
        <button class="btn ghost sm" type="button" data-sim-reset disabled>${icon("refresh")}Rétablir l'initial</button>
      </div>
    </form>
    <p class="xs muted">Hypothèses seulement : aucune donnée, aucune commande ni décision n'est modifiée. Champ vide = valeur du calcul (${isNum(prop) ? `quantité ${esc(num(prop))}` : "aucune quantité proposée"}${isNum(lead) ? `, délai ${esc(num(lead))} j` : ", délai inconnu"}). Seule la politique de référence est simulée.</p>
    <div id="stk-sim-out" role="status" aria-live="polite" data-sim-state="disponible"></div>`;
}

const STATE_TEXT = { en_cours: "Simulation en cours…", ancien: "Résultat ancien", erreur: "Erreur", invalide: "Saisie invalide", incompatible: "Simulation impossible" };

/**
 * Câblage. `onScenario(days|null, minimum)` redessine la projection (null = référence seule). `d.set_id` : jeu affiché ;
 * un résultat calculé sur un autre jeu est signalé « ancien » (jamais présenté comme actuel).
 */
export function wireSimulator(box, c, d, r, onScenario) {
  const f = $("#stk-sim", box);
  const out = $("#stk-sim-out", box);
  if (!f || !out) return () => {};
  const seq = latest();
  const reset = $("[data-sim-reset]", f);
  const setState = (st, html) => { out.dataset.simState = st; out.innerHTML = html; };
  const clearErrs = () => {
    f.querySelectorAll(".field-err").forEach((x) => { x.textContent = ""; });
    f.querySelectorAll("[aria-invalid]").forEach((x) => x.removeAttribute("aria-invalid"));
  };
  f.addEventListener("input", () => { if (out.dataset.simState === "disponible" && out.innerHTML) out.dataset.simState = "modifie"; });
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearErrs();
    const { errs, body } = validate(Object.fromEntries(new FormData(f).entries()));
    if (Object.keys(errs).length) {
      for (const [k, m] of Object.entries(errs)) { const n = $(`#sim-e-${k}`, f); if (n) n.textContent = m; $(`#sim-${k}`, f)?.setAttribute("aria-invalid", "true"); }
      $(`#sim-${Object.keys(errs)[0]}`, f)?.focus();
      setState("invalide", `<p class="small"><span class="badge warning">${STATE_TEXT.invalide}</span> corrigez les champs signalés.</p>`);
      return;
    }
    const t = seq.next();
    setState("en_cours", `<p class="small"><span class="spinner" aria-hidden="true"></span> ${STATE_TEXT.en_cours}</p>`);
    let s;
    try {
      s = await api.inv.simulate(c.space, { store: d.item.store_id, product: d.item.product_id, ...body });
    } catch (err) {
      if (!seq.is(t)) return;
      const st = err?.status === 403 ? "non_autorise" : err?.status === 409 || err?.status === 422 || err?.status === 404 ? "incompatible" : "erreur";
      setState(st, `<div class="banner warning">${icon("warning")}<div><b>${st === "non_autorise" ? "Simulation non autorisée" : STATE_TEXT[st]}</b> ${esc(err.message)}</div></div>`);
      return;
    }
    if (!seq.is(t)) return;                                  // une demande plus récente a été faite entre-temps
    const stale = !!(d.set_id && s.set_id && s.set_id !== d.set_id);
    setState(stale ? "ancien" : "disponible", resultHtml(s, d, stale, c.expert));
    reset.disabled = false;
    onScenario(s.days.map((x) => ({ date: x.date, scenario: x.scenario })), body.minimum_stock ?? null);
  });
  reset.addEventListener("click", () => {
    seq.cancel();
    f.reset();
    clearErrs();
    setState("disponible", `<p class="small">Scénario effacé : la projection de référence est affichée seule.</p>`);
    reset.disabled = true;
    onScenario(null, null);
    $("#sim-quantity", f)?.focus();
  });
  return () => seq.cancel();
}

function resultHtml(s, d, stale, expert = false) {
  const u = s.unit;
  const m = (x, k, unit = true) => (x == null || x[k] == null ? '<span class="muted">inconnu</span>' : unit ? qty(x[k], u) : num(x[k], 0));
  const diff = (k, unit = true) => {
    const a = s.base?.[k], b = s.scenario?.[k];
    if (!isNum(a) || !isNum(b)) return '<span class="muted">—</span>';
    const dv = b - a;
    return dv === 0 ? "aucune" : `${dv > 0 ? "+" : "−"}${unit ? qty(Math.abs(dv), u) : num(Math.abs(dv), 0)}`;
  };
  const row = (label, k, unit = true) => `<tr><th scope="row">${label}</th><td class="r">${m(s.base, k, unit)}</td><td class="r">${m(s.scenario, k, unit)}</td><td class="r">${diff(k, unit)}</td></tr>`;
  const sc = s.scenario || {};
  const jours = (n) => `${num(n, 0)}\u00a0jour${n >= 2 ? "s" : ""}`;
  const risks = [];
  if (sc.shortfall > 0) risks.push(`manque projeté restant de ${qty(sc.shortfall, u)} sur ${jours(sc.stockout_days)}${sc.first_stockout ? `, dès le ${date(sc.first_stockout)}` : ""}`);
  if (sc.unknown_days) risks.push(`${jours(sc.unknown_days)} où le stock projeté est inconnu (prévision indisponible) : aucun manque n'y est évalué`);
  if (sc.days_below_minimum) risks.push(`${jours(sc.days_below_minimum)} sous le stock minimal saisi`);
  const ref = s.reference || { label: "Référence (calcul)", text: "" };
  const summary = simulationSummary(s.base, s.scenario, { q: (v) => qty(v, u), d: date });
  return `<div class="sim-result" data-sim-result>
    ${stale ? `<div class="banner warning">${icon("warning")}<div><b>Résultat ancien</b> : calculé sur un autre jeu de recommandations que celui affiché. Rechargez la fiche avant de vous en servir.</div></div>` : ""}
    ${summary.length ? `<p class="sim-summary" data-sim-summary><b>En bref :</b> ${summary.map(esc).join(" ")}</p>` : ""}
    <p class="small"><b>Hypothèses :</b> ${s.hypotheses.length ? s.hypotheses.map((h) => esc(expert ? h : String(h).replace(/\b(\d{4}-\d{2}-\d{2})\b/g, (_, iso) => date(iso)))).join(" ; ") : "aucune (référence seule)"}.</p>
    <p class="xs muted" data-sim-reference><b>Référence comparée : ${esc(ref.label)}</b>${ref.text ? ` (${esc(ref.text)})` : ""}.</p>
    <div class="table-wrap"><table class="t sim-table"><caption class="sr-only">Référence, scénario simulé et différences</caption>
      <thead><tr><th scope="col"></th><th scope="col" class="r">Référence : ${esc(ref.label.toLowerCase())}</th><th scope="col" class="r">Scénario</th><th scope="col" class="r">Différence</th></tr></thead><tbody>
      ${row("Stock minimal projeté", "min_stock")}${row("Stock en fin de période", "end_stock")}${row("Manque projeté", "shortfall")}
      ${row("Jours de rupture", "stockout_days", false)}${sc.days_below_minimum != null ? row("Jours sous le stock minimal", "days_below_minimum", false) : ""}
      <tr><th scope="row">Première rupture</th><td class="r">${s.base?.first_stockout ? date(s.base.first_stockout) : "aucune"}</td><td class="r">${sc.first_stockout ? date(sc.first_stockout) : "aucune"}</td><td></td></tr>
    </tbody></table></div>
    <p class="small"><b>Risques restants :</b> ${risks.length ? risks.join(" ; ") : "aucun manque projeté sur la période, selon la prévision et ces hypothèses (ce n'est pas une garantie)"}.</p>
    <p class="small">Coût d'achat : ${s.cost.status === "connu" ? `${num(s.cost.purchase)}\u00a0${esc(s.cost.currency)}` : "inconnu (coût unitaire ou devise non renseignés)"} · Gaspillage : non calculable (${esc(s.waste.reason)}).</p>
    <p class="xs muted">${esc(s.note)} ${expert ? esc(s.policy_note) : "Seule la politique de référence est simulée : aucune autre n'est qualifiée."} La recommandation d'origine n'est pas modifiée : elle reste en tirets sur le graphique.</p></div>`;
}

// M06-L07 : logique pure de l'univers Prévoir (synthèse, horizons, méthodes, graphique signature).
import test from "node:test";
import assert from "node:assert/strict";
import { measuredThrough, decisionSummary, evalState, freshnessNote, horizonChoices, mainMethod, methodFilterValues, modelState,
  planReading, rowMatchesMethod, signatureModel, signatureRows, sumKnown, trendOf } from "../../src/web/assets/js/fc_logic.js";

const ctx = (over = {}) => ({
  horizon: 7, start: "2025-08-23", end: "2025-08-29", evaluated_horizon: 7, qualification: { status: "évalué" },
  model: { active: true, latest_differs: false },
  horizons: [{ days: 7, status: "évalué", served: true }, { days: 14, status: "non évalué", served: true },
    { days: 28, status: "non évalué", served: true }, { days: 56, status: "non évalué", served: true },
    { days: 90, status: "non servi", served: false }], ...over });

test("synthèse : trois phrases au plus, issues des seuls champs publiés", () => {
  const o = { context: ctx(), kpis: { by_unit: [{ unit: "pièce", forecast: 120, delta_pct: 0.2 }],
    series: { abstained: 2, fallback: 1 }, totals: { partial: true } },
  review: { groups: [{ id: "evolution", count: 3 }] } };
  const s = decisionSummary(o, { q: (v) => `${v}` });
  assert.ok(s.length <= 3);
  assert.match(s[0], /^Ventes prévues du 2025-08-23 au 2025-08-29 : 120, \+20,0\u00a0%/);
  assert.match(s[0], /total partiel/);
  assert.equal(s[1], "À examiner : 2 sans prévision, 1 en prévision de repli, 3 à forte évolution.");
});

test("synthèse : horizon non évalué signalé même à J+7 (statut du run, jamais déduit)", () => {
  const o = { context: ctx({ qualification: { status: "non évalué" } }), kpis: { by_unit: [], series: {} } };
  assert.match(decisionSummary(o)[0], /non évalué/);
  const o2 = { context: ctx({ horizon: 28, qualification: null }), kpis: { by_unit: [], series: {} } };
  assert.match(decisionSummary(o2)[0], /Au-delà de J\+7/);
});

test("synthèse : plusieurs unités jamais additionnées ; variation absente non inventée", () => {
  const o = { context: ctx(), kpis: { by_unit: [{ unit: "kg", forecast: 1 }, { unit: "pièce", forecast: 2 }], series: {} } };
  assert.match(decisionSummary(o)[0], /2 unités, jamais additionnées/);
  const o2 = { context: ctx(), kpis: { by_unit: [{ unit: "kg", forecast: 5, delta_pct: null }], series: {} } };
  assert.doesNotMatch(decisionSummary(o2)[0], /%/);
});

test("horizons : seuls les horizons servis ; 90 annoncé non proposé", () => {
  const h = horizonChoices(ctx(), 14);
  assert.deepEqual(h.served.map((x) => x.days), [7, 14, 28, 56]);
  assert.equal(h.served.find((x) => x.on).days, 14);
  assert.deepEqual(h.off.map((x) => x.days), [90]);
  assert.equal(evalState("non servi").label, "non proposé");
  assert.equal(evalState(undefined).label, "non évalué");
});

test("méthodes : la moins favorable l'emporte ; filtres limités aux valeurs présentes", () => {
  assert.equal(mainMethod(["modele", "historique_serie"]), "historique_serie");
  assert.equal(mainMethod(["fermeture", "modele"]), "fermeture");
  const rows = [{ methods: ["modele"] }, { methods: ["meme_produit_autres_magasins"] }];
  assert.deepEqual(methodFilterValues(rows, ["A / x"]), ["modele", "repli", "abstention"]);
  assert.ok(rowMatchesMethod(rows[1], "repli"));
  assert.ok(!rowMatchesMethod(rows[0], "repli"));
  assert.ok(rowMatchesMethod({ abstained: true }, "abstention"));
});

test("variation : inconnue sans référence (jamais 0)", () => {
  assert.equal(trendOf({ delta_pct: null }), null);
  assert.equal(trendOf({ delta_pct: 0.01 }), "stable");
  assert.equal(trendOf({ delta_pct: -0.3 }), "baisse");
});

test("modèle, plan, fraîcheur", () => {
  assert.equal(modelState({ active: false }).text, "Modèle non activé");
  assert.equal(modelState({ active: true, latest_differs: true }).tone, "info");
  assert.match(planReading({ promotions_used: false, model_reads_plan: false }).promo, /n'utilise pas/);
  assert.match(planReading({ model_reads_plan: null }).promo, /inconnu/);
  assert.equal(freshnessNote({ freshness: { age_days: 1, status: "a_jour" } }), null);
  assert.match(freshnessNote({ freshness: { age_days: 40, status: "ancienne" }, data_end: "2025-07-01", start: "2025-07-02" }),
    /il y a 40 jours/);
});

test("graphique signature : fourchette seulement si publiée, limite d'évaluation, tableau équivalent", () => {
  const ch = { history: [["2025-08-21", 10], ["2025-08-22", null]],
    forecast: [["2025-08-23", 11, 9, 13], ["2025-08-24", 12, null, null], ["2025-08-25", 0, null, null]],
    band_motif: null, unit: "pièce", last_year: [["2025-08-23", 8], ["2025-08-24", null], ["2025-08-25", 7]] };
  const m = signatureModel(ch, { evaluated: 2, events: [{ date: "2025-08-24", promo_series: 2 }] });
  assert.equal(m.origin, "2025-08-22");
  assert.ok(m.hasBand);
  assert.equal(m.lastEval, "2025-08-24");
  const rows = signatureRows(m, { evaluated: 2 });
  assert.equal(rows[1][2], "non disponible");          // absence observée ≠ 0
  assert.equal(rows[2][3], "9 – 13");
  assert.match(rows[3][1], /promotion \(2 séries\)/);
  assert.equal(rows[3][3], "non disponible");
  assert.match(rows[4][1], /non évalué/);
  assert.equal(rows[3][4], "non disponible");
  const none = signatureModel({ history: [], forecast: [["2025-08-23", 1, null, null]], band_motif: "m" });
  assert.equal(none.hasBand, false); assert.equal(none.bandMotif, "m"); assert.equal(none.lastEval, null);
});

test("horizon mesuré : J+7 non qualifié → aucune échéance mesurée, zone non évaluée dès l'origine", () => {
  const c = ctx({ horizons: [{ days: 7, status: "non évalué", served: true }] });
  assert.equal(measuredThrough(c), 0);
  assert.equal(measuredThrough(ctx()), 7);
  const o = { context: { ...c, horizon: 28, qualification: { status: "non évalué" } }, kpis: { by_unit: [], series: {} } };
  assert.match(decisionSummary(o)[0], /^Horizon non évalué/);
  const m = signatureModel({ history: [["2025-08-22", 1]], forecast: [["2025-08-23", 2, null, null], ["2025-08-24", 3, null, null]] },
    { evaluated: 0 });
  assert.equal(m.lastEval, "2025-08-22");
  assert.ok(signatureRows(m, { evaluated: 0 }).slice(1).every((r) => /non évalué/.test(r[1])));
});

// M06-L08 (D-M06-81) : période précédente incomplète
import { previousWindow, compareToPrevious, nOf } from "../../src/web/assets/js/fc_logic.js";
test("période précédente : jours calendaires, jours inconnus jamais comptés pour 0", () => {
  const hist = [{ date: "2025-08-01", y: 10 }, { date: "2025-08-20", y: 4 }, { date: "2025-08-21", y: null }, { date: "2025-08-22", y: 6 }];
  const pw = previousWindow(hist, 7, "2025-08-22");
  assert.deepEqual(pw, { sum: 10, observed: 2, expected: 7, complete: false });   // le 1er août est hors fenêtre
  const c = compareToPrevious(27, pw);
  assert.equal(c.kind, "partielle"); assert.equal(c.pct, null); assert.ok(Math.abs(c.arith - 1.7) < 1e-9);
  const full = previousWindow([1, 2, 3, 4, 5, 6, 7].map((d) => ({ date: `2025-08-0${d}`, y: 2 })), 7);
  assert.equal(full.complete, true); assert.equal(compareToPrevious(21, full).kind, "comparable");
  assert.equal(compareToPrevious(5, previousWindow([], 7, "2025-08-22")).kind, "indisponible");
  assert.equal(compareToPrevious(5, { sum: 0, observed: 7, expected: 7, complete: true }).kind, "indisponible");
  assert.equal(nOf(1, "jour", "jours"), "1\u00a0jour"); assert.equal(nOf(3, "jour", "jours"), "3\u00a0jours"); assert.equal(nOf(0, "jour", "jours"), "0\u00a0jour");
});

test("M06-L10-G : un total de quantités avec un jour inconnu est inconnu, jamais compté pour 0", () => {
  assert.equal(sumKnown([1, 2, 3.5]), 6.5);
  assert.equal(sumKnown([1, null, 3]), null);
  assert.equal(sumKnown([1, NaN]), null);
  assert.equal(sumKnown([]), null);
  assert.equal(sumKnown([0, 0]), 0);                  // un zéro observé reste un zéro
});

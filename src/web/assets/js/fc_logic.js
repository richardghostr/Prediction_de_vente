// M06-L07 : logique PURE de l'univers Prévoir (aucun accès au DOM ; testée par `tests/web/fc_logic.test.mjs`).
// Contrat : `docs/module_06/CONTRAT_INTERFACE_PREVISIONS.md`. Règles : tout vient des réponses du serveur ; une valeur
// absente reste absente (jamais 0) ; aucun total entre unités ni devises ; un horizon calculé n'est pas un horizon
// évalué ; aucune « précision » déduite d'une erreur ; aucune cause attribuée ; aucun appel à un modèle de langage.

export const QUICK = [7, 14, 28, 56];

export const METHOD = {
  modele: { short: "Modèle", tone: "" },
  historique_serie: { short: "Repli : niveau récent", tone: "warning" },
  meme_produit_autres_magasins: { short: "Repli : autres magasins", tone: "warning" },
  zero_observe: { short: "Nulle (longue absence de vente)", tone: "info" },   // M06-L10-BIS : « Z1 » réservé au mode expert
  fermeture: { short: "Jour fermé", tone: "" },
  non_declare: { short: "Non déclarée", tone: "" },
  abstention: { short: "Indisponible", tone: "critical" },
};
export const FALLBACK = ["historique_serie", "meme_produit_autres_magasins"];

export const REVIEW = {
  abstention: { title: "Prévision indisponible", text: "Aucune prévision : ni historique observé ni référence comparable. Ce n'est pas un zéro." },
  repli: { title: "Prévision de repli", text: "Le modèle ne pouvait pas prévoir ces séries : un niveau récent les remplace (méthode déclarée)." },
  z1: { title: "Prévision nulle : longue absence de vente", text: "Aucune vente observée sur 56 jours. Une longue absence de vente ne prouve pas l'arrêt du produit." },
  evolution: { title: "Forte évolution attendue", text: "Écart d'au moins ±50 % avec la même durée juste avant (seuil d'affichage, pas un niveau de risque)." },
  promotion: { title: "Promotion déclarée", text: "Une promotion de votre plan tombe dans la période." },
};

/** Statut d'évaluation lisible ; `status` vient du run (jamais déduit d'un autre horizon). M06-L08 (D-M06-80) :
 *  `kind` (publié par le serveur) distingue une mesure insuffisante d'un horizon au-delà de l'entraînement. */
export function evalState(status, kind) {
  if (status === "évalué") return { label: "évalué", tone: "good" };
  if (kind === "mesure_insuffisante") return { label: "mesure insuffisante", tone: "warning" };
  if (kind === "au_dela") return { label: "au-delà de l'entraînement", tone: "warning" };
  if (status === "partiellement évalué") return { label: "partiellement évalué", tone: "warning" };
  if (status === "non servi") return { label: "non proposé", tone: "" };
  return { label: "non évalué", tone: "warning" };
}

/** Dernière échéance dont l'erreur est MESURÉE : l'horizon évalué du run si son statut (lu dans le run) est
 *  « évalué », sinon 0 (même J+1 n'est pas qualifié, p. ex. effectif < 200 lignes). */
export function measuredThrough(c) {
  const hev = c?.evaluated_horizon ?? 0;
  const st = (c?.horizons || []).find((x) => x.days === hev)?.status;
  return st && st !== "évalué" ? 0 : hev;
}

/** Accès rapides : seuls les horizons servis ; l'état d'évaluation de chacun ; 90 j annoncé non servi. */
export function horizonChoices(ctx, current) {
  const states = ctx?.horizons || [];
  const served = states.filter((s) => s.served).map((s) => ({ ...s, on: s.days === current, ev: evalState(s.status, s.kind) }));
  const off = states.filter((s) => !s.served);
  return { served, off };
}

/** Méthodes d'une série (liste du serveur) → méthode principale affichée : la moins favorable d'abord. */
export function mainMethod(methods) {
  const m = methods || [];
  for (const k of ["abstention", ...FALLBACK, "zero_observe", "non_declare", "fermeture", "modele"]) if (m.includes(k)) return k;
  return m[0] || null;
}

/** Filtre « méthode » : valeurs proposées seulement si présentes dans les données (aucun filtre artificiel). */
export function methodFilterValues(rows, abstained = []) {
  const set = new Set();
  for (const r of rows || []) {
    const k = mainMethod(r.methods);
    if (k) set.add(FALLBACK.includes(k) ? "repli" : k);
  }
  if (abstained.length) set.add("abstention");
  return ["modele", "repli", "zero_observe", "fermeture", "non_declare", "abstention"].filter((k) => set.has(k));
}
export const METHOD_FILTER_LABEL = { modele: "Prévision du modèle", repli: "Prévision de repli", zero_observe: "Nulle (longue absence de vente)",
  fermeture: "Jours fermés", non_declare: "Méthode non déclarée", abstention: "Prévision indisponible" };
export function rowMatchesMethod(r, f) {
  if (!f) return true;
  if (f === "abstention") return !!r.abstained;
  const k = mainMethod(r.methods);
  return f === "repli" ? FALLBACK.includes(k) : k === f;
}

/** Variation (hausse / baisse / stable à ±5 %) ; inconnue si la référence n'est pas > 0. */
export function trendOf(r, tol = 0.05) {
  if (r.delta_pct == null) return null;
  return r.delta_pct > tol ? "hausse" : r.delta_pct < -tol ? "baisse" : "stable";
}

const sgn = (v) => (v > 0 ? "+" : v < 0 ? "\u2212" : "");
const pctTxt = (v) => `${sgn(v)}${Math.abs(v * 100).toFixed(1).replace(".", ",")}\u00a0%`;   // même arrondi que les indicateurs

/**
 * Synthèse décisionnelle : TROIS phrases au plus, tirées des seuls champs publiés. `q(v, unit)` met en forme une
 * quantité, `d(iso)` une date. Ordre : ce qui est prévu → l'état d'évaluation → ce qui demande une vérification.
 */
export function decisionSummary(o, { q = (v) => String(v), d = (x) => x } = {}) {
  if (!o?.context) return [];
  const c = o.context, k = o.kpis || {};
  const out = [];
  const units = k.by_unit || [];
  if (units.length === 1) {
    const u = units[0];
    let s = `Ventes prévues du ${d(c.start)} au ${d(c.end)} : ${q(u.forecast, u.unit)}`;
    if (u.delta_pct != null) s += `, ${pctTxt(u.delta_pct)} par rapport aux ${c.horizon} jours précédents`;
    else if (u.previous_days && !u.previous_days.complete) s += ` ; période précédente incomplète (${u.previous_days.observed} jours-séries connus sur ${u.previous_days.expected}) : aucune évolution comparable`;
    if (k.totals?.partial) s += " (total partiel)";
    out.push(`${s}.`);
  } else if (units.length > 1) {
    out.push(`Prévisions du ${d(c.start)} au ${d(c.end)} en ${units.length} unités, jamais additionnées${k.totals?.partial ? " (totaux partiels)" : ""}.`);
  }
  const qs = c.qualification?.status;
  const mt = measuredThrough(c);
  if ((qs && qs !== "évalué") || (!qs && c.horizon > c.evaluated_horizon) || mt === 0) out.push(mt > 0 && c.horizon > mt
    ? `Au-delà de J+${mt}, l'erreur n'a pas été mesurée : prévision indicative.`
    : "Horizon non évalué : l'erreur de ces jours n'a pas pu être mesurée sur assez de données ; prévision indicative.");
  else if (c.model && c.model.active === false) out.push("Le modèle consulté n'est pas le modèle actif.");
  const s = k.series || {};
  const bits = [];
  if (s.abstained) bits.push(`${s.abstained} sans prévision`);
  if (s.fallback) bits.push(`${s.fallback} en prévision de repli`);
  const ev = (o.review?.groups || []).find((g) => g.id === "evolution");
  if (ev?.count) bits.push(`${ev.count} à forte évolution`);
  if (bits.length) out.push(`À examiner : ${bits.join(", ")}.`);
  return out.slice(0, 3);
}

/** Âge des données : la période prévue (dates réelles) n'est pas la date de consultation. */
export function freshnessNote(c, { d = (x) => x } = {}) {
  const f = c?.freshness;
  if (!f || f.age_days == null || f.status === "a_jour") return null;
  return `Dernières ventes le ${d(c.data_end)} (il y a ${f.age_days} jours) : la prévision commence le ${d(c.start)}, pas aujourd'hui.`;
}

/** Modèle consulté : actif, dernier entraîné, différence entre les deux. */
export function modelState(m) {
  if (!m) return null;
  if (!m.active) return { tone: "warning", text: "Modèle non activé" };
  if (m.latest_differs) return { tone: "info", text: "Un entraînement plus récent n'est pas activé" };
  return { tone: "good", text: "Modèle actif" };
}

/** Modèle × variables planifiées : ce que le modèle lit RÉELLEMENT (capacités déclarées). */
export function planReading(p) {
  if (!p) return null;
  const promo = p.promotions_used ? "lit les promotions déclarées dans votre plan"
    : p.model_reads_plan === null ? "usage des promotions inconnu (modèle illisible)"
      : p.promotions_learnable === false ? "n'a appris aucun effet de promotion (aucune promotion dans l'historique)"
      : "n'utilise pas les promotions : une promotion déclarée ne change pas sa prévision";
  return { promo, price: p.price_note || null, used: !!p.promotions_used };
}

/**
 * Données du graphique signature à partir d'un total publié (`charts[unit]`) : historique, prévision, fourchette
 * (seulement si publiée), dernière année (si fournie), limite d'évaluation, événements. Aucune valeur inventée.
 */
export function signatureModel(ch, { evaluated = null, events = [], closed = [] } = {}) {
  const hist = (ch?.history || []).map(([date, y]) => ({ date, y: y ?? null }));
  const fc = (ch?.forecast || []).map(([date, y, lo, hi], i) => ({ date, y: y ?? null, lo: lo ?? null, hi: hi ?? null, h: i + 1 }));
  const ly = ch?.last_year ? Object.fromEntries(ch.last_year.map(([dd, v]) => [dd, v ?? null])) : null;
  const ev = Object.fromEntries((events || []).map((e) => [e.date, e.promo_series]));
  const cl = Object.fromEntries((closed || []).map((e) => [e.date, e.series]));
  const hasBand = fc.some((x) => x.lo != null && x.hi != null);
  // evaluated = 0 : aucune échéance mesurée → toute la période prévue est « non évaluée » (depuis l'origine)
  const origin = hist.length ? hist[hist.length - 1].date : null;
  const lastEval = evaluated === 0 ? (origin ?? fc[0]?.date ?? null)
    : evaluated && fc.length ? fc[Math.min(evaluated, fc.length) - 1]?.date : null;
  return { hist, fc, ly, ev, cl, hasBand, bandMotif: hasBand ? null : ch?.band_motif || null,
    lastEval: evaluated != null && evaluated < fc.length ? lastEval : null, origin, unit: ch?.unit ?? null };
}

/** Lignes du tableau équivalent du graphique (mêmes valeurs ; absence = « non disponible »). */
export function signatureRows(m, { q = (v) => String(v), d = (x) => x, NA = "non disponible", evaluated = null } = {}) {
  const rows = m.hist.map((x) => [d(x.date), "observé", x.y == null ? NA : q(x.y), "", ""]);
  for (const x of m.fc) {
    const st = evaluated != null && x.h > evaluated ? "prévu, non évalué" : "prévu";
    rows.push([d(x.date), `${st}${m.ev[x.date] ? ` · promotion (${m.ev[x.date]} série${m.ev[x.date] >= 2 ? "s" : ""})` : ""}`,
      x.y == null ? NA : q(x.y), x.lo != null && x.hi != null ? `${q(x.lo)} – ${q(x.hi)}` : NA,
      m.ly ? (m.ly[x.date] == null ? NA : q(m.ly[x.date])) : ""]);
  }
  return rows;
}

// ------------------------------------------------------------------ M06-L08 (D-M06-81) : comparaison à la période précédente
const DAY = 864e5;
const utc = (s) => Date.parse(`${String(s).slice(0, 10)}T00:00:00Z`);

/** Ventes CONNUES des `H` jours calendaires qui finissent à `end` (date de fin des données ; à défaut, dernier jour de
 *  l'historique). Un jour sans ligne ou au statut inconnu n'est jamais compté pour 0 : il manque à l'effectif. */
export function previousWindow(hist, H, end) {
  const last = end || (hist || []).at(-1)?.date;
  if (!last || !(H > 0)) return { sum: null, observed: 0, expected: H || 0, complete: false };
  const e = utc(last), s = e - (H - 1) * DAY;
  let sum = 0, observed = 0;
  for (const r of hist || []) {
    const t = utc(r.date);
    if (t >= s && t <= e && typeof r.y === "number" && Number.isFinite(r.y)) { sum += r.y; observed++; }
  }
  return { sum: observed ? sum : null, observed, expected: H, complete: observed === H };
}

/** Comparaison prévision / période précédente : `comparable` (période complète, base > 0), `partielle` (des jours
 *  manquent : l'écart arithmétique sur les valeurs disponibles est donné À PART, jamais comme une évolution),
 *  `indisponible` (aucune vente connue, ou base nulle). */
/** M06-L10-G : somme de quantités connues ; un seul jour inconnu rend le total inconnu (jamais compté pour 0). */
export function sumKnown(values) {
  let s = 0;
  for (const v of values) { if (typeof v !== "number" || !Number.isFinite(v)) return null; s += v; }
  return values.length ? s : null;
}

export function compareToPrevious(total, pw) {
  if (total == null || !pw || !pw.observed) return { kind: "indisponible", pct: null, arith: null };
  const arith = pw.sum > 0 ? (total - pw.sum) / pw.sum : null;
  if (!pw.complete) return { kind: "partielle", pct: null, arith };
  return arith == null ? { kind: "indisponible", pct: null, arith: null } : { kind: "comparable", pct: arith, arith };
}

/** Accord français (pluriel à partir de 2) : « 1 jour », « 3 jours », « 0 jour ». */
export const nOf = (n, one, many) => `${new Intl.NumberFormat("fr-FR").format(n)}\u00a0${Math.abs(n) >= 2 ? many : one}`;

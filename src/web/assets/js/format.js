// Formats partagés (M06-L01, UX-03) : quantités avec leur unité, montants avec leur devise.
// Module pur (aucun accès au DOM) : testé par `tests/web/format.test.mjs`.
// Règles : la valeur n'est jamais modifiée (aucune conversion d'unité), une absence (null, NaN) n'est jamais
// affichée comme 0, une unité ou une devise inconnue n'est jamais devinée, une quantité commandable n'est
// jamais arrondie (formatOrderQty).

const LOCALE = "fr-FR";
const MINUS = "\u2212";
// M06-L04 (D-M06-40) : espace insécable normale entre le nombre et l'unité (l'espace fine, 3 px à 26 px avec Inter,
// disparaissait en gras : « 79,75kg ») ; l'espace fine reste le séparateur de milliers d'Intl.
const NBSP = "\u00a0";

// Unités connues : [singulier, pluriel]. Les autres unités sont affichées telles qu'écrites par l'entreprise.
const UNITS = {
  piece: ["pièce", "pièces"], pieces: ["pièce", "pièces"], "pièce": ["pièce", "pièces"], "pièces": ["pièce", "pièces"],
  pc: ["pièce", "pièces"], pcs: ["pièce", "pièces"], u: ["unité", "unités"], unite: ["unité", "unités"],
  "unité": ["unité", "unités"], "unités": ["unité", "unités"], unit: ["unité", "unités"], units: ["unité", "unités"],
  kg: ["kg", "kg"], g: ["g", "g"], l: ["L", "L"], L: ["L", "L"], ml: ["mL", "mL"], cl: ["cL", "cL"],
  m: ["m", "m"], m2: ["m²", "m²"], "m²": ["m²", "m²"], m3: ["m³", "m³"], "m³": ["m³", "m³"],
};
// Valeurs qui signifient « unité non déclarée » côté serveur (jamais affichées comme une unité).
const UNKNOWN_UNITS = new Set(["", "inconnue", "unknown", "none", "null", "nan"]);

/** Unité normalisée pour l'affichage, ou null si elle est absente ou non déclarée. */
export function unitKey(unit) {
  if (unit == null) return null;
  const s = String(unit).trim();
  return UNKNOWN_UNITS.has(s.toLowerCase()) ? null : s;
}

/** Libellé de l'unité accordé à la valeur (règle française : pluriel à partir de 2). */
export function unitLabel(unit, value = 2) {
  const k = unitKey(unit);
  if (k == null) return null;
  const known = UNITS[k] || UNITS[k.toLowerCase()];
  if (!known) return k;                                  // unité personnalisée, Unicode compris : telle quelle
  return Number.isFinite(value) && Math.abs(value) >= 2 ? known[1] : known[0];
}

const isNum = (v) => typeof v === "number" && Number.isFinite(v);

/** Nombre au format français ; « — » si absent. `max` décimales au plus (2 par défaut), sans zéros inutiles. */
export function formatNumber(v, { max = 2, min = 0 } = {}) {
  if (!isNum(v)) return "—";
  // M06-L10-BIS (lot F) : séparateur de milliers = espace insécable normale (l'espace fine d'Intl, ~1,5 px avec
  // Inter, faisait lire « 1842 » dans une phrase et « 1 842 » dans l'indicateur voisin)
  const s = new Intl.NumberFormat(LOCALE, { maximumFractionDigits: max, minimumFractionDigits: min }).format(Math.abs(v)).replace(/\u202f/g, NBSP);
  // -0,001 arrondi à 0 reste 0 (pas de « −0 »)
  return v < 0 && /[1-9]/.test(s) ? MINUS + s : s;
}

/** Quantité affichée : « 12 pièces », « 2,5 kg », « 0 pièce » ; « — » si la valeur est absente.
 *  Unité absente ou non déclarée : le nombre seul, suivi de « (unité non précisée) » si `explicit`. */
export function formatQty(v, unit, { max = 2, explicit = false } = {}) {
  if (!isNum(v)) return "—";
  const n = formatNumber(v, { max });
  const lab = unitLabel(unit, Math.abs(v));
  if (lab == null) return explicit ? `${n} (unité non précisée)` : n;
  return `${n}${NBSP}${lab}`;
}

/** M06-L10-BIS (UX-109) : précision de PRÉSENTATION d'une quantité PRÉVUE (moyenne du modèle, agrégée ou non) —
 *  entier à partir de 100, une décimale en dessous (même règle que `ui.num`, partout où une prévision est affichée).
 *  La valeur calculée n'est pas modifiée (tableaux et exports gardent la précision du serveur) ; ce n'est jamais un
 *  arrondi au pas de commande (voir `formatOrderQty`). */
export function forecastDigits(v) {
  return isNum(v) && Math.abs(v) >= 100 ? 0 : 1;
}
export function formatForecastQty(v, unit, { explicit = false } = {}) {
  return formatQty(v, unit, { max: forecastDigits(v), explicit });
}

/** Quantité commandable : AUCUN arrondi d'affichage (jusqu'à 6 décimales, la valeur exacte du serveur). */
export function formatOrderQty(v, unit) {
  return formatQty(v, unit, { max: 6, explicit: true });
}

const ISO = /^[A-Z]{3}$/;
/** Montant : devise ISO 4217 connue → « 1 234,50 € » ; devise absente ou invalide → nombre + mention, jamais
 *  une devise supposée ; montant absent → « — ». */
export function formatMoney(v, currency, { max = 2 } = {}) {
  if (!isNum(v)) return "—";
  const code = currency == null ? null : String(currency).trim().toUpperCase();
  if (code && ISO.test(code)) {
    try {
      const s = new Intl.NumberFormat(LOCALE, { style: "currency", currency: code, maximumFractionDigits: max })
        .format(Math.abs(v)).replace(/\u202f/g, NBSP);       // D-M06-40 ; M06-L10-BIS : milliers compris
      return v < 0 ? MINUS + s : s;
    } catch { /* code refusé par le navigateur : traité comme inconnu */ }
  }
  return `${formatNumber(v, { max })} (devise non précisée)`;
}

/** Totaux par unité, jamais additionnés entre unités différentes : { unité: somme }. Une valeur absente
 *  n'est pas comptée (et `missing` le dit) ; l'unité inconnue forme son propre groupe (clé ""). */
export function totalsByUnit(rows, value = (r) => r.value, unit = (r) => r.unit) {
  const out = new Map();
  let missing = 0;
  for (const r of rows) {
    const v = value(r);
    const k = unitKey(unit(r)) ?? "";
    if (!isNum(v)) { missing++; continue; }
    out.set(k, (out.get(k) || 0) + v);
  }
  return { totals: out, missing };
}

/** Comparateur qui ne classe jamais des quantités d'unités différentes entre elles : l'unité d'abord. */
export function byUnitThen(cmp, unit = (r) => r.unit) {
  return (a, b) => {
    const ua = unitKey(unit(a)) ?? "", ub = unitKey(unit(b)) ?? "";
    return ua === ub ? cmp(a, b) : ua.localeCompare(ub, LOCALE);
  };
}

/** M06-L07 : « Motif.; Autre motif. » → « Motif ; Autre motif. » (motifs joints par le serveur après un point). */
export function tidyJoin(s) {
  return String(s ?? "").replace(/\.\s*;\s*/g, " ; ");
}

/** M06-L10-BIS (UX-114) : dans un texte DÉJÀ échappé venant du serveur, une date ISO « 2027-01-01 » est présentée en
 *  français (« 1 janv. 2027 ») ; la valeur technique d'origine reste dans `datetime` et l'info-bulle. Le texte source
 *  (moteur de correspondance M03) n'est pas modifié. Une chaîne qui n'est pas une date valide reste telle quelle. */
const DF_FR = new Intl.DateTimeFormat(LOCALE, { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
export function isoDatesFr(escaped) {
  return String(escaped ?? "").replace(/\b(\d{4})-(\d{2})-(\d{2})\b/g, (m, y, mo, d) => {
    const t = Date.UTC(+y, +mo - 1, +d);
    const ok = +mo >= 1 && +mo <= 12 && new Date(t).getUTCDate() === +d;
    return ok ? `<time datetime="${m}" title="${m}">${DF_FR.format(t)}</time>` : m;
  });
}

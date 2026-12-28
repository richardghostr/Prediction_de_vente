// Fourchettes de prévision : ce que l'interface peut affirmer (M06-L01, UX-01). Module pur, testé par
// `tests/web/bands.test.mjs`. Une fourchette n'est montrée que si des bornes existent ; le niveau affiché est
// le niveau NOMINAL (80 %), distingué de la couverture OBSERVÉE au test (avec son effectif) ; sinon le motif.

const pct = (v) => `${Math.round(v * 100)} %`;
const intFr = (v) => new Intl.NumberFormat("fr-FR").format(v);
const finite = (v) => typeof v === "number" && Number.isFinite(v);

/** Résumé d'une série. `d` : réponse de `/series` (avec `band` depuis M06-L01 ; sinon déduit des bornes). */
export function bandInfo(d) {
  const rows = d?.forecast || [];
  const withBand = rows.filter((r) => finite(r.lo) && finite(r.hi)).length;
  const b = d?.band;
  if (b && typeof b === "object" && b.status) {
    // le serveur décrit l'état ; les bornes reçues restent la seule source de vérité pour l'affichage
    const status = withBand === 0 ? "indisponible" : withBand < rows.length && b.status === "disponible" ? "partielle" : b.status;
    return { ...b, status, days_with_band: withBand, days_total: rows.length,
      motif: status === b.status ? b.motif : (b.motif || "Fourchette incomplète pour cette prévision.") };
  }
  const status = !rows.length || withBand === 0 ? "indisponible" : withBand < rows.length ? "partielle" : "disponible";
  return { status, nominal_level: 0.8, observed: null, calibration: null, days_with_band: withBand, days_total: rows.length,
    motif: status === "disponible" ? null : status === "partielle" ? "Fourchette disponible pour une partie des jours seulement."
      : "Fourchette non disponible pour cette prévision." };
}

/** Textes de la fiche : sous-titre du graphique, libellé de légende (null = pas de légende), note. */
export function bandTexts(info, { expert = false } = {}) {
  if (info.status === "indisponible") {
    return { sub: "Ventes par jour et prévision.", legend: null, note: info.motif, cellEmpty: "non disponible" };
  }
  const nominal = `niveau nominal ${pct(info.nominal_level ?? 0.8)}`;
  const obs = info.observed
    ? `couverture observée au test : ${pct(info.observed.coverage)} sur ${intFr(info.observed.n)} ${expert ? "jours-séries" : "jours de vente vérifiés"}`
    : "couverture non vérifiée au test";
  const cal = info.calibration?.status === "étalonné"
    ? `étalonnée sur la validation${expert && info.calibration.n ? ` (effectif ${intFr(info.calibration.n)})` : ""}${info.calibration.horizon ? `, jusqu'à ${info.calibration.horizon} jours` : ""}`
    : "étalonnage non précisé";
  return {
    sub: `Ventes par jour · zone orange claire : fourchette de ${nominal} (${cal}). Ce n'est pas une garantie.`,
    legend: expert ? `Fourchette 80 % nominale (quantiles 10 % – 90 %)` : "Fourchette (80 % nominal)",
    note: [obs.charAt(0).toUpperCase() + obs.slice(1) + ".", info.status === "partielle" ? info.motif : ""].filter(Boolean).join(" "),
    cellEmpty: "non disponible",
  };
}

/** Fourchette du total (tableau de bord) : lignes `[date, y, lo, hi]` et `band_motif` du serveur. */
export function totalBandInfo(total) {
  const rows = total?.forecast || [];
  const k = rows.filter((r) => finite(r[2]) && finite(r[3])).length;
  if (total?.band_motif || k === 0) {
    return { status: "indisponible", motif: total?.band_motif || "Fourchette du total non disponible." };
  }
  return { status: k < rows.length ? "partielle" : "disponible", motif: k < rows.length
    ? `Fourchette disponible pour ${k} jour${k > 1 ? "s" : ""} sur ${rows.length} (au-delà, non étalonnée).` : null };
}

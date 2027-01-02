// M06-L08 : logique pure du centre de données (aucun accès au DOM ; testée par `tests/web/data_logic.test.mjs`).
// Le serveur reste la source de vérité : chaque état est LU (vue d'ensemble `donnees-interface/1`, import en cours
// de la session M03) ; rien n'est supposé fait, aucun pourcentage de progression n'est calculé.

/** États d'une session d'import M03 (src/ingestion/imports.py), regroupés par étape métier. */
const DEPOSIT = new Set(["received"]);
const RECOGNITION = new Set(["profiled", "mapping_pending"]);
const QUALITY = new Set(["mapped", "proposals_ready", "decisions_pending"]);
const READY = new Set(["ready"]);

/**
 * Étapes de première utilisation, chacune avec son état réel : `fait`, `en_cours`, `a_faire`, `bloque`
 * (prérequis manquant) ou `facultatif`. `open` : import en cours (`GET /imports` → `open`) ou null.
 */
export function firstUseSteps(ov, open = null) {
  const sales = ov?.sales?.status === "present";
  const st = open?.state || null;
  const model = ov?.version?.model?.state;
  const granted = !!ov?.consent?.granted;
  const stock = (ov?.domains || []).some((d) => d.id === "stock_snapshot" && d.status === "present");
  const step = (id, label, state, detail, optional = false) => ({ id, label, state, detail, optional });
  const after = (done, cur, ...prev) => (done ? "fait" : cur ? "en_cours" : prev.every((p) => p === "fait") ? "a_faire" : "bloque");
  const s1 = sales || (st && !DEPOSIT.has(st)) ? "fait" : st ? "en_cours" : "a_faire";
  const s2 = after(sales || (st && (QUALITY.has(st) || READY.has(st))), st && RECOGNITION.has(st), s1);
  const s3 = after(sales || (st && READY.has(st)), st && QUALITY.has(st), s1, s2);
  const s4 = after(sales, st && READY.has(st), s1, s2, s3);
  const s5 = !sales ? "bloque" : model === "aligned" ? "fait" : "a_faire";
  return [
    step("importer", "Importer vos ventes", s1, st && s1 === "en_cours" ? "Un import est en cours : vous pouvez le reprendre." : "Un fichier CSV, Excel ou ZIP, ou plusieurs fichiers."),
    step("verifier", "Vérifier les informations reconnues", s2, "Date, produit, quantité, et les colonnes facultatives que Horizon a reconnues."),
    step("qualite", "Examiner les problèmes de qualité", s3, "Chaque décision sur vos données vous est proposée ; aucune n'est prise à votre place."),
    step("publier", "Publier les données", s4, "Rien n'est publié avant le récapitulatif et votre confirmation."),
    step("preparer", "Préparer les prévisions", s5, !sales ? "Possible après la publication de vos ventes."
      : model === "aligned" ? "Le modèle actif a été entraîné sur la version active."
        : granted ? "Autorisation donnée pour la version active : l'entraînement peut être lancé."
          : "Une autorisation explicite d'entraînement est nécessaire pour la version active."),
    step("stock", "Ajouter les informations de stock", stock ? "fait" : "facultatif",
      "Relevés de stock, commandes, délais : ils ouvrent les fonctions d'approvisionnement qui en dépendent, sans garantir une recommandation.", true),
  ];
}

export const STEP_STATE = {
  fait: { label: "Fait", tone: "good" },
  en_cours: { label: "En cours", tone: "info" },
  a_faire: { label: "À faire", tone: "warning" },
  bloque: { label: "Après l'étape précédente", tone: "" },
  facultatif: { label: "Facultatif", tone: "" },
};

/** Ancienneté des données en mots (jamais une note de qualité). */
export function ageText(days) {
  if (days == null || !Number.isFinite(days)) return "ancienneté inconnue";
  if (days <= 0) return "à jour aujourd'hui";
  if (days === 1) return "dernière vente connue hier";
  if (days < 60) return `dernière vente connue il y a ${days} jours`;
  const m = Math.round(days / 30.4);
  return `dernière vente connue il y a environ ${m} mois`;
}

/** Gravités M03 → groupes orientés résolution (ordre : bloquant, à décider, à vérifier, pour information). */
export const SEVERITY = [
  { id: "BLOCKER", label: "Bloquant", tone: "critical", text: "empêche la publication tant qu'il n'est pas résolu" },
  { id: "ERROR", label: "À décider", tone: "serious", text: "une décision de votre part est nécessaire" },
  { id: "WARNING", label: "À vérifier", tone: "warning", text: "à examiner ; une valeur par défaut prudente s'applique" },
  { id: "INFO", label: "Pour information", tone: "info", text: "aucune action nécessaire" },
];
const TREATED = new Set(["accepted", "rejected", "applied"]);

/** Anomalies du rapport groupées par gravité ; `treated` : décision déjà appliquée ou acceptée. */
export function qualityGroups(anomalies) {
  const out = SEVERITY.map((s) => ({ ...s, open: [], treated: [] }));
  for (const a of anomalies || []) {
    const g = out.find((s) => s.id === a.severity) || out[3];
    (TREATED.has(a.state) ? g.treated : g.open).push(a);
  }
  return out.filter((g) => g.open.length || g.treated.length);
}

export const ANOMALY_STATE = { open: "à traiter", proposed: "proposition en attente", accepted: "accepté", rejected: "refusé",
  applied: "appliqué", blocked: "bloquant" };

/** Libellé d'un état de domaine ; un domaine facultatif absent n'est jamais « manquant ». */
export function domainState(d) {
  if (d.status === "present") return { label: "Fourni", tone: "good" };
  return d.optional ? { label: "Non fourni (facultatif)", tone: "" } : { label: "À fournir", tone: "warning" };
}

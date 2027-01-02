// M06-L05 : traductions CENTRALISÉES des motifs publiés par le serveur (module pur, sans DOM, testé par node:test).
// Règles : la phrase simple ne dit jamais plus que le motif serveur (aucune cause inventée, aucune promesse) ;
// le texte exact du serveur reste disponible en mode expert ; un motif inconnu est repris tel quel, jamais masqué.

/** Motifs de fourchette (service.py : `band_motif`) → phrase courte en mode simple. */
const BAND_RULES = [
  [/en abstention/i, "historique insuffisant pour estimer une fourchette fiable sur le total"],
  [/effectif d'étalonnage insuffisant/i, "historique insuffisant pour estimer une fourchette fiable sur le total"],
  [/entraîné avant/i, "le modèle en service ne fournit pas de fourchette sur le total ; une mise à jour du modèle la rendrait possible"],
  [/non étalonnée pour ce modèle/i, "ce modèle ne fournit pas de fourchette"],
  [/total indisponible pour cette unité/i, "aucun total pour cette unité"],
];

/** `{simple, expert}` : `expert` = texte exact du serveur (null si identique). */
export function bandMotif(text) {
  const raw = String(text || "").trim();
  if (!raw) return { simple: "fourchette non disponible", expert: null };
  for (const [re, simple] of BAND_RULES) if (re.test(raw)) return { simple, expert: raw };
  return { simple: raw, expert: null };
}

/** Niveaux M05 : jamais une probabilité ni une garantie commerciale (D-M05-116). */
export const LEVELS = {
  A: { cls: "good", short: "A", label: "A · Proposition calculée", name: "Proposition calculée",
    text: "Le moteur a pu calculer une quantité (éligibilité technique). À vérifier avant toute commande : ce n'est pas une garantie." },
  B: { cls: "warning", short: "B", label: "B · Simulation sous hypothèses", name: "Simulation sous hypothèses",
    text: "Le calcul repose sur des hypothèses : quantité indicative, à confirmer par une personne." },
  C: { cls: "serious", short: "C", label: "C · Décision humaine", name: "Décision humaine",
    text: "Le système ne propose pas de quantité : une personne décide, avec les informations disponibles." },
};

/** Situations d'une référence (flags de `views._build_index`) ; une même référence peut en cumuler plusieurs. */
export const FLAGS = {
  rupture: "En rupture",
  rupture_avant_livraison: "Rupture projetée avant réception",
  retard: "Réception en retard",
  peremption: "Péremption proche",
  a_examiner: "À examiner",
  donnees_manquantes: "Information manquante",
  surstock: "Surstock possible",
  proposition: "Proposition calculée (A)",
};
export const FLAG_ORDER = ["rupture", "rupture_avant_livraison", "retard", "peremption", "a_examiner", "donnees_manquantes", "surstock", "proposition"];
export const flagTone = (f) => (f.startsWith("rupture") ? "critical" : f === "retard" ? "serious" : f === "proposition" ? "good" : "warning");

/** État du suivi d'une référence (journal M05) : déclaré ≠ commandé ≠ reçu. */
export const FOLLOW = {
  sans_decision: "Aucune décision figée",
  sans_reponse: "À traiter",
  suivie: "Déclarée : quantité proposée retenue",
  modifiee: "Déclarée : autre quantité",
  refusee: "Déclarée : refusée",
  reportee: "Déclarée : reportée",
  commande_externe: "Déclarée : commande hors proposition",
};
export const FOLLOW_SHORT = {
  sans_decision: "—", sans_reponse: "À traiter", suivie: "Suivie", modifiee: "Modifiée", refusee: "Refusée",
  reportee: "Reportée", commande_externe: "Hors proposition",
};

/** Fraîcheur du relevé de stock (publiée par le serveur : `stock_freshness`). */
export const STOCK_FRESH = {
  inconnu: "Aucun relevé",
  ancien: "Relevé trop ancien pour le calcul",
  utilisable: "Relevé utilisable",
};

/** Rapprochement d'une décision avec une commande déclarée. */
export const RECON = {
  rapprochee: "Commande rapprochée",
  rapprochement_propose: "Une commande pourrait correspondre (à confirmer)",
  rapprochement_ambigu: "Plusieurs commandes possibles (à confirmer)",
  aucune_commande_rapprochee: "Aucune commande rapprochée",
};

/** Libellé d'un code inconnu : repris tel quel (jamais masqué), sans tiret bas. */
export const plainCode = (code) => String(code ?? "").replace(/_/g, " ");
export const flagLabel = (f) => FLAGS[f] || plainCode(f);
/** M06-L10-BIS : libellé court des tableaux denses (le libellé complet reste en info-bulle, lu et dans la fiche). */
const FLAGS_SHORT = { rupture_avant_livraison: "Rupture projetée" };
export const flagShort = (f) => FLAGS_SHORT[f] || flagLabel(f);

/** M06-L05 : statuts de commande et mesures de stock du contrat M05, en mots (le code reste en lecture experte). */
export const ORDER_STATUS = { ouverte: "ouverte", partiellement_recue: "partiellement reçue", recue: "reçue", annulee: "annulée" };
export const MEASURE = { physique: "stock physique", disponible: "disponible", reserve: "réservé", initial: "stock de début de journée",
  final: "stock de fin de journée", en_transit: "en transit", attente_clients: "commandes clients en attente" };
export const orderStatus = (s) => ORDER_STATUS[s] || plainCode(s);
export const measureLabel = (m) => MEASURE[m] || plainCode(m);

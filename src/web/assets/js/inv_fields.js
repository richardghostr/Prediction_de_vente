// M06-L08 (L08-G, D-M06-83) : libellés métier des champs du contrat `horizon.inventory` (module pur, testé par
// `tests/web/inv_fields.test.mjs`). Les NOMS et les CODES envoyés au serveur ne changent pas : seule leur présentation
// change. Chaque libellé suit la description du contrat (`src/inventory/contract.py`), jamais une traduction
// approximative ; un champ ou un code inconnu de cette table est affiché tel quel, jamais masqué.

/** Groupes de saisie, dans l'ordre d'affichage. */
export const GROUPS = [
  { id: "identification", label: "Identification" },
  { id: "dates", label: "Date et disponibilité" },
  { id: "mesure", label: "Mesure" },
  { id: "unite", label: "Unité et devise" },
  { id: "complement", label: "Informations complémentaires" },
  { id: "provenance", label: "Provenance" },
];

/** nom technique → { label, group, help? } */
export const FIELDS = {
  store_id: { label: "Magasin", group: "identification", help: "Magasin ou entrepôt, code tel qu'écrit dans vos fichiers." },
  product_id: { label: "Produit", group: "identification", help: "Code produit tel qu'écrit (les zéros initiaux sont conservés)." },
  supplier_id: { label: "Fournisseur", group: "identification" },
  order_id: { label: "Numéro de commande", group: "identification" },
  line_id: { label: "Ligne de commande", group: "identification" },
  receipt_id: { label: "Numéro de réception", group: "identification" },
  promotion_id: { label: "Opération promotionnelle", group: "identification" },
  lot_id: { label: "Lot", group: "identification" },
  effective_date: { label: "Date de l'information", group: "dates", help: "Jour où l'information est vraie (relevé, commande, réception)." },
  order_date: { label: "Date de commande", group: "dates" },
  expected_receipt_date: { label: "Date de réception prévue", group: "dates", help: "Date annoncée ; elle peut être dans le futur." },
  start_date: { label: "Premier jour", group: "dates" },
  end_date: { label: "Dernier jour (inclus)", group: "dates" },
  expiry_date: { label: "Date limite du lot", group: "dates" },
  measure: { label: "Nature du stock", group: "mesure", help: "Chaque nature est une ligne distincte : elles ne sont jamais additionnées." },
  quantity: { label: "Quantité", group: "mesure", help: "Vide = inconnue (jamais 0)." },
  ordered_quantity: { label: "Quantité commandée", group: "mesure" },
  cancelled_quantity: { label: "Quantité annulée", group: "mesure", help: "Vide = inconnue : une annulation non renseignée n'est pas une annulation nulle." },
  received_quantity: { label: "Quantité reçue", group: "mesure", help: "Une réception partielle est une ligne ; plusieurs réceptions font plusieurs lignes." },
  status: { label: "État", group: "mesure" },
  nominal_days: { label: "Délai annoncé (jours)", group: "mesure" },
  pack_size: { label: "Conditionnement (colis)", group: "mesure" },
  min_order_quantity: { label: "Quantité minimale de commande", group: "mesure" },
  order_multiple: { label: "Multiple de commande", group: "mesure" },
  max_order_quantity: { label: "Quantité maximale de commande", group: "mesure" },
  review_period_days: { label: "Fréquence de révision (jours)", group: "mesure" },
  kind: { label: "Type", group: "mesure" },
  day_status: { label: "Ouvert ou fermé", group: "mesure", help: "Un jour absent reste inconnu." },
  amount: { label: "Montant", group: "mesure", help: "Vide = inconnu." },
  shelf_life_days: { label: "Durée de vie (jours)", group: "mesure" },
  lot_quantity: { label: "Quantité du lot", group: "mesure" },
  setting: { label: "Réglage", group: "mesure" },
  value: { label: "Valeur déclarée", group: "mesure", help: "Une case vide est refusée : une absence n'est jamais 0." },
  unit: { label: "Unité", group: "unite", help: "Unité telle qu'écrite ; jamais convertie." },
  currency: { label: "Devise", group: "unite", help: "Code ISO 4217 (EUR, XAF, XOF…) ; jamais supposée." },
  description: { label: "Libellé de l'opération", group: "complement" },
  value_status: { label: "Statut de la valeur", group: "provenance", help: "Connue (mesurée), déclarée (annoncée par vous) ou inconnue." },
  known_at: { label: "Date de connaissance", group: "provenance", help: "Moment où l'information a été connue : elle n'est jamais devinée." },
  source: { label: "Origine", group: "provenance" },
};

/** Libellés des valeurs codées, par champ. Le code reste la valeur envoyée. */
export const CHOICES = {
  measure: { physique: "Stock physique", disponible: "Stock disponible à la vente", reserve: "Stock réservé",
    initial: "Stock en début de journée", final: "Stock en fin de journée", en_transit: "Stock en transit",
    attente_clients: "Commandes clients en attente" },
  status: { ouverte: "Ouverte", partiellement_recue: "Partiellement reçue", recue: "Reçue", annulee: "Annulée",
    prevue: "Prévue" },
  value_status: { "connue": "Connue", "déclarée": "Déclarée", "inconnue": "Inconnue" },
  kind: { ouverture: "Ouverture du magasin", livraison: "Livraison possible", achat_unitaire: "Coût d'achat unitaire",
    possession_taux_annuel: "Taux annuel de possession", commande_fixe: "Coût fixe par commande",
    rupture_unitaire: "Coût unitaire d'une rupture" },
  day_status: { ouvert: "Ouvert", ferme: "Fermé" },
  setting: { fournisseur: "Fournisseur habituel", convention_delai: "Convention de délai", capacite_stockage: "Capacité de stockage",
    stock_minimal: "Stock minimal", aucun_minimum: "Aucune quantité minimale (déclaré)", aucun_multiple: "Aucun multiple (déclaré)" },
};

export const fieldLabel = (name) => FIELDS[name]?.label || name;
export const fieldHelp = (name, fallback = "") => FIELDS[name]?.help || fallback;
export const choiceLabel = (name, code) => CHOICES[name]?.[code] || code;

/** Champs regroupés dans l'ordre des groupes ; un champ inconnu va dans « Informations complémentaires ». Les
 *  champs vides de groupe sont omis. L'ordre du contrat est conservé à l'intérieur d'un groupe. */
export function groupFields(fields) {
  const by = new Map(GROUPS.map((g) => [g.id, []]));
  for (const f of fields || []) by.get(FIELDS[f.name]?.group || "complement").push(f);
  return GROUPS.map((g) => ({ ...g, fields: by.get(g.id) })).filter((g) => g.fields.length);
}

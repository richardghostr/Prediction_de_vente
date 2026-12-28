# Contrat `horizon.inventory` v1.0 (M05-L01)

Source de vérité : `src/inventory/contract.py`. La description complète, champ par champ, est publiée par
`contract.schema()`. Ce document en résume les règles ; l'architecture est dans `ARCHITECTURE_CIBLE.md` §3.

## Tables (toutes facultatives)

| Table | Clé | Contenu |
|---|---|---|
| `stock_snapshot` | organisation, magasin, produit, mesure | Relevé d'**une** mesure : `physique`, `disponible`, `reserve`, `initial`, `final`, `en_transit`, `attente_clients` (L08-A) |
| `purchase_order_line` | organisation, commande, ligne | Fournisseur, quantité commandée, annulée, unité, date de commande, réception prévue, statut (`ouverte`, `partiellement_recue`, `recue`, `annulee`) |
| `receipt` | organisation, réception | Réception réelle, partielle ou totale, liée ou non à une ligne de commande |
| `lead_time` | organisation, fournisseur, produit | Délai nominal **déclaré** (les délais observés se calculent à partir des commandes et des réceptions) |
| `order_constraint` | organisation, fournisseur, produit | Conditionnement, minimum, multiple, plafond, fréquence de révision |
| `calendar` | organisation, type, magasin, fournisseur | `ouverture` et `livraison` distincts ; un jour absent reste **inconnu** |
| `cost` | organisation, produit, fournisseur, type | Achat, taux de possession, coût de commande, coût de rupture ; devise obligatoire pour un montant |
| `perishability` | organisation, magasin, produit, lot | Durée de vie, date limite, quantité de lot |

## Provenance (chaque ligne)

Chaque ligne porte :

- `effective_date` : date où l'information est vraie ;
- `known_at` : date où elle est connue ;
- `source` ;
- `value_status` : `connue`, `déclarée` ou `inconnue` (`estimée` est réservé au moteur) ;
- `validation_status` : `valide`, `avertissement` ou `rejetée` ;
- le lot d'import (`batch_id`, empreinte du contenu) et son ordre, qui sert de version ;
- l'unité, pour les quantités.

## Règles

1. **Une cellule vide est inconnue, jamais zéro.** Une quantité vide déclarée « connue » est rejetée. Un reste à
   recevoir dont l'annulation est inconnue reste inconnu, avec une borne haute (`remaining_max`).
2. **Pas de somme de mesures de stock.** Le physique et le disponible restent deux lignes distinctes (`temporal.measure`).
3. **Négatifs selon le sens métier.**
   - Stock physique, réservé, initial, final ou en transit ou attente clients négatif : rejeté.
   - `attente_clients` (M05-L08-A, STK-14a) : commandes clients en attente au moment du relevé, mesurée à part ;
     jamais repliée dans un disponible négatif. Hors mode « commandes en attente », elle donne le motif B
     `attente_clients_hors_mode`.
   - Stock disponible négatif : accepté avec un avertissement.
   - Quantités de commande, réception, contrainte ou coût négatives : rejetées.
   - Annulation supérieure à la commande, réception prévue avant la commande, minimum supérieur au plafond : rejetés.
4. **Unités jamais converties** : une unité différente de celle des ventes du produit est rejetée.
5. **Identifiants tels qu'écrits** : Unicode et zéros initiaux conservés.
6. **Temporalité.** Une décision au jour *t* ne lit que `known_at <= t` (`temporal.as_known_at`).
   - Une commande est connue avec sa date de réception prévue, même future.
   - Une réception ou un relevé n'est jamais connu avant sa date d'effet.
   - Une correction (même date d'effet, `known_at` plus récent) ne change pas ce qui était connu avant elle.
   - La date de connaissance n'est jamais déduite : colonne du fichier ou valeur déclarée à l'import.
7. **Fraîcheur.** L'âge du relevé est publié. Le seuil de fraîcheur est un paramètre explicite (aucun seuil implicite).
   Il sera fixé avec les niveaux de décision en L03.
8. **Isolation.** Une ligne d'une autre organisation que celle de l'espace est rejetée. Le stockage est propre à
   l'espace (`<espace>/inventory/`).
9. **Import.**
   - Les lots sont immuables. L'import est idempotent : un même contenu ne crée rien de nouveau.
   - Les doublons techniques sont retirés et comptés.
   - Un conflit à date de connaissance égale est rejeté.
   - La publication passe par `ImportTransaction` (M03-L06) : une panne ne publie rien.
10. **Ancienne colonne de stock des ventes.** Elle n'est jamais réinterprétée d'office : `legacy_stock_status` vaut
    `non_qualifiee`, et aucun relevé n'en est tiré tant que l'utilisateur n'a pas déclaré sa signification
    (`qualify_legacy_stock`). Elle continue de marquer les ruptures pour l'apprentissage, comme avant.

## Addendum v1.1 (M05-L09-B, 27/12/2026)

Nouvelle table facultative **`item_setting`** (clé : organisation, magasin, produit, réglage ; magasin vide = tous
les magasins), qui permet de distinguer une valeur **connue**, **inconnue** (aucune ligne) et **explicitement
inexistante** :

| Réglage | Valeur admise | Sens |
|---|---|---|
| `fournisseur` | identifiant (casse conservée) | fournisseur retenu ; sans lui, plusieurs candidats donnent C `fournisseur_non_determine` (aucun choix arbitraire) |
| `convention_delai` | `jours_calendaires`, `jours_de_livraison` | convention du délai déclaré |
| `capacite_stockage`, `stock_minimal` | nombre ≥ 0, **unité obligatoire** | jamais converti implicitement |
| `aucun_minimum`, `aucun_multiple`, `aucun_conditionnement`, `aucun_plafond` | `oui` | contrainte **explicitement inexistante** (une case vide reste inconnue, jamais 0) |
| `nature_unite` | `denombrable`, `divisible` | quantités entières ou non |
| `commandes_ouvertes` | `aucune` | absence déclarée de commande ouverte |

Rejets : `valeur_reglage_invalide`, `valeur_reglage_illisible` (nombre négatif ou illisible), `unite_absente`.
Contrats v1.0 relus sans changement (table absente = tout inconnu).

## Addendum v1.2 (M05-L10-B, 28/12/2026) — promotions annoncées

Table facultative `promotion` (« Promotions annoncées »), clé (`organization_id`, `promotion_id`, `store_id`,
`product_id`) : `promotion_id`, `store_id` (vide = tous les magasins), `product_id`, `start_date`, `end_date` (inclus),
`status` (`prevue` / `annulee`), `description` facultative, plus la provenance commune (`effective_date`, `known_at`,
`source`). Une modification ou une annulation est une **nouvelle ligne**, connue à sa propre date : le passé n'est
jamais réécrit ; une décision au jour `t` lit la dernière version connue à `t`. Une promotion n'est jamais déduite
d'un pic de ventes ; aucun coefficient d'effet n'est saisi ni estimé. Usage par les recommandations :
`CONTRAT_RECOMMANDATIONS.md` §6.

**Temporalité rappelée (règle 6, D-M05-18/20)** : une décision au jour `t` est prise au début de `t` et ne lit que
`known_at ≤ t`. Ce qui est importé pendant la journée `t` est lu par le calcul de la date de décision suivante ;
depuis L10, ces lignes sont comptées et signalées dans le jeu (`known_after_decision`, D-M05-97).

# Contrat d'interface des données — `donnees-interface/1` (M06-L08, 01/01/2027)

Lectures de présentation pour le centre de données (`src/serve/data_view.py`, routes dans `src/serve/web.py`).
**Aucune écriture.** Toute publication passe par les parcours existants : assistant d'import M03 (`/imports…`),
imports et saisie M05 (`/inventory/imports…`, `/inventory/entries`), plan M04 (`/plan`) et retour arrière M03
(`/versions/{vid}/activate`, confirmé). Aucune nouvelle route d'écriture métier.

## 1. Routes

| Route | Permission | Contenu | Erreurs |
|---|---|---|---|
| `GET /api/spaces/{space}/data/overview` | lecture | ventes (période, séries, produits, magasins, lignes publiées et mises de côté, prix, promotions, unité, devise, exclusions), version active et modèle lié, autorisation d'entraînement de la version active, comptes de qualité du dernier import, domaines d'inventaire (lots, lignes, dernier ajout), actions utiles | 401 sans session ; 403/404 hors organisation ; 403 sur l'espace de démonstration (lecture seule, comme `/versions`) |
| `GET /api/spaces/{space}/data/imports` | lecture | catalogue : ventes (formats, taille effective `web.MAX_UPLOAD`, colonnes du contrat, conséquences, règles de mise à jour, retour arrière), tables d'inventaire (`views.schema()`, taille `MAX_INVENTORY_UPLOAD`, saisie possible), plan de promotions, exemples | idem |
| `GET /api/spaces/{space}/data/compare?a=&b=` | lecture | comparaison descriptive de deux versions de ventes : comptes `delta.compare` (ajoutés, identiques, modifiés, absents), produits et magasins apparus ou absents (50 au plus, plus le nombre total), période, fichiers | 404 version inconnue ; 422 identifiant de plus de 40 caractères |

Réponses JSON strictes (`_json_response` : jamais `NaN`). Aucune valeur brute de fichier, aucun chemin interne.

## 2. Garanties

- **Aucun score global** de qualité ou de confiance. La qualité est publiée par gravité, avec les comptes du rapport
  M03 (`data_quality.json`) : bloquants, décisions en attente, lignes reçues, retenues, mises de côté.
- Un **domaine facultatif absent** est « non fourni (facultatif) », jamais « manquant ». Une absence n'est jamais 0.
- **Autorisation** : l'état publié est celui de la version active. Aucune autorisation n'est reportée d'une version à
  l'autre (politique M03 « required »).
- **Ancienneté** calculée à la date de référence du serveur (`src.utils.clock.server_today`, UX-18).
- Ventes et stocks restent **deux chaînes distinctes**, et le catalogue le dit. Aucune publication commune.
- La **comparaison** ne restaure et ne réécrit rien. « Absent » veut dire absent de la nouvelle version ; ce n'est pas
  une suppression démontrée.
- **Exemples** (`src/web/assets/exemples/`, générés par `tests/e2e/make_examples_m06_l08.py`, graine d'interface 6408) :
  fichiers fictifs servis en `text/csv`, avec la CSP et `nosniff`. Ils passent dans les vrais lecteurs
  (`tests/unit/test_m06_l08_examples.py`) ; les fichiers d'inventaire ont été publiés par la chaîne M05 sur l'instance
  QA. Seul `ventes_demo_200_jours.csv` permet un entraînement. Les autres sont annoncés « modèle de format ».

## 3. Interface

Univers « Données et modèles », en cinq accès (`nav.js`) :

| Accès | URL | Vue |
|---|---|---|
| Vue d'ensemble | `#/{espace}/data?tab=apercu` | `data_center.overviewPage` ; sans ventes : première utilisation (`data_logic.firstUseSteps`, étapes tirées de l'état serveur, reprise d'un import ouvert) |
| Importer | `#/{espace}/data?tab=importer` | `importHub` ; `kind=ventes` ouvre l'assistant M03 (5 écrans inchangés) ; liens `stocks?tab=imports&kind=<table>` (type présélectionné) et `stocks?tab=preparation&form=<table>` |
| Qualité | `#/{espace}/data?tab=qualite` | `qualityPage` (problème → population → conséquence → correction → nouveau contrôle), puis « Vos choix » M03 inchangés |
| Historique et versions | `#/{espace}/data?tab=historique` | `historyPage` : versions (carte M03 existante), comparaison, sessions d'import, lots d'inventaire |
| Compléter un fichier | `#/{espace}/fill` | inchangé (STK-09) |

Anciennes URL conservées : `#/{espace}/data` (page historique), `data?import=1` (assistant). L'espace de démonstration
garde la page historique, quel que soit l'onglet.

## 4. Catégories et rayons (L08-L) : non implémenté

Le concept `category` / `subcategory` est reconnu par le mapping M03 (`concepts.py`), mais il n'est **ni publié dans le
contrat canonique `horizon.sales` ni conservé dans les versions**. Le publier changerait le contenu des versions, donc
leur identité (identité = contenu métier, D55-D63). La condition « rétrocompatible et descriptive » n'est donc pas
remplie sans modifier M03. Proposition de lot : champ facultatif `category` dans un référentiel produit versionné à
part (`labels.json` étendu), hors de l'empreinte des ventes ; filtre dans les analyses L06, avec des totaux réconciliés
(somme des catégories + « sans catégorie » = total) ; décision du propriétaire de M03.

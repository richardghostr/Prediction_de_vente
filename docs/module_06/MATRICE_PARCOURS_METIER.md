# Matrice des parcours métier M06-L10 (L10-D) — 01/01/2027

**Avertissement.** Les sept personas sont des **scripts** qui suivent un chemin prévu dans l'interface, par de vrais
clics (barre latérale, liens, listes) : ce ne sont pas des utilisateurs réels, et aucun résultat humain n'est revendiqué
(voir `PROTOCOLE_TEST_UTILISATEURS.md`, préparé, non exécuté). Les durées sont des **temps automatiques** sur un poste de
développement, pas des temps humains.

Script : `tests/e2e/personas_m06_l10.mjs` (serveur QA isolé, données synthétiques). Comptes disponibles :
administrateur (six personas) et lecteur. Les rôles « analyste » et « direction » n'ont pas de compte distinct dans
l'espace QA : leurs parcours sont joués avec le compte administrateur, ce qui **ne vérifie pas leurs droits** (les
droits par rôle sont couverts par V-ROLE, `MATRICE_DROITS_ET_ISOLATION.md`).

## 1. Entreprises synthétiques A-H

| | Espace | Particularité |
|---|---|---|
| A | `recette-l10-supermarche-2` | supermarché : ventes, référentiel classé, stocks |
| B | `recette-l02-reseau-de-40-magasins` | 40 magasins, sans référentiel, sans stock |
| C | `recette-l03-deux-devises` | deux devises |
| D | `recette-l03-historique-court` | aucune vente importée (espace vide) |
| E | `recette-l03-intermittents` | ventes intermittentes |
| F | `recette-l07-promotions-et-replis` | promotions, replis |
| G | `recette-l08-mille-references` | 49 994 références au référentiel, 1 000 vendues |
| H | `recette-l08-premiere-utilisation` | première utilisation (aucune vente) |

## 2. Parcours et mesures (8 entreprises par persona, 56 parcours)

| Persona | Chemin | Actions | Pages | Retours | Impasses (muettes) | Erreurs JS | Contexte absent | Durée automatique médiane |
|---|---|---|---|---|---|---|---|---|
| Direction générale | Synthèse → Analyses → Prévisions | 24 | 24 | 0 | 0 (0) | 0 | 0 | 2,3 s |
| Directeur de magasin | Prévisions → une série → retour | 14 | 22 | 8 | 4 (0) : D, H sans ventes | 0 | 0 | 3,3 s |
| Approvisionnement | Produits à suivre → une fiche → Suivi → Fournisseurs | 28 | 36 | 0 | 4 (0) : B, D, G, H sans stock | 0 | 0 | 2,7 s |
| Analyste | Prévisions → filtre Famille → Fiabilité | 18 | 26 | 0 | 8 (0) : pas de référentiel (B, C, E, F) ou pas de ventes (D, H) | 0 | 0 | 1,9 s |
| Responsable des données | Vos données → Qualité → Historique → Importer | 32 | 40 | 0 | 4 (0) : D, H renvoient à l'assistant d'import | 0 | 0 | 2,7 s |
| Administrateur | Membres → Espaces → Activité | 24 | 32 | 0 | 0 (0) | 0 | 0 | 2,4 s |
| Lecteur | Synthèse → Produits à suivre → Référentiel → Prévisions → Fiabilité → Analyses ; aucune action d'écriture | 48 | 48 | 0 | 0 (0) | 0 | 0 | 3,6 s |

« Contexte absent » : page sans organisation, espace ou titre visibles. « Impasse » : l'élément attendu du chemin
n'existe pas (par exemple aucun stock à ouvrir) ; « muette » : aucune explication rédigée à l'écran.

## 3. Défauts trouvés par les parcours et corrigés

| Réf. | Constat | Correction |
|---|---|---|
| UX-107 (P2) | Le lecteur voyait « Importer les données », « Importer », « Préparer les prévisions », « Importer le référentiel produits », « Importer des ventes » dans des états vides (D, H) ; le serveur refusait l'action | boutons conditionnés par le rôle ; phrase « Votre rôle permet la consultation » |
| UX-108 (P3) | Sans référentiel, la barre de filtres disparaissait sans explication (3 impasses muettes : B, E, F) | phrase explicative |
| Script | Premier passage : 10 impasses muettes, dont 6 dues au script (sélecteur de série, assistant d'import non reconnu) | script corrigé ; aucune impasse muette restante |
| Faux positif | « Enregistrer cette vue » montrée au lecteur : vue d'analyse **personnelle**, autorisée au lecteur par le serveur (permission « read ») | exclue du contrôle, documentée |

Incident : la machine s'est éteinte pendant une campagne ; le parcours en cours s'est figé. La campagne a été
relancée entièrement ; le script ferme désormais les boîtes de dialogue et compte un parcours bloqué (90 s) au lieu
de s'arrêter.

## 4. Limites

- Chemins prévus, une seule manière de faire par persona ; aucune hésitation, aucune erreur de compréhension mesurée.
- Six personas sur le compte administrateur (voir l'avertissement).
- Rapport brut (hors dépôt, dossier QA) : `perf_l10/personas.json`, `personas_lecteur_analyste.json` ; lecteur et analyste
  rejoués après UX-107 / UX-108.

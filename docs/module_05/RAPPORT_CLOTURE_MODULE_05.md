# Rapport de clôture du module 05 — Gestion des stocks et aide au réapprovisionnement

> **Mise à jour du 02/01/2027.** La PR #31 a été fusionnée dans `main` le 28/12/2026 (`e77fe93`). Verdicts inchangés. Deux défauts
> trouvés ensuite, TRV-01 et TRV-02, sont décrits dans l'[audit transversal](../audit_transversal/BILAN_MODULES_01_06.md).

Date : 28/12/2026. Branche `feature/module-05-inventory-optimization`, PR brouillon #31 (base `main` `64ca303`).
SHA scientifique de la dernière campagne : `192518c` ; SHA de publication des résultats : `5236f72` (CI
52313994827, 6/6). Décisions D-M05-116 à 118.

## 1. Verdict de clôture

**Clôture conditionnelle, en développement local** (D-M05-117).

- **Fonctions livrées et testées** :
  - contrat d'inventaire ;
  - projection « tel que connu à t » ;
  - protection et éligibilité A/B/C ;
  - politiques, contraintes et simulateur ;
  - recommandations, rubrique Stocks, exports, journal et suivi des décisions ;
  - calcul en tâche de fond.
- **Aucune validation scientifique intégrale** :
  - L11 : non concluante ;
  - L11-BIS : close à titre exceptionnel, avec une analyse provisoire ;
  - L11-TRANSFERT : transfert non démontré ;
  - cycles : insuffisamment documentés.
- **Aucune validation commerciale ni réelle**, aucune recommandation globale, et aucun critère modifié après coup.
- M05 n'expose rien au public : SEC-06 et SEC-07 (M02) restent ouverts. Le produit ne passe aucune commande
  automatique.

## 2. Ce que M05 a livré

Le détail se trouve dans les rapports de lot `RAPPORT_L00.md` à `RAPPORT_L11_TRANSFERT.md` et dans les contrats
de `docs/module_05/`.

- **Données** :
  - contrat `horizon.inventory`, avec 8 tables, la provenance et la temporalité (contrats 1.1 et 1.2, promotions annoncées) ;
  - import guidé et saisie tracée ;
  - une inconnue n'est jamais remplacée par zéro.
- **Décision** :
  - projection journalière ;
  - durée de protection et étalonnage direct ;
  - éligibilité A/B/C avec motifs ;
  - politiques de couverture, (s, Q), (s, S) et (R, S) ;
  - contraintes et faisabilité logistique.

  Une quantité n'est publiée qu'en A. B est conditionnelle et C n'a aucune quantité.
- **Évaluation** :
  - simulateur chronologique ;
  - procédure glissante `backcast` ;
  - contrat M04 → M05 versionné ;
  - runners de validation scellés, les trois runners étant conservés.
- **Produit** :
  - rubrique Stocks en mode simple et en mode expert, avec la fraîcheur des données à trois états ;
  - priorités du jour ;
  - simulation sous hypothèses ;
  - export protégé, marqué « pas un bon de commande » ;
  - journal et rapprochement des décisions ;
  - alertes à règles versionnées ;
  - calcul annulable et cache de reconstitution.

## 3. Validation scientifique

Voir `SYNTHESE_VALIDATION.md`, le document de référence. En résumé :

| Campagne | Verdict |
|---|---|
| L08-B | supermarché : référence H_F0 conservée ; e-commerce : données insuffisantes ; 4 entreprises sans politique recommandable ; aucune recommandation globale |
| L09-A | transfert observé en développement (3 graines) |
| L11 | non concluante (STK-25) |
| L11-BIS | clôture exceptionnelle ; P-SIMPLIFIÉ : supermarché confirmé, cinq entreprises sans politique recommandable ; P-RÉEL interrompue (STK-26) |
| L11-TRANSFERT | **transfert non démontré** (règle 4, graine 97004) ; règle 6 insuffisamment documentée |

- **Politique hybride** : en T2, environ 36 % des unités sont commandées par Horizon et 64 % par le secours.
- Les gains de coût simulés ne s'attribuent pas au seul M04. T1 − T0 explique déjà −1 570 EUR hypothétiques sur
  −2 071, et T2 − T1 donne en moyenne −500 EUR, avec un signe qui varie selon la graine.
- Le modèle actif est `weekday_mean` sur toutes les graines. Rien n'est généralisé à LightGBM, à ETS ni à un
  ensemble.

## 4. Audit de clôture (28/12/2026)

- **Résultats bruts** (`tests/validation/audit_cloture_m05.py`, relecture seule, `--check` = « conforme ») :
  - les empreintes des 5 dossiers de résultats sont conformes au commit ;
  - les 60 empreintes de L11-BIS sont conformes ;
  - les états des campagnes sont confirmés ;
  - les trois campagnes finales restent séparées.
- **Garanties produit** (§4 de la mission) :
  - textes vérifiés : vue d'ensemble, fiche, recommandations, simulation, suivi, exports et API ;
  - **Incohérence trouvée et corrigée (D-M05-116)** : les messages disaient encore « validation scientifique
    indépendante non réalisée » et « transfert M04 vérifié (L09-A) ». Ils reprennent désormais les verdicts
    finaux. Test de non-régression : `test_m05_cloture_messages.py`. Aucun niveau, seuil ni règle n'a changé ;
  - aucun texte ne présente une politique comme validée, optimale ou garantie ;
  - A = « Proposition calculée, sous réserve de la qualification applicable » ;
  - aucun « commandez » ;
  - l'export porte « pas un bon de commande », et sa colonne de quantité est remplie en A seulement ;
  - l'ancien `stock_90` n'apparaît qu'en mode expert, avec son libellé ;
  - l'assistant de remplissage n'écrit jamais de quantité de commande (STK-09, confiné) ;
  - le guide utilisateur distingue la quantité calculée, la proposition, la décision, la commande déclarée, les
    résultats observés et les gains simulés.
- **Audit transversal** (chemins de la PR #31) :
  - 554 fichiers ajoutés, 16,8 Mo, dont 14,6 Mo de bancs et de captures ; le plus gros fichier fait 283 Ko ;
  - aucun `.sqlite`, `.db`, `.pkl`, `.env`, aucune clé, aucun motif de secret et aucun chemin personnel ;
  - 26 routes Stocks sur 26 sont protégées par les dépendances d'autorisation d'espace (lecture, écriture,
    simulation, export) ;
  - middleware : la seule modification est l'ajout de la route d'aperçu d'import d'inventaire à la limite des
    dépôts. Cette route plafonne en plus à 64 Mio, en lecture en flux. Aucune autre protection n'a changé ;
  - `vercel.json` est inchangé.
- **Performances** (aucun nouveau banc) :
  - STK-23 est conservé tel que mesuré : 1 000 références, 58,8 s / 1 101 Mio au premier calcul et 39,6 s /
    852 Mio avec le cache, sur ce banc et cette machine seulement ;
  - **aucune revendication pour 2 500 ou 10 000 références** ;
  - aucun calcul Stocks au démarrage : `_lifespan` ne fait que la sécurité, la file, la purge et le préchauffage
    M04 ;
  - le calcul tourne en tâche de fond, il est annulable (STK-24 résolu), ses étapes sont terminées et
    publiées, et le cache est invalidé par une clé complète (R-L10-13) ;
  - le runtime natif léger est inchangé.

## 5. Tests

- `tests/module05` en local : **531 réussis, 0 échec** (Windows, Python 3.14, venv unique, 4 min 41 s), avant
  les messages de clôture.
- Après les messages de clôture : `test_m05_cloture_messages.py`, `test_m05_l10_ux.py` et
  `tests/unit/test_cold_backup.py` donnent 21 réussis.
- Lint bloquant : 0.
- La suite complète tourne dans la CI du SHA final (voir la PR #31).
- Recette graphique **manuelle** : non réalisée, car facultative.

## 6. Registres

- Défauts : `MATRICE_CLOTURE_STK.md` donne l'état final de STK-01 à 26 ; l'historique est dans
  `REGISTRE_DEFAUTS_STOCK.md`.
- Risques : `REGISTRE_RISQUES.md`, section « Actualisation de clôture ».
- Réserves M04 inchangées : ML-45, ML-46, REEL-BIAIS, REEL-Z1.

## 7. Intégration et transmission

- Intégration : `PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md` (conditions, sauvegarde à froid, retour arrière
  testé).
- Transmission à M06 (UX/UI, non commencé) : `TRANSMISSION_MODULE_06.md`.

## 8. Feuille de route scientifique (distincte, non implémentée)

Aucun des points suivants n'est engagé. Chacun demande un **protocole indépendant pré-enregistré**, de **nouvelles
données ou graines** et une **décision du propriétaire**.

- **M04** :
  - ML-45 (historique court, valeurs discrètes) ;
  - ML-46 ;
  - biais sur les commandes espacées ;
  - validation sur données réelles autorisées, dont les parties finales scellées d'Online Retail II et d'Iowa ;
  - campagne où la sélection retient `global_gbm`, ETS ou un ensemble.
- **M05, défauts ouverts** :
  - STK-14 (biais de sélection de l'exécution) ;
  - STK-15 (auto-dégradation par la censure) ;
  - STK-18 (péremption) ;
  - STK-21 (délais variables) ;
  - STK-22 (hétérogénéité des volumes) ;
  - STK-23 (performance, avec une preuve d'équivalence).
- **M05, sujets à ouvrir** :
  - décision intrajournalière et fuseau horaire par espace ;
  - promotions quantitatives ;
  - rôle du secours, mesuré séparément ;
  - réseaux de magasins.
- **Méthodologie** (leçon de 97004) :
  - effectif minimal d'épisodes, fixé avant l'exécution ;
  - jours totaux de rupture ;
  - durée maximale ;
  - fréquence et gravité ;
  - volumes perdus ;
  - incertitude par intervalle sur les graines ;
  - lecture par catégorie de produits.

## 9. Ce qui n'a pas été fait

- Aucune nouvelle campagne et aucun rejeu de graines. Les graines 95001-95010, 96001-96010 et 97001-97010 sont
  consommées.
- Aucune modification des modèles M04 ni des politiques statistiques M05.
- Aucun déploiement, aucun ordre fournisseur réel, aucun M06.

# Matrice des droits et de l'isolation M06-L10 — 01/01/2027

Principe inchangé depuis M06-L01 : **le serveur reste seul juge** (403 / 404) ; masquer un bouton n'est pas une
protection. L10 n'a modifié aucune protection du module 02 (autorisation, CSRF, CSP, sessions, limites, quotas). Les
résultats chiffrés des recettes rejouées sur le SHA candidat sont dans `MATRICE_RECETTE_GLOBALE.md`.

Étiquettes : [T] testé, [O] observé, [NV] non vérifié.

## 1. Rôles × actions (interface et serveur)

| Action | Lecteur | Analyste | Administrateur d'organisation | Preuve |
|---|---|---|---|---|
| Consulter synthèse, prévisions, stocks, analyses, référentiel | oui | oui | oui | recettes L01-L09, parcours personas [T] |
| Exporter (CSV) | non : bouton absent, serveur 403 | oui | oui | recette L10 J4, L01 [T] |
| Importer ventes, stock, référentiel | non : bouton absent (UX-107 corrigé en L10), serveur 403 | oui | oui | personas lecteur (8 entreprises), recette L10 J5 [T] |
| Préparer les prévisions (entraînement) | non : bouton absent (UX-107), serveur 403 | oui | oui | personas lecteur, tests M02 [T] |
| Décision de stock, simulation | non | oui | oui | recette L05 [T] |
| Vue d'analyse personnelle (« Enregistrer cette vue ») | **oui** (personnelle, non partagée ; permission « read ») | oui | oui | `permissions.py` [T] |
| Administration (membres, espaces, activité) | non : refus expliqué | non | oui | recettes L09, L09-SEC, audit a11y « admin:refus-lecteur » [T] |
| Dernier administrateur : abaisser son rôle ou retirer son accès | — | — | refusé tant qu'un autre administrateur n'est pas nommé | `test_m06_l09_sec_last_admin.py` [T], capture 29 [O] |

## 2. Isolation

| Contrôle | Réf. | Preuve |
|---|---|---|
| Organisation B : lien direct vers un espace de A → aucune donnée de A, jamais un succès simulé | V-ISO-01 | recette L10 J6 ; recettes L02, L09-SEC [T] |
| Changement d'espace dans un même onglet : aucune ligne de l'espace précédent ne réapparaît | V-ISO-02 | recette L10 E6 [T] |
| Navigations rapides et réponses désordonnées : la page affichée est toujours celle de l'adresse (UX-99 corrigé) | L10-E | recette L10 E1 [T] |
| Retour, avance, rechargement, lien direct, deux onglets : filtre et périmètre conservés | L10-E | recette L10 E2-E5 [T] |
| Session perdue : retour à la connexion, aucune donnée affichée | L10-E / J | recette L10 J3 ; `recette_m06_l03_session.mjs` [T] |
| Rôle modifié pendant la session | L10-E | recettes L09-SEC (rôle modifié, accès retiré : refus au prochain appel) [T] |
| Changement d'organisation | L10-E | recettes L02, L09 (sélecteur d'organisation administrée) [T] |
| Cache des lectures purgé au changement d'espace, d'organisation ou de session ; borné (UX-100) | L10-E | `api.js` (`abortSpace`, `clearCache`, 120 entrées) [I] ; tests JS [T] |

## 3. Sécurité (V-SEC)

| Contrôle | État |
|---|---|
| CSP inchangée ; aucun gestionnaire ni script en ligne dans l'application (la barre de filtres utilise `role="group"`, pas `onsubmit`) | [T] tests middleware (M02 ciblé) |
| CSRF sur toute écriture ; sessions, limites de corps, quotas | [T] M02 ciblé, 36 réussis ; CI |
| Filtres de classification : dimension inconnue → 422, valeur > 200 caractères → 422, espace de démonstration → 422 | [T] `test_m06_l10_class_filters*.py` |
| Publication du référentiel rejouée (double soumission) : une seule version | [T] `test_same_preview_published_twice_creates_one_version` |
| Galerie : aucune donnée personnelle, aucun jeton, aucun lien d'invitation, aucun chemin local | [O] relu ; recherche de chemins locaux dans `revue_finale/` : 0 |
| `vercel.json` inchangé ; aucun déploiement ; aucune fusion dans `main` | vérifié par `git diff` de la branche |

## 4. Limites

- Six personas joués avec le compte administrateur : les droits « analyste » et « direction » reposent sur les tests
  serveur et les recettes M02 / L09-SEC, pas sur les parcours.
- Exposition publique : SEC-06 et SEC-07 restent ouverts (hors périmètre M06).

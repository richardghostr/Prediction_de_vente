# Rapport M06-L09 — Compte, préférences, administration et droits (01/01/2027)

Branche `feature/module-06-ux-ui`, PR brouillon #32. Base : L08 validé sous réserves au SHA `7af4187`. Le SHA final et
la CI figurent au §1 et dans la description de la PR.

Nature des preuves :
- **implémenté** : code ;
- **testé** : commande et résultat ;
- **observé** : capture relue ;
- **démontré sur fixture** ;
- **non vérifié** ;
- **dépendant de M02**.

Comptes et données synthétiques uniquement (`example.invalid`). Graines d'interface 6408 et 6409 ; aucune graine
scientifique. Aucun message externe, aucun entraînement.

## 1. Commits et CI

| Commit | Objet |
|---|---|
| `8d7af28` | lectures `compte/1`, `droits/1`, `administration/1` ; matrice des droits testée contre le serveur |
| `24bec19` | Mon compte et Administration (profil, préférences, mot de passe, membres, espaces, paramètres, activité) |
| `98b1c72` | L09-A : import lisible sur téléphone ; suggestions de magasins et de produits à la saisie d'inventaire |
| `5642e6e` | recettes, audit a11y étendu, mesures, 15 captures ; UX-74, UX-75 ; `/api/account` et onglet Espaces allégés |
| (final) | documents : ce rapport, contrat, décision des capacités absentes, note L09-BIS, registre, matrice, décisions |

CI du SHA final : voir la description de la PR #32. Le lot n'est déclaré livré qu'une fois cette CI lue.

Périmètre du code :
- inchangé depuis `7af4187` : `src/security`, `src/ingestion`, `src/models`, `src/forecasting`, `src/inventory`, `src/evaluation`,
  `src/features`, `src/data`, `src/inference`, `src/workspace`, `vercel.json` (`git diff --stat` vide) ;
- modifié : `src/serve` (2 fichiers ajoutés, 1 ligne d'inclusion) et `src/web`.

## 2. Consolidation de L08 (L09-A)

| Point | Résultat | Preuve |
|---|---|---|
| A P-14 | Correspondance corrigée : P-14 = saisie des relevés d'inventaire (UX-80, `RAPPORT_L08.md` §4). Parcours réel vérifié : fiche produit `M1 / YAOURT` → « Saisir un relevé » → formulaire `stock_snapshot` pré-rempli (magasin, produit) → enregistrement (« Enregistrée », mention « les recommandations affichées restent celles du dernier calcul ; elles sont signalées périmées ») → « Revenir à la fiche » ramène à **la même adresse** ; identifiant du jeu de recommandations identique avant et après (**aucun recalcul automatique**). Une unité différente de celle des ventes est refusée explicitement | testé (recette navigateur B19) |
| B import mobile | Le tableau des tables est empilé avec un libellé par valeur. Les textes longs sont repliés en sections (« Ce qui se passe à l'import », « Mises à jour et corrections », « Règles des imports de stock »). Rien d'indispensable n'est masqué | observé (capture 15) ; audit 320-1 920 px |
| C suggestions | Listes `datalist` de magasins (`storeSearch`) et de produits (`inv.items`). Elles sont limitées à l'espace ouvert, une séquence écarte les réponses tardives et la saisie libre reste possible. Une suggestion n'identifie jamais rien d'office ; le serveur valide la saisie. Zéros initiaux, casse et Unicode sont conservés | observé (`M1`, `M2` ; `000123`, `THE-VERT`) ; isolation : routes d'espace RBAC M02 |
| D UX-60 | Consigné (résolu en L08, `b4afe56`) ; M03 non modifié en L09 | `git diff` vide sur `src/ingestion` |
| E UX-59, E1, E2 | Inchangés et documentés, sans entraînement ; catégories réservées à L09-BIS | `REGISTRE_DEFAUTS_UX.md` |

## 3. Fonctions livrées

| Rubrique | Contenu | Accès |
|---|---|---|
| Mon profil | Identité réelle (adresse, nom, statut, date, administrateur de plateforme), organisations et rôles, organisation active | tous |
| Préférences | Thème clair, sombre ou système ; mode simple ou expert ; raccourcis à une touche ; animations = réglage du système (affiché, non simulé). Portée distinguée : utilisateur / navigateur / espace / organisation. « Ce que ce navigateur retient » ; réinitialisation | tous |
| Mot de passe et session | Changement authentifié M02 (actuel exigé, confirmation, champs vidés) ; session en cours (début, échéance, 30 min / 12 h) ; déconnexion ; capacités absentes déclarées | tous |
| Droits par rôle | Matrice publiée par le serveur, rôle courant mis en évidence, notes | tous |
| Organisation | Comptes réels (membres par rôle, désactivés, administrateurs actifs, invitations, espaces), règles ; création d'organisation pour l'administrateur de plateforme | administrateurs |
| Membres et accès | Liste, recherche, filtres (rôle, compte) ; invitation avec récapitulatif et lien affiché une fois ; invitations par statut réel ; changement de rôle et retrait avec récapitulatif (D-M06-95) | administrateurs |
| Espaces | Liste paginée (25 par page), état lu sans calcul, ancienneté à la date du serveur ; création | administrateurs |
| Calendriers et paramètres | Calendrier d'ouverture M04 : entrées datées, déclaration (`known_since`, source), conséquences, refus 409/422 traduits. Cycle de commande (texte M05, lien vers l'éditeur existant). Livraisons = données d'inventaire. Z1 non modifiable. Dates sans fuseau ni conversion | administrateurs (écriture = rôle `write` côté serveur) |
| Activité | Journal traduit, filtré par famille, acteurs et cibles par leur nom, « journal non signé » | administrateurs |

Anciennes URL conservées : les 4 univers et les 4 raccourcis sont testés (`nav.test.mjs`). P-18 (inviter) passe
désormais par Administration › Membres, et P-19 (changer d'espace ou d'organisation) est inchangé.

Aucune suppression, purge, restauration ni duplication n'a été ajoutée.

## 4. Matrice des droits

Elle a une source unique (`src/serve/permissions.py`), avec des rôles dérivés de `auth.ACTION_ROLES`. Tableau complet :
`CONTRAT_INTERFACE_ADMINISTRATION.md` §3.

Tests :
- chaque route citée existe et sa dépendance FastAPI correspond à l'action ;
- pour chaque rôle, la permission affichée est égale à la réponse réelle, un refus étant un 403 ;
- la création d'espace est réservée aux administrateurs.

Rôles existants seulement (Lecteur, Analyste, Administrateur, plus l'administrateur de plateforme). Il n'existe aucun
droit propre à un espace.

## 5. Profil, mot de passe et sécurité

- Protections M02 rejouées sans modification :
  - dernier administrateur (409) ;
  - sessions fermées après un changement de rôle ou un retrait (401) ;
  - déjà membre (409) ; rôle invalide (422) ;
  - CSRF (403) ;
  - invitation à usage unique (second usage : 400) ;
  - invitation expirée ;
  - `no-store`.
- Aucune réponse ne contient de jeton, d'empreinte ni de chemin ; les lectures n'écrivent rien (comptes de tables inchangés).
- Capacités absentes et risques : `DECISION_CAPACITES_ABSENTES_L09.md`.
  - Pas de limitation de débit sur `change-password`.
  - **Défaut M02** : `POST /api/security/workspaces/{slug}/assign` répond 500 sans audit après avoir appliqué le
    rattachement. La correction est proposée, **non appliquée** (hors périmètre).
- Vues enregistrées : isolation vérifiée par HTTP (un membre retiré et l'administrateur d'une autre organisation obtiennent 404) ; vues par (utilisateur, organisation, espace) côté serveur (L06).
  Le partage est reporté (D-M06-96).
- UX-26 est **partiellement résolu** (dépend de M02 pour le reste).
- SEC-06 et SEC-07 restent ouverts ; aucune exposition publique.

## 6. Recettes

| Recette | Résultat | Nature |
|---|---|---|
| `tests/unit/test_m06_l09_admin_api.py` | 16/16 ; ensemble ciblé (L09, modules web, autorisation, middleware, L08, API UI, suppression d'espace) : **79 réussis** | testé |
| `node --test tests/web/*.test.mjs` | **115/115** (dont `admin_logic.test.mjs` 10, L09 de `nav.test.mjs`) | testé |
| `tests/e2e/recette_transversale_m06_l09.py` (HTTP, 17 étapes §19) | **17/17 étapes, 9/9 contrôles** : invitation, acceptation, second usage refusé, droits = matrice, rôle changé puis session fermée, nouveaux droits, retrait, aucune donnée résiduelle, isolation de la deuxième organisation, modification simultanée (un seul état final), activité sans secret | scénario réel sur instance QA |
| `tests/e2e/recette_m06_l09.mjs` (navigateur, deux navigateurs) | **18/18** : invitation par l'interface (lien jamais journalisé), acceptation dans un autre navigateur, administration refusée au membre, phrase exacte du récapitulatif, session fermée dans **deux onglets** à la requête suivante (UX-32), nouveaux droits, ancien formulaire détecté, dernier administrateur, retrait (focus « Annuler »), reconnexion « Aucun espace disponible », retour arrière après déconnexion sans donnée, changement rapide d'organisation (seule la dernière affichée), préférences au rechargement, stockage du navigateur, P-14 | scénario réel sur instance QA |

Rapports :
- `captures/l09/recette_transversale_l09.json` ;
- `captures/l09/recette_m06_l09.json` (adresses remplacées par « adresse synthétique »).

Lint bloquant de la CI : 0.

## 7. Isolation

- Organisation étrangère : 404 sur toutes les lectures d'administration et sur ses espaces.
- Un même utilisateur lecteur dans une organisation et administrateur dans une autre n'hérite d'aucun droit.
- Noms identiques, noms de 120 caractères et noms Unicode (« Société Ñandú — 東京 ») testés.
- Changement d'organisation : paramètres remis à zéro, lectures de la vue annulées, réponse tardive ignorée (B15).
- Déconnexion : dernier espace oublié, `horizon.recent.*` purgés.

## 8. Performances

Mesures réalisées avec la fixture `tests/performance/fixture_admin_l09.py`, sur une instance QA uniquement : organisations « Perf L09 » de
10, 100 et 1 000 membres ou espaces, plus un administrateur dédié (non administrateur de plateforme).
Rapport : `captures/l09/perf_l09.json`.

| Mesure | Résultat |
|---|---|
| JS à l'ouverture (hors graphiques) | **79,0 Kio gzip** (limite 150), 17 modules ; Mon compte et Administration ajoutent 14,4 Kio à la demande |
| Membres 10 / 100 / 1 000 : premier affichage | 125 / 124 / **412 ms** (médianes sur 3) ; **5 requêtes, quel que soit N** (aucune par ligne) |
| Filtre (1 000 membres) | 15 ms, 0 requête ; fenêtre de rôle : ≤ 5 ms |
| Espaces 10 / 100 / 1 000 : premier affichage | 125 / 125 / 123 ms ; 2 requêtes ; 25 lignes par page (« Page 1 sur 40 ») |
| `/api/account` (1 110 espaces) | **14 ms** (4,5 s avant correction, UX-78) |
| 50 navigations compte / administration | dérive entre les navigations 10 et 46 (même page) : +0,1 Mio de tas, 0 nœud, 0 écouteur |
| Réserve | `/api/spaces` 3,9 s pour 1 110 espaces visibles (M02, UX-76), lu une fois par la coquille |

Les valeurs plancher d'environ 124 ms incluent l'intervalle d'attente du script (le rendu est plus court).

## 9. Accessibilité

Audit complet : **33/33, 0 constat, 494 configurations** ; négatif 13/13 ; rapide rejoué après les correctifs
(`MATRICE_ACCESSIBILITE.md` §9).

Couverture :
- largeurs 320 à 1 920 px, zoom 200 et 400 %, thèmes clair et sombre ;
- fenêtres au clavier, erreurs de formulaire, refus opposé au lecteur.

UX-74 et UX-75 ont été trouvés puis corrigés. NVDA n'est pas installé : l'essai reste non réalisé.

## 10. Captures

15 captures, liens au SHA `5642e6e` : `captures/l09/PLANCHE.md`.

Sur la capture 05, le lien d'invitation est masqué dans la page avant la prise de vue.

## 11. Réserves

- UX-26 partiel (M02) ; PASSWORD-RESET, révocation d'invitation, liste des sessions, profil modifiable, renommage
  d'espace et partage de vues sont absents (proposés, non autorisés).
- Défaut M02 `workspaces/assign` (500, sans audit) et absence de limitation sur `change-password` : non corrigés.
- UX-76 (`/api/spaces` à 1 000+ espaces) ; UX-59 inchangé.
- **GitGuardian 46091224 (faux positif)** : deux chaînes de test `"abcdefghijklm"` (`tests/web/admin_logic.test.mjs`, commit
  `24bec19`) détectées comme « Generic Password ». Ce ne sont pas des secrets (valeurs factices d'un contrôle de longueur).
  Elles sont remplacées par des valeurs construites ; l'historique n'est pas réécrit (aucun force-push). L'incident reste
  à **classer par le propriétaire** dans GitGuardian, qui n'est pas désactivé. Tant qu'il n'est pas classé, ce contrôle reste rouge sur la PR.
- Vérifications non faites :
  - essai avec un lecteur d'écran réel ;
  - recette graphique manuelle du propriétaire (facultative) ;
  - aucun envoi de message réel (par construction).
- L'administration d'une organisation par un administrateur de plateforme non membre est possible (règle M02 existante,
  `require_organization_admin`) ; elle est affichée « Administrateur de la plateforme (sans appartenance) ».

## 12. L09-BIS

Note préparatoire seulement : `NOTE_L09_BIS.md` (référentiel produit descriptif versionné séparément des ventes).
Rien n'est implémenté.

## 13. Recommandations pour L10

1. Rejouer l'ensemble des recettes M06 (L02 à L09) sur un seul SHA, avec la suite complète en CI.
2. Faire décider par le propriétaire des lots M02 proposés : correction `workspaces/assign`, limitation de
   `change-password`, révocation d'invitation, PASSWORD-RESET.
3. Traiter UX-76 côté M02 (liste des espaces sans relire chaque dossier) avant tout usage à plus de 500 espaces.
4. Faire l'essai avec un lecteur d'écran réel si un poste équipé est disponible.
5. Faire une recette avec des utilisateurs, si des participants sont disponibles.

# M06-L09-BIS — référentiel produits et classification commerciale (01/01/2027)

Périmètre autorisé par le propriétaire le 01/01/2027 : finaliser L09-SEC, fusionner #33 dans la branche M06, réaliser
L09-BIS. Aucune fusion dans `main`, aucun déploiement, aucune migration de l'installation personnelle, L10 non
commencé. Données synthétiques uniquement (graines 6409 et 20270101), instance QA isolée (port 8061).

Niveaux de preuve :
- **implémenté** : code présent ;
- **testé** : test automatisé exécuté ;
- **mesuré** : banc ;
- **observé** : capture ou recette navigateur ;
- **démontré sur données synthétiques** ;
- **non vérifié**.

## 1. Branche, commits, CI

- Branche `feature/m06-l09-bis`, issue de `feature/module-06-ux-ui` au SHA `bfd5747` (fusion de #33).
- Commits par sous-lot :
  - A `f0b552e` : contrat et stockage ;
  - B `76dc2e5` : lectures ;
  - C `a75a3b7` : routes et protections M02, UX-86 ;
  - D `166ef84` : interface ;
  - E `ba6f48e` : analyses par classification ;
  - F `ceb09aa` : intégration descriptive ;
  - G : recettes, audit étendu, performance, documents, planche, UX-98.
- CI : voir la description de la PR de ce lot (SHA final et run publiés après exécution).

## 2. L09-SEC (partie A)

- CI au SHA exact `86e1df1`, run 53138327624.
  - Tentative 1 : `test` en échec sur `tests/module05/test_m05_l10_journal.py::test_background_compute_over_http`
    (calcul « interrompu »). Ce fichier n'est pas touché par le diff. Le test passe en local (19/19).
  - Tentative 2 (tâche échouée seulement) : **6/6 succès**.
  - Conclusion : échec intermittent du calcul en tâche de fond M05, **non corrigé** (hors périmètre), signalé.
- GitGuardian de #33 : vert.
- #33 fusionnée par commit de fusion dans `feature/module-06-ux-ui` seulement (`bfd5747`). Contrôle du SHA de tête
  (`--match-head-commit 86e1df1`). Branche source conservée.

## 3. Architecture

- `src/catalog/` :
  - `contract.py` : champs, identité, contrôles, propositions de colonnes ;
  - `store.py` : versions immuables, pointeur courant, publication par `ImportTransaction`, réactivation ;
  - `query.py` : liste, facettes, fiche, historique, comparaison, export.
- Routes : `src/serve/catalog_api.py`.
- Analyses : `src/analytics/sales.py`, contrat 1.2.
- Interface :
  - `views/catalog.js`, `catalog_logic.js` (pur), `catalog_label.js` ;
  - extensions de `sales_analysis.js` et `views/sales.js`.
- Le référentiel est séparé des ventes. Aucun fichier de ventes n'est écrit. L'identité des versions M03 est
  inchangée. Répertoires M03 à M05 non modifiés.
- Contrats : `CONTRAT_REFERENTIEL_PRODUITS.md`, `CONTRAT_CLASSIFICATIONS_COMMERCIALES.md`.
- Décisions : D-M06-112 à 118.

## 4. Fonctionnalités (implémenté, testé, observé)

- **Référentiel facultatif à 8 champs**, dont seul le code est obligatoire. Codes lus tels qu'écrits. Aucun
  rapprochement par libellé. Un produit vendu sans correspondance est « Non classé ».
- **Import en cinq étapes** : fichier, colonnes, vérification, aperçu, publication explicite. Intentions « mise à
  jour » et « remplacement complet », ce dernier confirmé.
- **Liste** : recherche, filtres par niveau, états. **Fiche** en tiroir, sans aucun calcul. **Historique** :
  comparaison, export, réactivation.
- **Analyses des ventes « Par classification »** : descente agrégé → détail, chemin affiché, version affichée.
- **Prévoir et Approvisionner** : libellé et classification à côté du code, descriptif seulement.
- **Guide utilisateur** : `GUIDE_REFERENTIEL_PRODUITS.md`.

## 5. Import et qualité

Aucun score global. Chaque problème indique sa conséquence, sa correction et le contrôle suivant. Problèmes traités :
- doublon contradictoire (bloquant) ;
- doublon identique (fusionné, signalé) ;
- code vide ;
- zéros initiaux probablement perdus (signalé, jamais corrigé) ;
- formule ;
- libellé trop long (bloquant, jamais tronqué) ;
- produits vendus qui resteraient non classés ;
- références sans vente.

L'aperçu est recalculé par le serveur et lié par jeton. Un aperçu périmé est refusé (409). Le remplacement complet
et le changement massif de classification exigent une confirmation.

## 6. Historisation

- Versions immuables, datées et attribuées. Pointeur courant unique.
- Publication atomique sous le verrou de l'espace. Publication idempotente : un contenu identique ne crée aucune
  version.
- La réactivation crée une nouvelle version au contenu ancien.
- Une version illisible est refusée, jamais lue.

## 7. Analyses et preuves

- La même version du référentiel s'applique aux deux périodes, et elle est affichée.
- **Exemple calculé à la main** : 1 000 EUR déplacés de la famille A vers B ne créent aucune variation (testé).
- **Partition générative** : la somme des groupes, « Non classé » compris, égale le total (testé).
- CA à prix estimé déclaré par groupe et au total (testé).
- Vues enregistrées avec classification : la version est figée (UX-88, testé).
- Exports : la version est nommée (testé).
- Aucune causalité affichée.

## 8. Parité (démontré sur données synthétiques)

La recette HTTP `recette_m06_l09_bis.py` a réussi **16/16** (tag b5, après UX-98) : empreintes identiques avant et
après publication, reclassification et réactivation, pour :
- la version des ventes M03 ;
- les prévisions M04 ;
- les recommandations et le journal M05 ;
- les nombres des analyses.

Aucun modèle, seuil, intervalle ni recommandation ne lit le référentiel.

## 9. Sécurité (testé)

- Droits :
  - lecteur : lecture seulement ;
  - analyste et administrateur : export, import, publication, réactivation.
- Isolation entre organisations (404). CSRF exigé.
- Audit `catalog.publish` et `catalog.reactivate` dans la transaction : en cas d'échec, 503 `no-store` et rien
  n'est publié.
- Limites : 64 Mio en flux, 200 000 lignes, extensions contrôlées, fichier vide refusé. Export protégé contre les
  formules.
- UX-86 : le dépôt suit la limite des dépôts ; les étapes JSON gardent 2 Mio. **Aucune protection M02 abaissée.**

## 10. Performances (mesuré)

Voir `RESULTATS_PERF_L09_BIS.md`.
- **10 000 références** : tous les objectifs figés sont atteints (recherche p95 164 ms, filtre 181 ms, fiche 153 ms,
  JS initial 79,9 Kio).
- **50 000 références** : recherche navigateur p95 **396 ms > 300 ms** (réserve UX-92). Les autres objectifs sont
  atteints.
- Aucune optimisation n'a été faite.
- UX-59 reste en réserve.

## 11. Recettes

| Recette | Résultat |
|---|---|
| HTTP | 16/16 |
| Navigateur | 18/18 |
| Tests pytest ciblés | 195 réussis |
| Middleware et intégration | 121 réussis, 4 ignorés |
| Tests JS | 120/120 |
| flake8 bloquant | 0 |

## 12. Accessibilité et captures (observé)

- Audit bloquant étendu au référentiel : **49/49, 0 constat, 598 configurations** ; audit négatif 13/13.
- Planche `captures/l09_bis/` : 20 captures relues une à une. Preuves JSON dans le même dossier.
- Lecteur d'écran réel : **non vérifié**. Aucune revendication WCAG.
- Démo animée : non réalisée.

## 13. Défauts (registre `REGISTRE_DEFAUTS_UX.md`)

Résolus avant livraison :
- UX-86 : dépôt de plus de 2 Mio refusé ;
- UX-87 : facette prisonnière de son filtre ;
- UX-88 : vue enregistrée non figée ;
- UX-89 : contrat surestimé ;
- UX-90 : débordement à 320 px ;
- UX-91 (P1) : fiche jamais affichée ;
- UX-93 : onglet d'import montré au lecteur ;
- UX-94 : libellés en double ;
- UX-95 : unité brute ;
- UX-96 : fiche restée ouverte sur la page suivante ;
- UX-97 : mention d'export répétée ;
- UX-98 : forme de réponse.

Ouverts :
- UX-92 : recherche à 50 000 ;
- UX-59.

## 14. Limites et reports

- Filtre des stocks ou des prévisions par classification : non implémenté.
- Classification par magasin : non prévue en v1.
- Aperçu et publication au-delà de 5 s à 50 000 références : seule la progression de l'envoi est affichée.
- Une seule machine, réseau local.
- Recette graphique manuelle : non réalisée (facultative).
- Deux dossiers temporaires d'audit conservés par `horizon-clean.bat` (ils contiennent une base SQLite) :
  `%TEMP%\horizon-qa-ui-audit-35259khs`, `…-j5y8ese5` (3,8 Mo). Aucune suppression manuelle.

## 15. Recommandations pour L10

1. Optimiser la recherche à 50 000 références : ne pas recalculer les facettes à chaque frappe, avec une mesure avant
   et après (UX-92).
2. Traiter l'intermittence de `test_background_compute_over_http` (M05) dans un lot dédié.
3. Décider du filtre d'affichage des stocks par rayon ou famille. S'il est ajouté, il doit rester un filtre
   d'affichage seulement.
4. UX-59 : lecture de la version des ventes, hors M06.

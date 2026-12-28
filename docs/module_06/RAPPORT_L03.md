# M06-L03 — Design system, Synthèse (Piloter) et connexion

Date : 28-29/12/2026. Branche `feature/module-06-ux-ui`, PR #32 (brouillon). Base : `a4b95c5` (L02 validé).
Autorisation : message du propriétaire du 28/12 (L03 intégral ; ni L04, ni fusion, ni déploiement). La validation
esthétique finale revient au propriétaire.

Légende des preuves : **réalisé** (code présent), **testé** (test automatique exécuté), **observé** (capture relue),
**non vérifié**.

## 1. Préparation

- `PLAN_IMPLEMENTATION.md` : statut obsolète (ligne 3) corrigé ; ligne L03 complétée.
- Décisions D-M06-28 à 39 (`DECISIONS_ARCHITECTURE.md`), en bref : confirmation de session avant le cache (28),
  recherche de magasins au serveur (29), univers mobiles en grille (30), jetons uniques (31), ECharts à la demande
  (32), Synthèse en six zones (33), fraîcheur au serveur (34), priorités de stock lues (35), totaux par unité (36),
  mouvement (37), connexion (38), variations selon le sens métier (39).

## 2. L03-A — corrections préalables

| Point | Correction | Preuve |
|---|---|---|
| A. UX-32 sessions | `session.js` : cache servi seulement après confirmation de session (300 ms) ; 401 = purge et retour à la connexion dans tous les onglets (`BroadcastChannel`) ; reconfirmation au retour sur l'onglet et après le cache du navigateur ; 403 et espace retiré expliqués | **testé** `recette_m06_l03_session.mjs` 16/16 (expiration, rôle retiré, espace retiré, déconnexion dans un autre onglet, précédent / suivant, bfcache, onglet inactif, réponse tardive, changement de personne, 403, coût ≤ 1 vérification par navigation, fenêtres d'administration) |
| B. Mobile < 400 px | barre des univers en grille de 4 colonnes | **testé** « quatre univers visibles à 320 » ; **observé** `recette/10-synthese-320x720.png` |
| C. UX-28 avec un vrai entraînement | entraînement soumis (202), état `running` avec le worker ; 6 allers-retours Synthèse ↔ Fiabilité | **testé** `recette_m06_l03_ux28.mjs` 8/8 : écouteurs `job` Synthèse 0, Fiabilité 1 (vue affichée), document 6 → 6, tas 14,4 → 12,8 Mio (`captures/l03/ux28.json`) |
| D. Plus de 2 000 magasins | `GET /api/spaces/{space}/stores?q=&limit=` (lecture, ≤ 200 résultats, `q` ≤ 120) ; recherche serveur 250 ms après la frappe ; note « Liste partielle » ; magasin d'URL vérifié par `exact` | **testé** `test_web_api.py::test_store_search_covers_every_store_beyond_the_summary_cap` (borne du résumé abaissée à 1 : dernier magasin retrouvé, `exact`), `test_api_ui.py` (droits sur la route) ; parcours navigateur au-delà de 2 000 magasins **non vérifié** (aucun jeu de cette taille en recette) |

## 3. L03-B — design system

`DESIGN_SYSTEM.md` : jetons sémantiques (fonds, surfaces, navigation, textes, bordures, sélection, action, focus,
succès, information, avertissement, sérieux, erreur ; données observé / prévision / comparaison / simulation /
rupture / indisponible), mesurés dans les deux thèmes (texte ≥ 4,85:1 en clair, ≥ 6,06:1 en sombre ; focus ≥ 4,0:1).
Inter locale, chiffres tabulaires, espacements 4-32 px, rayons 4 / 6 / 8 px, contrôles 28 / 32 / 40 px.
Composants : `components.js` (variation, fait, indicateur, indicateur remplacé par une action, situation, en-tête
de section, bascule graphique / tableau) et états des boutons et champs (`app.css`). Une galerie séparée n'a pas été
jugée utile (états couverts par la recette et les captures).

Choix graphiques : fond gris très clair et surfaces blanches sans ombre ; une seule couleur d'action (vert
pétrole #007966, le même que le symbole) ; barre latérale sombre conservée ; bleu = observé, orange = prévision,
gris = comparaison, vert = simulation ; rouge réservé aux ruptures et erreurs ; aucune illustration, aucun dégradé
décoratif, aucun badge systématique.

## 4. L03-C — Synthèse (Piloter)

Six zones, de haut en bas :

1. **Contexte** : titre, actions (export selon les droits, toutes les prévisions), période prévue (avec « période
   passée » ou « déjà commencée »), périmètre, dernières ventes et âge, date de référence du serveur.
2. **Situation** : tâche en cours, alertes du serveur avec action selon les droits. Sans alerte : « Aucune alerte
   connue au {date} (date du serveur) » et sa réserve — jamais « saine ».
3. **Indicateurs** : ventes prévues (une valeur par unité, variations vs période précédente et an dernier si elle
   existe), chiffre d'affaires (une ligne par devise, ou « Compléter les prix » avec le motif), écart moyen mesuré
   (par semaine et jour par jour).
4. **Graphique dominant** : observé et prévu, trait au dernier jour observé, fourchette seulement si elle existe
   (sinon dit), sélecteur d'unité, tableau équivalent, « une prévision n'est pas une quantité à commander ».
5. **Priorités** : catégories de stock lues dans le résumé d'inventaire (trois éléments nommés, « et N autres »,
   lien), deux hausses et deux baisses attendues ; aucun score.
6. **Analyses** (repliées) : lecture des prévisions par type de ventes, répartitions par produit et magasin
   (dessinées à l'ouverture), informations sur la mesure de l'écart.

États sans prévision : espace vide (import selon le rôle), données importées sans préparation (bouton si le rôle le
permet, sinon le motif), préparation en cours (faits et étapes).

## 5. Intégrité des données affichées

| Règle | Mise en œuvre | Preuve |
|---|---|---|
| Aucune unité ni devise additionnée | `total.by_unit` (serveur), un chiffre et une courbe par unité ; chiffre d'affaires par devise | **testé** `test_m06_l03_total_by_unit.py`, recette scénarios 6 et 8 |
| Aucun partiel présenté comme total | mention « partiel » et provenance sur l'indicateur ; `totals_scope` conservé | recette scénario 5 |
| Aucun zéro pour une inconnue | variation absente = rien ; « — » remplacé par un motif ou une action (UX-05) | `components.test.mjs`, recette scénario 7 |
| Prévision ≠ commande | mention sous le graphique ; priorités de stock lues, jamais recalculées | recette scénario 5 |
| Couleur selon le sens métier | `variation(…, { sense })`, « stable » sous 0,5 % | `components.test.mjs` |
| Fraîcheur fournie par le serveur | `summary.freshness` (D-M06-34) | `test_web_api.py`, recette scénario 9 |
| UTC | dates de vente = jours calendaires sans fuseau ; date de référence = date locale du serveur ; horodatages techniques en UTC | D-M06-34 |

## 6. L03-D — connexion ; L03-E — mouvement

Connexion (`boot.js`) : deux colonnes (marque et périmètre factuels ; formulaire), `autocomplete` username et
current-password, labels associés, afficher / masquer le mot de passe, majuscules verrouillées signalées, champ vide
signalé sans appel serveur, messages en français (le message anglais du serveur n'est plus affiché), 429 conservé,
thème posé avant le rendu. Aucune statistique ni promesse. Route et mécanisme d'authentification inchangés.
**Testé** (recette, 8 contrôles), **observé** (`apres/connexion-*.png`).

Mouvement : 120 / 180 / 220 ms, graphiques 260 ms, rien en mouvement réduit. **Réalisé** ; mouvement réduit
**non vérifié visuellement** (règle CSS globale).

## 7. Performances (avant `a4b95c5` / après, même serveur, mêmes données)

Mesures `tests/e2e/perf_m06_l03.mjs` (Edge sans interface, cache vidé pour les mesures « à froid ») :
`captures/l03/perf_avant.json`, `perf_apres.json`.

| Mesure | Avant | Après |
|---|---|---|
| Connexion : prête | 950 ms | 941 ms |
| Connexion : poids transféré | 413 Kio (ECharts compris) | **92 Kio** (ECharts non chargé) |
| Synthèse à froid : vue affichée | 595 ms | **366 ms** |
| Synthèse à froid : graphique principal dessiné | 596 ms | 528 ms |
| Synthèse à froid : requêtes / poids / appels API | 33 / 560 Kio / 4 | 36 / 581 Kio / 5 (résumé des stocks ajouté) |
| Synthèse à chaud : graphique | 238 ms | 277 ms |
| Navigations (médianes) prévisions / données / stocks / synthèse | 64 / 63 / 169 / 62 ms | 64 / 60 / 169 / 65 ms |
| Tas après navigations | 18 Mio | 12 Mio |
| Bascule de thème | 14-19 ms | 12-19 ms |

Note : « avant », les répartitions étaient dessinées d'office ; « après », elles le sont à l'ouverture de leur
section. La mesure « graphique » porte sur les graphiques visibles. La Synthèse à chaud est 39 ms plus lente
(appel supplémentaire au résumé des stocks, chargement d'ECharts depuis le cache).

Taille des scripts (octets, LF ; compressé gzip -9) : `app.js` 46 634 → **45 697** (14 422 → 14 410) — les
fenêtres d'administration des espaces et la vérification « espace retiré » sont chargées à la demande
(`space_admin.js`). Ajouts : `session.js` 3 907, `components.js` 4 068 ; `dashboard.js` 22 058 → 34 075 ;
`app.css` 34 374 → 46 769, `shell.css` 14 920 → 13 401.

## 8. Tests et recettes

| Contrôle | Commande | Résultat |
|---|---|---|
| Lint bloquant | `python -m flake8 src tests --count --select=E9,F63,F7,F82` | 0 |
| Tests ciblés | `pytest tests/unit/test_m06_web_modules.py tests/unit/test_m06_l03_total_by_unit.py tests/module04/test_m04_l10_defects.py tests/integration/test_web_api.py tests/integration/test_api_ui.py` | 71 réussis (avant l'extraction de `space_admin.js` ; `test_m06_web_modules` rejoué après : 9 réussis) |
| Sécurité d'import, M05 UX, socle M03 | `pytest tests/integration/test_import_http_security.py tests/module05/test_m05_l10_ux.py tests/module03` | 1 025 réussis |
| Modules purs (Node) | `node --test tests/web/*.test.mjs` | 58 réussis |
| Modules ES | `node --input-type=module --check` sur chaque script modifié | 0 erreur |
| Recette L03 (16 scénarios) | `node tests/e2e/recette_m06_l03.mjs 8061 …` | **45/45** (`captures/l03/recette_m06_l03.json`) |
| Recette sessions (UX-32) | `node tests/e2e/recette_m06_l03_session.mjs 8061 …` | **16/16** |
| UX-28 avec tâche réelle | `node tests/e2e/recette_m06_l03_ux28.mjs 8061 …` | **8/8** |
| Non-régression L02 / L01 | `recette_m06_l02.mjs`, `recette_m06_l01.mjs` | **102/102**, **19/19** |
| CI (6 contrôles, suite complète) | PR #32 | §11 |

Scénarios (données synthétiques, graines d'interface 6202 et 6301 à 6306, `tests/e2e/setup_m06_l03.py`) :
1 organisation sans espace ; 2 espace vide ; 3 importé sans préparation ; 4 historique trop court (refusé à
l'import : aucun chiffre inventé) ; 5 espace complet ; 6 plusieurs unités ; 7 sans prix ; 8 deux devises (EUR, XOF) ;
9 données anciennes (391 jours) ; 10 modèle en retard de 10 jours ; 11 fourchette absente ; 12 ventes intermittentes ;
13 lecteur ; 14 noms Unicode et tentative d'injection (aucune exécution, texte littéral) ; 15 lenteur (squelette) et
erreur serveur ; 16 entraînement en cours. Revue : largeurs 320, 390, 768, 1 024, 1 366, 1 440, 1 920 px sans
débordement ; zoom 200 % et 400 % ; deux thèmes ; deux modes ; à 1366×768, contexte, situation et indicateurs
visibles sans défiler.

Recette graphique manuelle : **non réalisée** (facultative) ; lecteur d'écran réel : **non vérifié** (L04).

## 9. Captures

Planche comparative : [`captures/l03/PLANCHE.md`](captures/l03/PLANCHE.md) (connexion, Synthèse simple, expert,
sombre, mobile, un magasin, données anciennes, espace vide, importé sans préparation, multi-unités, deux devises).
Captures de recette : [`captures/l03/recette/`](captures/l03/recette/). Séquence animée : non réalisée.

## 10. Contrats préservés

Aucun moteur scientifique, seuil, contrat M03-M05 ni protection M02 modifié. Ajouts serveur en lecture seule :
`summary.freshness`, `dashboard.total.by_unit`, `GET …/stores` (droit de lecture de l'espace, paramètres bornés).
CSP inchangée (`script-src 'self'`) ; aucun script en ligne ; aucun secret ; données synthétiques uniquement ; port
8000 et instance du propriétaire non touchés.

## 11. CI

Voir la description de la PR #32 (SHA final et résultat des 6 contrôles).

## 12. Défauts restants et recommandations pour L04

- Orange de prévision en clair à 2,88:1 sur la surface (élément graphique) : compensé par légende, trait et
  tableau ; à requalifier en L04.
- Lecteur d'écran réel (NVDA) et navigation clavier complète des graphiques : L04.
- Synthèse à chaud +39 ms (résumé des stocks) : acceptable ; mise en cache serveur possible.
- Pages autres que la Synthèse : jetons appliqués, mise en page inchangée (lots L05 à L09).
- Mouvement réduit : vérification visuelle à faire en L04.
- Seuils de fraîcheur (2 et 7 jours) : conventions d'interface, à faire confirmer par le propriétaire.

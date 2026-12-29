# M06-L05 — Refonte professionnelle de l'espace Approvisionner

Date : 29/12/2026. Branche `feature/module-06-ux-ui`, PR #32 (brouillon). Base : `e2bbf90` (L04 validé par le
propriétaire). Autorisation : message du propriétaire du 29/12 (L05 intégral ; ni L06, ni fusion, ni déploiement).

Légende des preuves : **réalisé** (code présent), **testé** (test automatique exécuté), **observé** (capture relue),
**non vérifié**. Statut des capacités : **opérationnel** (vraie chaîne M05), **conditionnel** (dépend de données
déclarées), **démonstration** (fixture d'affichage), **impossible** (refusé par conception).

## 1. Commits

| Commit | Contenu |
|---|---|
| `9925945` | L05-A : Synthèse sans contradiction stocks / prévisions, motifs centralisés (`motifs.js`), raccourcis à une touche désactivables (UX-45) |
| `0c81375` | L05-B : extensions de présentation de `src/inventory/views.py` (suivi, consultation, fraîcheur, ouverture, fournisseurs) |
| `f53ab32` | L05-C à I : situation, file de travail, fiche unique, projection, simulateur, décision et suivi |
| `d592936` | recettes navigateur M05 (L09, L10) adaptées ; trois défauts corrigés |
| `feddaec` | audit ui-a11y étendu (1.4.12, 1.4.13, graphiques nuls / négatifs, retour mobile) ; deux défauts corrigés |
| `10efc5e` | recette L05 (P-11 à P-15, 28 scénarios) ; sept défauts d'affichage corrigés |
| commit de clôture | banc de performance §14 et cache des ventes récentes (D-M06-59), code interne retiré du simulateur, libellé unifié, planche, démonstration, documents |

SHA final, CI : description de la PR #32.

## 2. Architecture et parcours

**Entrées** (D-M06-51) : Situation des stocks · Produits à suivre (file + fiche) · Suivi des décisions · Fournisseurs.
La préparation et les imports quittent les onglets (liens contextuels depuis la fiche, rubrique Données) ; toutes les
anciennes adresses `tab=…` restent valides.

```
Situation ──► « Ouvrir la file de travail »
File (filtres et page dans l'URL) ──► Fiche (paramètre p, sans recharger la vue)
     ▲                                  ├─ Pourquoi · Quel risque (projection + tableau) · Ce qui est connu · Ce que le système ignore
     └── Retour (filtre, défilement,    ├─ Proposition · Simulation « et si… » (Référence / Scénario / Différence)
         focus restaurés)               └─ Décision (journal M05) ──► référence suivante ; historique réel
```

Côté client : `views/stocks.js` (routeur des onglets), `views/stk/{situation,queue,item,projection,simulator,decision,
followup,prep,common}.js`, `stock_queue.js` (logique pure, testée par Node), `motifs.js` (traductions), `charts.js`
(`projectionChart`). Côté serveur : `src/inventory/views.py` (présentation seulement, D-M06-57) et
`src/serve/inventory_api.py` (paramètres de filtre). Aucune route d'écriture ajoutée.

Parcours : P-11 file → trois références successives ; P-12 simulation ; P-13 décision et suivi ; P-14 saisie d'un
relevé puis retour à la fiche ; P-15 référence de niveau C. Côte à côte à partir de 1 500 px ; pleine page en dessous.

## 3. Fonctionnalités conservées

Toutes les routes, réponses et écritures M05 : calcul en tâche de fond et annulation, export de l'inventaire et des
recommandations, journal (réponses, corrections, rapprochements), suivi et alertes, imports et saisie, préparation,
fraîcheur actuelle / historique / périmée, niveaux A / B / C et leurs motifs, mode simple / expert, `stock_90` réservé
à l'expert. Recettes M05 adaptées aux nouveaux sélecteurs avec les **mêmes assertions** : L09 43/43, L10 85/86 (seul
échec : « jeu périmé avant recalcul », état consommé par une passe antérieure où le contrôle était réussi).

## 4. Défauts trouvés et corrigés

Registre : UX-10, UX-23, UX-45 résolus ; UX-46 à UX-52 (`REGISTRE_DEFAUTS_UX.md`). Résumé : motifs comptés deux fois ;
codes bruts (statut de commande, mesure, unité, « (L08-B) » dans la simulation) ; accords (« dans 0 jour »,
« 0 ligne(s) ») ; délais dits « observés » quelle que soit leur source ; « avant livraison » / « avant réception » ;
graduations décimales pour des pièces ; indicateur indisponible affiché 0 ; débordement de la lecture experte ; fiche
plein écran sans `h1` ; page mobile élargie par des textes masqués ; `aria-invalid` manquant ; historique répétitif ;
file mobile surchargée ; **fiche lente à 1 000 références** (1,9 s → 0,44 s médiane, UX-52 partiel).

## 5. Parcours P-11 à P-15 (recette `tests/e2e/recette_m06_l05.mjs`)

**75/75** contrôles (réel 47/47, fixture 28/28), serveur QA isolé, 29/12. P-11 : trois références successives, filtre
et focus conservés, consulter ≠ traiter. P-12 : réception initiale puis +2 j et +4 j (trois dates distinctes),
réponse ancienne jamais affichée, « Rétablir l'initial », résultat sans code interne. P-13 : décision « modifiée »
depuis la fiche, retrouvée dans le suivi et l'historique réel. P-14 : relevé pré-rempli puis retour à la fiche. P-15 :
niveau C (motif, action, aucune quantité). Droits : lecteur (lecture seule, 403 serveur), changement de rôle en cours
(refus, rien d'enregistré, rôle rétabli), autre organisation (404 API et interface), session expirée (retour à la
connexion), double soumission (un événement). Scénarios en **démonstration** (fixtures, nature déclarée) : S-04, 05,
07, 08, 10, 12, 14, 15, 16, 18, 20, 21, 25 (erreur 500 au calcul), 28 (résumé vide).

## 6. Garanties scientifiques et sécurité

- Moteurs, seuils, politiques, niveaux et résultats M04 / M05 **inchangés** ; aucune graine réservée utilisée (banc :
  20261229, déjà publique ; interface : 6401). Le cache D-M06-59 rend les mêmes valeurs que la lecture directe
  (test `test_item_recent_sales_cache_is_identical_reused_and_keyed_on_data_and_config` ; 28 références comparées à
  1 000 : 0 écart).
- Valeur inconnue = « inconnue », jamais 0 ; quantité de niveau C jamais affichée ; une décision est une déclaration,
  jamais une commande ; aucun score de priorité ni note de fournisseur.
- Protections M02 intactes : autorisation serveur (403 / 404 vérifiés), CSRF, CSP (aucun script en ligne), journal
  idempotent. Aucune donnée personnelle, aucun jeu final, aucun déploiement.

## 7. Mesures (§14) — `tests/performance/perf_m06_l05.py`

Méthode : par palier, vraie chaîne M03 → M04 → M05 (`benchmark_inventory_l10.py`, 600 jours), serveur uvicorn isolé,
Edge sans interface, 1 366 × 768. Temps = de l'action à l'état affiché, mesuré dans la page ; « serveur » = temps
jusqu'aux en-têtes de l'appel le plus lent (127.0.0.1 : réseau négligeable, le reste est le navigateur). Résultats :
`captures/l05/perf_l05.json` et `perf_*.json`.

| Étape | 100 réf. | dont serveur | 1 000 réf. | dont serveur | requêtes |
|---|---|---|---|---|---|
| Ouverture de Stocks + situation | 82 ms | 68 ms | 538 ms (ouverture et file ensemble*) | 655 ms (résumé) | 6 |
| File | 67 ms | 51 ms | (*) | (*) | 1 |
| Recherche | 98 ms | 85 ms | 436 ms | 419 ms | 1 |
| Filtre | 53 ms | 44 ms | 260 ms | 245 ms | 1 |
| Première fiche | 529 ms | 258 ms | **1 601 ms** | 1 165 ms | 3 |
| Fiche suivante | 256 ms | 230 ms | 510 ms | 486 ms | 2 |
| 100 fiches suivantes : médiane / p95 | 249 / 305 ms | | **436 / 543 ms** | | 2 chacune |
| Simulation | 194 ms | 174 ms | 365 ms | 340 ms | 1 |
| Retour à la file | 16 ms | 0 | 17 ms | 0 | 0 |
| Décision (« reportée ») puis référence suivante | 288 ms | 210 ms | 645 ms | 413 ms | 3 |
| Mémoire JS (après ramasse-miettes) avant → après 100 fiches | 6,5 → 16,1 Mio | | 6,5 → 8,6 Mio | | |
| Nœuds DOM avant → après | 1 838 → 1 816 | | 2 007 → 1 861 | | |

10 000 références, **consultation sur fixture** (liste servie par le navigateur à partir des lignes réelles du palier
1 000 ; serveur exclu) : file 43 ms, recherche 46 ms, filtre 54 ms, dernière page 39 ms ; 60,7 Ko par page de 50.
Aucun temps serveur à 10 000 n'est revendiqué.

(*) À 1 000, les réponses de la situation arrivent après l'affichage de son squelette : l'attribution des appels entre
les deux premières étapes est imprécise ; seul leur total (538 ms, 7 requêtes) est retenu.

Moteur (calcul des recommandations, hors interface, STK-23 sujet distinct) : 100 réf. 7,4 s / 205 Mio ; 1 000 réf.
61,2 s / 1 102 Mio. À 1 000, niveaux 0 A, 69 B, 931 C : comportement connu du banc (étalonnage hétérogène, STK-22,
`docs/module_05/DIAGNOSTIC_STK22.md`), sans lien avec L05.

Cibles : file < 2 s à 1 000 **tenue** (228 ms) ; fiche < 500 ms **tenue en médiane** (436 ms), **dépassée au p95 de
43 ms** et **à froid de 1,1 s** (première fiche ouverte avant la fin du préchargement des ventes, ~1,9 s à 1 000) ;
mémoire **bornée** (tas oscillant entre 7 et 17 Mio, nœuds stables) ; aucun recalcul pour consulter une référence.
Avant la correction D-M06-59, fiche suivante à 1 000 : médiane 1 927 ms (dont 1,7 s de relecture complète des ventes).
Le reste du temps serveur de la fiche est la lecture des tables d'inventaire (proportionnelle au volume) : piste L06/L10.

## 8. Tests (29/12, worktree `module06-dev`)

- `node --test tests/web/*.test.mjs` : **72/72**.
- `pytest tests/module05 -k "l09 or l10"` : 101 réussis ; `tests/unit/test_m06*.py` + `tests/integration/test_web_api.py` : 51 réussis (dont les 8 tests L05 de `views`).
- `flake8 … --select=E9,F63,F7,F82` : 0.
- Recette L05 : 75/75 ; recettes M05 L09 43/43 et L10 85/86 (§3) ; audit `a11y_m06_l04.mjs --rapide` : 22/22, 0 constat ;
  `run_ui_audit.py --rapide` (jeu CI autonome, avant le commit de clôture) : négatifs 13/13, application 22/22, 0 constat ;
  rejoué par le job CI `ui-a11y` sur le SHA final.
- Suite complète : confiée à la CI (consigne d'économie de ressources).

## 9. Captures

Planche avant / après de 16 vues et démonstration en six captures commentées (file → fiche → simulation → retour à
la référence → décision → produit suivant) : `captures/l05/PLANCHE.md` (liens GitHub directs). Toutes relues.

## 10. Limites

- Fiche : p95 et première fiche à froid au-delà de 500 ms à 1 000 références (§7) ; 10 000 références mesurées en
  consultation seulement (fixture).
- Formulaire de préparation avec des noms de champs techniques (`store_id`…) : lot L08. Texte serveur concaténé
  « Stock actuel inconnu.; … ».
- 14 scénarios prouvés par fixture d'affichage seulement (§5).
- Recette graphique manuelle : **non réalisée** (facultative). Aucun essai avec de vrais utilisateurs ni avec un
  lecteur d'écran (NVDA absent). Aucune conformité WCAG revendiquée.

## 11. Recommandations pour L06

1. Lire les tables d'inventaire d'une référence par un index (ou un cache par empreinte d'inventaire) pour ramener le
   p95 de la fiche sous 500 ms à 1 000 références et préparer 10 000 réelles.
2. Mesurer 10 000 références réelles quand STK-23 le permettra.
3. Traduire le formulaire de préparation (L08) et découper les textes serveur concaténés.
4. Remplacer les fixtures S-04 et S-25 par des cas réels dès qu'un jeu QA les contient.

# M05-L10-BIS — Stabilisation finale et préparation du gel L11 (28/12/2026)

Branche `feature/module-05-inventory-optimization`, PR brouillon #31. Point de départ : `b783bb3` (L10, CI 6/6).
SHA final et CI : description de la PR #31 et §12. **L11 non commencé ; aucune graine finale lue ; rien fusionné ni
déployé ; module 06 non commencé.**

Niveaux de preuve : *testé* (test automatisé exécuté), *mesuré* (banc exécuté, chiffres archivés), *observé*
(recette ou capture examinée), *documenté* (rédigé, non exécuté).

## 1. Synthèse

| Priorité | Résultat | Preuve |
|---|---|---|
| P1 STK-23 performance | amélioré ; équivalence complète ; cible intermédiaire atteinte au second calcul seulement | mesuré, testé — `RAPPORT_PERFORMANCE_STK23.md` |
| P1 STK-22 hétérogénéité | diagnostiqué ; pas un défaut d'implémentation ; aucun seuil changé | mesuré — `DIAGNOSTIC_STK22.md` |
| P2 intrajournalier | présentation détaillée (table, lignes, heure UTC) ; contrat futur spécifié | testé, observé — `CONTRAT_SUIVI_DECISIONS.md` §9-§10 |
| P2 L10-10 mobile | résolu ; contrôle automatique de débordement ; L10-12 (tiroir) trouvé et corrigé | testé, observé — recette 86/86 |
| P2 runner L11 | runner M05 écrit, testé sur résultats fictifs, essai technique sur 50586 ; protocole révisé | testé, mesuré — `PROTOCOLE_L11.md` |
| Défaut trouvé | STK-24 (annulation → « erreur interne ») corrigé | testé, observé |

## 2. Commits

| Commit | Objet |
|---|---|
| `e83ac2e` | perf : modèles de référence, reconstitution par blocs, sélection à un candidat, étalonnage, publication, cache |
| `d49a092` | bancs : diagnostic par étape, équivalence, STK-22 |
| suivants (PR #31) | correctifs STK-24 et empreinte du cache ; présentation fraîcheur / promotions / mobile ; runner L11 ; documents |

Aucune modification de méthode statistique dans les commits d'optimisation (D-M05-101).

## 3. STK-23 — performances et mémoire (mesuré)

À 1 000 références : **91,5 s / 1 873 Mio → 58,8 s / 1 101 Mio** au premier calcul, **39,6 s / 852 Mio** au second
calcul compatible (cache de reconstitution). 100 : 10,4 → 7,6 → 4,2 s ; 500 : 42,6 → 29,7 → 18,4 s. Document publié
identique (0 différence) aux trois paliers, empreinte de décision `475de778b88a6eb0` inchangée. Cible ambitieuse
(≤ 20 s, ≤ 500 Mio) non atteinte ; cible intermédiaire (≤ 40 s, ≤ 900 Mio) atteinte au second calcul seulement.
2 500 non lancé (équivalence impossible : ≈ 4,7 Gio pour la référence), 10 000 refusé. La chaîne de décision
(≈ 26 s) devient le poste dominant, non optimisée (méthode statistique). Détail : `RAPPORT_PERFORMANCE_STK23.md`.

## 4. STK-22 — diagnostic (mesuré)

Groupe « régulier » à 1 000 : 79 séries sous τ − 10 pour une limite de 47,6 ; le contrefactuel à la couverture
observée reste hétérogène ; couverture 0,83 (faible volume) à 0,95 (fort volume). Populations homogènes qualifiées à
100 comme à 1 000 ; volumes λ 2 à 12 : 85 % hétérogènes à 100, 100 % dès 200 ; une minorité de 5 % déclasse
950 séries stables ; l'ajout de 900 références déclasse les 100 premières (3 répliques sur 20) ; compte surdispersé
× 1,43. Qualification : inadéquation du regroupement + limite produit (déclassement collectif) ; aucune méthode
adoptée (D-M05-103). Détail : `DIAGNOSTIC_STK22.md`.

## 5. Information du jour (R-L10-2)

- Le mode « début de journée » reste la référence pour L11 (D-M05-104).
- `known_after_decision.tables` : libellé de la table, nombre de lignes, heure de connaissance la plus récente en
  UTC explicite ; `decision_moment` (`debut_de_journee`, fuseau `UTC`). Aucune heure fabriquée.
- Bandeau : « Ce calcul décide comme au début de la journée … elle sera lue au calcul de la prochaine date de
  décision. Une décision en cours de journée n'est pas encore proposée. » suivi de la liste par table
  (« … la plus récente connue le 24 août 2025, 01:00 — pas encore utilisées »).
- Limite : aucun fuseau déclaré par espace (R-L10-11). Contrat intrajournalier futur spécifié, non implémenté.
- Tests : `test_information_known_after_the_decision_is_explained_per_table` ; recette HTTP 46/46.

## 6. Ergonomie (L10-10 et contrôle visuel)

- Règle CSS : boutons de carte et de fiche repliés sur plusieurs lignes, jamais plus larges que leur carte.
- Nouveau contrôle `componentOverflow()` (recette navigateur) : cartes, fiche, dialogues ; boutons, liens, tableaux,
  graphiques, paragraphes, badges ; zones à défilement horizontal admises. 320, 375, 768, 1 366 px × (simple / clair,
  expert / sombre) × (vue d'ensemble, fiche, suivi), puis données extrêmes (identifiants de 70 caractères sans espace,
  nombres × 1 234 567) à 320 et 375 px.
- Premier passage : 84 OK, **2 KO à 768 px** (tiroir) → **L10-12** : `width: min(920px, 100vw)` plaçait le bord
  gauche du tiroir hors de la fenêtre quand une barre de défilement est visible ; corrigé en `100%`.
- Second passage : **HTTP 46/46, navigateur 86/86**. Captures `bis-320-*`, `bis-375-*` examinées : textes lisibles,
  boutons repliés, identifiants longs coupés dans leur cellule, tableau défilant dans son conteneur, axes du graphique
  en millions sans valeur technique. Sur les captures pleine page, le bas montre la page sous le tiroir fixe (effet de
  la capture, non un défaut).
- La recette rejoue techniquement les données de la graine 50599, déjà consommée : aucune mesure scientifique.
- Preuves : `benchmark/l10bis/recette/` (identifiants masqués).

## 7. Promotions et contrat textuel « stock conseillé »

- Fiche produit : six situations distinctes (`data-promo-status`) — annoncées et connues ; détectées : jamais ;
  utilisées par la prévision : aucune ; signalées seulement ; lues par le modèle ; effet sur la quantité : non évalué.
  Aucune formulation d'optimisation (test `test_promotions_six_situations_are_distinguished_and_never_optimised`).
- **Migration du contrat textuel** : le correctif L10-11 avait rétabli « (ancien libellé « stock conseillé ») » dans
  le motif de surveillance M04 pour faire passer deux assertions. Ce libellé réintroduisait le conseil trompeur
  confiné en L01. Le motif devient « les ventes dépassent le quantile nominal 90 % des ventes sur 7 jours plus souvent
  qu'attendu » ; les assertions sont **renforcées** (texte exact + assertion négative « stock conseillé » absent) dans
  `test_m04_l13_monitoring.py` et `tests/unit/test_tracking.py`, et `test_monitoring_reason_never_shows_the_confined_label`
  contrôle qu'il ne subsiste que dans un commentaire (D-M05-106).

## 8. Défauts

| ID | Gravité | État |
|---|---|---|
| STK-24 | P2 | **résolu** : l'annulation d'un calcul relu du cache finissait en « erreur interne ». Cause : sous Windows, `os.replace` de `job.json` est refusé pendant qu'une requête d'état lit le fichier ; défaut présent en L10, rendu fréquent par le calcul plus rapide. Écriture et lecture de l'état réessayées brièvement (motif de `src/workspace/jobs.py`, M01). Seconde recette : « annulé ». |
| L10-10 | mineur | **résolu** |
| L10-12 | mineur | **résolu** (tiroir à 768 px) |
| L10-13 | P2 (avant livraison) | **résolu** : empreinte de code du cache étendue à tous les modules de prévision, de modèles, de caractéristiques, de données, d'évaluation et utilitaires |
| STK-22, STK-23 | P2 | ouverts, documentés |
| STK-14, 15, 18, 21 | — | ouverts (décision du propriétaire) |

Aucun défaut critique ouvert. Matrice définitive : `REGISTRE_DEFAUTS_STOCK.md` § « Stabilisation L10-BIS ».

## 9. Runner L11 et test de scellement (testé)

`tests/validation/runner_m05_l11.py` (essai / ouverture / unité / analyse) réutilise les unités de L08-B et L09-A
sans les modifier. `tests/module05/test_m05_l11_runner.py` : **27 tests**, résultats fictifs calculés à la main :
10/10 et 9/10 confirment, 8/10 échoue (stabilité) ; limite « seuil − 1 point » incluse ; moyenne sous le seuil ;
pièces (0,90 et revue humaine) ; aucune A sur une graine ; rupture de conservation (référence et comparateur) ;
service conforme mais cycles insuffisants (8 évaluables → données insuffisantes, 9 → confirmé) ; cycles mesurés à
0,84 (négatif) contre 0,85 ; satisfaction non mesurable ; moins bien que le secours (−1,01 / −0,99 point) ; résultat
absent et ordre des règles ; transfert confirmé / rejeté (seuil, veto) / non démontré (règles 4, 5) / chaîne refusée
/ unité absente ; recommandation globale et qualification limitée ; autorisation (variable, date, date future, SHA) ;
preuve de CI (SHA, conclusion, recoupement) ; SHA de gel, arbre modifié, protocole non gelé ; graines interdites ;
deuxième ouverture, reprise au même SHA, configuration modifiée, sceau jamais écrasé ; interruption brutale puis
reprise sans recalcul, incident jamais relancé ; garde-fou de RAM ; sortie d'essai dans le dépôt refusée ;
**scellement M05** (`test_m05_l11_seeds_sealed`) ; seuils identiques à L08-B.

## 10. Essai technique (graine 50586, 30 jours, mesuré)

`runner_m05_l11.py essai`, sortie dans un dossier QA possédé hors dépôt, supprimée ensuite. 7 unités (6 P-SIMPLIFIÉ,
1 P-RÉEL), **0 incident, 73 s** au total ; unités simplifiées 1,7 à 8,5 s, pic 89 à 95 Mio ; unité réelle 35,9 s,
pic 295 Mio ; 16 Ko par unité simplifiée, 27 Ko pour l'unité réelle. Verdicts produits mécaniquement (sans valeur :
une graine, 30 jours) ; jamais comparés, aucun paramètre réglé. La graine 50586 est consommée par cet essai.

## 11. État du gel

Conditions de la mission :

| Condition | État |
|---|---|
| Code testé | oui (tests ciblés §12 ; suite complète par la CI) |
| CI verte | sur le SHA final, voir §12 |
| Protocole cohérent | `PROTOCOLE_L11.md` révisé, aligné sur L08-B §5, L09-A §5, `PLAN_VALIDATION.md` §5 et le runner (`test_rules_are_the_frozen_ones`) |
| Runner testé | oui (27 tests, essai technique) |
| Aucun défaut critique | oui |
| Équivalence démontrée | oui (100, 500, 1 000) |
| Limites STK-22 / STK-23 documentées | oui |
| Aucune modification scientifique non qualifiée | oui |

Le commit final de L10-BIS est **candidat au gel** si sa CI est verte. Ce qui reste au propriétaire : relire et geler
`PROTOCOLE_L11.md` (commit de gel), puis, séparément, autoriser l'ouverture. Cette mission n'autorise pas L11.

Coût de L11 estimé : ≈ 1 h 15 à 2 h séquentielles, 70 processus, pic < 0,5 Gio par processus (2 Gio libres
exigés), < 15 Mo de résultats.

## 12. Validation

Commandes, résultats et SHA : description de la PR #31 (mise à jour à la livraison). Recette graphique manuelle :
non réalisée (facultative) ; contrôle visuel automatisé et captures examinées.

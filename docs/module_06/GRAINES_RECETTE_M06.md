# Graines réservées aux recettes fonctionnelles M06

Réservation : M06-L10-BIS, lot I (01/01/2027), avant tout usage.

## Vérification de disponibilité

- Registres consultés : `CLAUDE.md` (graines scellées et consommées M04 et M05), `docs/module_04/PROTOCOLE_L11.md`,
  `docs/module_05/PLAN_VALIDATION.md`, protocoles L06 à L11-TRANSFERT, `tests/performance/m04_synth.py`,
  `docs/module_06/PLAN_VALIDATION.md` (« aucune graine scientifique n'est consommée par M06 »).
- Recherche dans tout le dépôt (`git grep -nE "\b6060[0-9]|\b6061[0-9]"`) : aucune occurrence comme graine (seulement
  des décimales de résultats, p. ex. 0,6060…). Plage hors des plages M04 (33201, 91001-91005), M05 (50501-50600,
  52001-52020, 95001-95010, 96001-96010, 97001-97010) et M06 (aucune).

## Plage réservée

| Graine | Usage | État |
|---|---|---|
| 60601 | Rejeu fonctionnel de `recette_m05_l10.py` puis `browser_recette_m05_l10.mjs` (assertions M05-L10 pertinentes pour M06) | utilisée en L10-BIS (46/46, 86/86) et rejouée en L11 sur `45c9356` (46/46, 86/86 ; un premier lancement arrêté à la préparation, avant tout contrôle, par le mode de file persistant hérité, déclaré dans `RAPPORT_L11.md`) |
| 60602 | Rejeu unique si 60601 est invalide pour une raison technique (serveur, délai), déclarée dans le rapport | réservée |
| 60603 | Génération des ventes du scénario commercial de démonstration (`tests/e2e/scenario_commercial_m06.py`, lot J) | réservée |
| 60604 | Rejeu fonctionnel de `recette_m05_l09.py` puis `browser_recette_m05_l09.mjs` | réservée |
| 60605 | Génération des ventes, prix et stocks du scénario commercial chiffré (`tests/e2e/scenario_commercial_prix_m06.py`, M06-L11 §3), réservée le 02/01/2027 avant usage | utilisée en L11 (scénario chiffré, contrôle du CA 27/27) |
| 60606-60610 | Non attribuées | libres |

## Règles

- Ces graines ne servent **qu'à** vérifier l'interface et les parcours : jamais à sélectionner un modèle, adopter ou
  rejeter une politique, requalifier M04 ou M05, ni à mesurer une performance scientifique.
- Aucune règle scientifique n'est modifiée pour obtenir un cas A. Si la graine ne produit pas de cas A, l'assertion
  correspondante est déclarée « non exerçable sur cette graine », jamais forcée.
- Surcharge par `HORIZON_M06_RECETTE_SEED` ; toute valeur hors 60601-60610 est refusée
  (`tests/e2e/recette_m05_l09.py`, `recipe_seed`). Sans la variable, les recettes gardent leur graine d'origine
  (50597, 50599), consommées et interdites : elles ne doivent pas être lancées ainsi.

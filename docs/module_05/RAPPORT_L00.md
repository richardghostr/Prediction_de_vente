# M05-L00 — Rapport : audit et architecture du moteur de gestion des stocks

**Autorisation** : message du propriétaire du 27/12/2026, qui autorise M05-L00 **seulement**.

**Base** : la PR documentaire #30 a été vérifiée (un seul fichier, `docs/module_04/RAPPORT_INTEGRATION_MAIN.md`, +21
lignes, CI 6/6 verte), puis fusionnée par commit de fusion. Base de M05 : `main` = `64ca303`.

**Branche** : `feature/module-05-inventory-optimization`, PR brouillon vers `main`.

## 1. Livrables

`AUDIT_EXISTANT.md`, `ARCHITECTURE_CIBLE.md`, `PLAN_IMPLEMENTATION.md`, `PLAN_VALIDATION.md`,
`REGISTRE_DEFAUTS_STOCK.md`, `DECISIONS_ARCHITECTURE.md` (D-M05-01 à 11), ce rapport.

Caractérisation :

- `tests/module05/test_m05_l00_caracterisation.py` (9 tests) ;
- `tests/performance/sonde_m05_l00_couverture.py`, résultat dans `benchmark/m05_l00_couverture.json`.

**Aucun moteur de stock implémenté. Aucun code applicatif modifié.**

## 2. Constats principaux (démontrés)

- Le seul « stock conseillé » est un quantile 90 % des **ventes** sur 7 jours, lu dans une table **commune à toutes
  les séries**. Ce n'est pas une quantité à commander. Il n'existe aucune donnée de stock courant, de commande, de
  délai, de contrainte ni de coût (STK-01).
- L'affirmation « 9 fois sur 10 » :
  - est **mesurée** seulement globalement, sur le test du run, sur des ventes, en excluant les semaines de rupture
    (STK-04) ;
  - par produit, c'est un **texte fixe** présenté comme mesuré (STK-05).
- Sonde (prévision parfaite en moyenne) : 92,1 % des semaines couvertes au global, mais 98,7 % pour les commandes
  rares (stock ≈ 5 × la demande moyenne). Une reprise après Z1 n'est servie qu'à **7,9 % des unités** (STK-02,
  STK-03).
- Conseils « commandez le stock conseillé » sans tenir compte du stock présent (STK-06). La fonction « Compléter votre
  fichier » écrit une prévision moyenne dans une colonne « à commander » (STK-09).
- Conformités à garder :
  - pas de somme de quantiles (testé) ;
  - abstention motivée ;
  - fermetures à zéro ;
  - jour inconnu ≠ fermé ;
  - stock interdit comme variable future ;
  - ruptures censurées.

  Aucune fuite temporelle constatée.

## 3. Tests et contrôles (Windows, Python 3.14, venv unique)

| Commande | Résultat |
|---|---|
| `pytest tests/module05 tests/integration/test_phase2_flow.py tests/module04/test_m04_l09_uncertainty.py` | **37 réussis, 1 ignoré** (abstention non exercée sur ce jeu : comportement prévu), 36 s |
| `python tests/performance/sonde_m05_l00_couverture.py --out …` | 3 s ; résultats ci-dessus |
| `flake8 src tests --select=E9,F63,F7,F82` | 0 |

La suite complète est déléguée à la CI. Le premier passage CI (`42de37e`) a échoué sur le garde-fou M04
`test_final_seeds_unreachable_from_dev_scripts` : la docstring de la sonde citait les graines finales M04 pour dire
qu'elle les excluait. Le garde-fou interdit toute mention de ces graines, même dans un commentaire, et il n'a pas été
modifié : j'ai seulement retiré ces nombres de la sonde.

Vérification après correction : `pytest tests/module03 tests/module04 tests/module05`, **1 565 réussis**, en 17 min 36 s.

## 4. Ressources

Environ 20 minutes de calcul local au total, dont 17 min 36 s pour la vérification des ensembles M03-M05 après l'échec CI :

- sonde : 3 s ;
- tests : environ 70 s en cumulé ;
- aucun entraînement nouveau en dehors de la fixture de test ;
- aucun Docker, aucun nouveau venv, aucune dépendance ;
- aucune donnée privée lue ; aucune expérience M04 relancée ; L15 et les parties finales restent scellées.

## 5. Décisions demandées au propriétaire

1. **Confinement STK-05/06.** Modifier les textes sans toucher au calcul, en premier commit de L01 ou tout de suite
   (`REGISTRE_DEFAUTS_STOCK.md`, section « Confinement »).
2. **« Compléter votre fichier » (STK-09).** Ne plus remplir automatiquement les colonnes nommées « à commander » ou
   « besoin » avant L09 ? Proposition : les remplir seulement avec la mention « prévision de ventes, pas une
   quantité à commander ».
3. **Graines réservées** (D-M05-09) et critères proposés `PLAN_VALIDATION.md` §5, à geler en L08.
4. **Ordre des lots.** Confinement rattaché à L01 ; L06 avant L07.
5. **Données publiques.** Utiliser les données publiques déjà autorisées (Online Retail II, Iowa, parties de
   développement seulement) comme scénarios de développement en L07-L08 ? Elles n'ont **ni stock ni délai** : elles
   ne serviraient qu'aux niveaux B et C.

## 6. Verdict

**GO pour L01** sous réserve de l'arbitrage du point 1. L'audit est complet, les défauts sont démontrés, et
l'architecture et la validation sont définies. L01 n'est **pas** commencé.

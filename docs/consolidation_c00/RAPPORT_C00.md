# Rapport du lot C00 — cohérence transversale et intégrité des décisions

Date : 02/01/2027. Branche `fix/pre-m07-c00-integrite-transversale`, PR brouillon #37 vers `main`, **non fusionnée**.

**Résultat** : TRV-01 à TRV-04 sont corrigés et testés sur données synthétiques. Une réserve : les derniers correctifs
n'ont pas eu de relecture Codex (§7).

## 1. Versions et intégration continue

| Élément | Valeur |
|---|---|
| Base (`main`) | `02f81fd`, CI 6/6 (run 53291014031) |
| SHA du code livré | `9d400f4` (les commits suivants ne modifient que la documentation) |
| CI et GitGuardian de la PR | résultat du dernier SHA dans la description de la PR #37 |

La première exécution de la CI sur la branche (`2162744`) avait **échoué** sur un test historique
(`test_cancel_before_production_save_preserves_previous_model`). Le test avait raison : une protection ajoutée était trop
large. Le code a été corrigé, le test n'a pas été modifié.

## 2. PR #36

Fusionnée dans `main` (`02f81fd`), branche `docs/bilan-m01-m06` conservée, CI verte après la fusion.

## 3. Causes racines

| Id | Cause |
|---|---|
| TRV-01 | L'empreinte d'un jeu ignorait la configuration lue par le calcul. Le recalcul retrouvait donc l'ancien identifiant et resservait l'ancien fichier |
| TRV-02 | Trois règles différentes désignaient le modèle actif ; deux acceptaient un entraînement non publié |
| TRV-03 | La suppression ne retirait pas le rattachement ; une création refusée laissait son dossier ; un identifiant pouvait resservir |
| TRV-04 | La sauvegarde ne copiait qu'une liste fixe et taisait le reste |

## 4. Tests en échec avant correction

| Id | Échecs avant correction | Dont trouvés par la relecture ou la recette |
|---|---|---|
| TRV-01 | 22 | 5 tests ajoutés ensuite, en échec puis corrigés |
| TRV-02 | 14 | idem |
| TRV-03 | 13 | idem |
| TRV-04 | 12 | idem, plus 3 issus de la recette |

Après la première passe de Codex : 13 tests en échec. Après la deuxième : 20. Tous passent aujourd'hui.

## 5. Corrections

Choix et conséquences : [DECISIONS_C00.md](DECISIONS_C00.md). Correspondance défaut, code, test :
[MATRICE_TRV_01_04.md](MATRICE_TRV_01_04.md).

## 6. Tests après correction

| Contrôle | Résultat | SHA |
|---|---|---|
| Tests C00 | 111 réussis | `9d400f4` |
| Tests unitaires et web | 584 réussis, 9 ignorés (système) | `f7591a6` |
| Intégration (hors `phase1` et `phase2`) et quatre fichiers M05 | 236 réussis | `f7591a6` |
| Suites voisines : versions, import guidé, consentement, suppression, `phase1`, `phase2` | 167 réussis, 1 ignoré | avant `f7591a6`, même code sauf la garde d'immutabilité |
| Recette transversale | 24/24 | `9d400f4` |

- **Effet sur une quantité, mesuré** : après fermeture du dimanche, 39 quantités conditionnelles (niveau B) sur 80
  changent dans le jeu de test. Aucun niveau A n'apparaît et aucun n'a été forcé.
- Dans la recette, les 8 références sont de niveau C : la fraîcheur et l'affichage y sont prouvés, pas une quantité.
- Recalcul sans changement : résultat identique. Après restauration : ventes, prévisions, recommandations, décisions,
  calendrier, versions et vues identiques.

## 7. Revue Codex

Trois passes ont abouti (18 constats distincts, tous retenus), deux tentatives ont échoué. **Les correctifs de la dernière passe n'ont pas été
relus par Codex** : sa limite d'usage a été atteinte. Détail : [REVUE_CODEX_C00.md](REVUE_CODEX_C00.md).

## 8. Concurrence et interruption

Testés : entrée modifiée pendant le calcul et juste avant la publication ; écriture interrompue du jeu ou du modèle ;
modèle publié pendant une réponse ; suppression croisée avec une réaffectation, un dépôt ou une publication ; arrêt avant
et après l'audit ; espace créé, supprimé ou transféré pendant une sauvegarde ; sauvegarde et restauration interrompues.

Limite : le verrou de calcul des recommandations est en mémoire. Il protège un seul processus serveur, ce qui correspond
à l'installation actuelle.

## 9. Compatibilité avec les anciens espaces

- Aucune migration, aucun changement de schéma.
- Les recommandations déjà calculées seront annoncées **périmées** : il faudra relancer un calcul.
- Un ancien modèle sans étape reste en service. Une sauvegarde 1.0 reste restaurable.
- Un espace dont le dernier modèle publié est endommagé affichera « modèle illisible » au lieu d'un modèle plus ancien.

## 10. Régressions et défauts découverts en route

- Sauvegarde en ligne impossible sous Windows depuis un autre programme que le serveur, et sans exclusion mutuelle avec
  lui : trouvé par la recette, corrigé.
- Journal permanent des prévisions : il pouvait associer les quantités d'un modèle aux intervalles d'un autre. Corrigé
  pour les nouvelles émissions ; les anciennes n'ont pas été relues.
- Message « relancez la préparation » inaccessible quand le modèle était endommagé : introduit pendant ce lot, corrigé.

## 11. Risques restants

| Risque | Gravité |
|---|---|
| Derniers correctifs non relus par un second intervenant | P2 |
| Orphelins anciens signalés mais non traités (`python -m src.security.orphans`) ; commande non lancée sur les données personnelles | P2 |
| Une sauvegarde partielle contient les bases et vues de toutes les organisations | P2 |
| La sauvegarde à froid ne connaît que les variables de son propre processus | P3 |
| Un suffixe `-2` révèle qu'un nom a déjà servi | P3 |
| L'inventaire de rétention ignore encore un `run.json` illisible (simulation seulement) | P3 |
| La file d'entraînement est copiée avant les espaces : une tâche finie entre-temps peut y paraître en cours | P3 |

## 12. Décision proposée pour C01

**GO conditionnel.** Conditions : CI verte sur le dernier SHA, seconde relecture Codex des commits `2162744..9d400f4`, puis
fusion de la PR #37 décidée par le propriétaire. C01 et M07 ne sont pas commencés.

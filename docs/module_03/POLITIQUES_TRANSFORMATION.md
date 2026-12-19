# Module 03 — Politiques de transformation (L04)

> Public : développeurs et relecteurs d'Horizon. Règles détaillées : [QUALITE_DONNEES.md](QUALITE_DONNEES.md).
> Code : `src/ingestion/quality/policy.py`, `src/workspace/ingest.py`.

## 1. Ce qu'est une politique

`QualityPolicy` (version `POLICY_VERSION = "1.0"`) réunit ce qui a été décidé pour **un** import :

- `decisions` : `{identifiant d'anomalie : option}` ;
- `missing_days` : `unknown` (défaut) ou `zero` ;
- empreintes de la **source** (SHA-256 du fichier), du **mapping** (`MappingSpec`, L03) et des **conventions**
  de lecture (nombres, dates) : `bound_to(source, mapping, conventions)` dit si la politique vaut pour
  exactement ce fichier lu de cette façon ;
- `fingerprint` : empreinte de la politique elle-même.

Elle est publiée dans `data_quality.json` (`policy`) et dans `workspace.json` (`quality_policy`), dans la
même transaction que les données.

## 2. Validation côté serveur

Le client n'envoie que des paires `identifiant → option`. Le serveur :

1. contrôle leur forme (`^règle:[0-9a-f]{10}$`, option en minuscules) ;
2. **recalcule** le rapport sur le fichier déposé ;
3. refuse une décision dont l'identifiant n'est pas dans ce rapport (fichier ou mapping changé), dont
   l'option n'a pas été proposée, ou qui vise un BLOCKER (422 `invalid_quality_decision`) ;
4. refuse toute décision restée inutilisée.

Aucune décision arbitraire renvoyée par le navigateur n'est donc appliquée.

## 3. Défauts

Un défaut n'existe que s'il ne détruit ni n'invente rien. Sinon l'anomalie attend une décision.

| Sujet | Défaut | Autre choix possible | Jamais |
|---|---|---|---|
| Jour absent | `unknown` (statut `unknown`, quantité vide) | `zero` (statut `imputed`, configuration explicite) | zéro implicite |
| Zéro écrit | `explicit_zero` | — | confondu avec un jour absent |
| Lignes négatives parmi des ventes | retours à part (`quantity_returned`), cible brute | `corrections` : ventes nettes | troncature à zéro, seuil de 5 % |
| Fichier net seulement | **décision obligatoire** (`net`) | — | reconstruction des ventes brutes |
| Jour net négatif | `invalid`, quantité vide | — | ramené à zéro |
| Codes qui se ressemblent | gardés distincts | `merge` (sur confirmation) | fusion automatique |
| Doublon technique (même n° de ligne) | compté une fois | `keep` | suppression de ventes identiques sans n° de ligne |
| Annulations, commandes de test (statut) | écartées, tracées | `keep` | « TEST » écarté hors d'une colonne de statut |
| Dates isolées | gardées | `exclude` | suppression d'office |
| Jour de semaine jamais vendu | `unknown` | `closed` | zéro |
| Prix manquant | reporté depuis le **passé** (`carried_forward`), sinon `unknown` | — | prix futur, prix catalogue sur le passé |
| Prix extrême, quantité ronde démesurée | gardés | `unknown` | suppression, winsorisation |
| Valeur extrême statistique | signalée (INFO) | — | suppression, écrêtage |
| Devises mêlées dans une série | prix `unknown` | — | conversion sans taux daté et sourcé |
| Unités mêlées dans une série | refus (BLOCKER) | — | addition |
| Lignes en quarantaine | **décision obligatoire** (`exclude`) | corriger le fichier | import partiel implicite |

## 4. Pas de modification rétroactive

Une politique s'applique à l'import qui la porte. Les données déjà publiées ne sont jamais réécrites :
un ancien espace importé avec `missing_days = zero` garde cette configuration (`ingest` la relit quand
`missing_days` n'est pas fourni) ; l'adaptateur `legacy` lit les anciens imports sans les modifier.

## 5. Mémoire

La mémoire de correspondance (L03) n'apprend qu'après la publication réussie de l'import, donc après
validation de la politique ; un import refusé faute de décision n'apprend rien.

# PROTOCOLE M05-L09-A — Vérification du transfert de H_F0 vers le véritable M04

Statut : **gelé** (versionné avant toute mesure ; le runner refuse de mesurer si ce fichier ou le runner diffèrent
de leur commit). Runner : `tests/performance/transfer_m05_l09.py`. Date : 27/12/2026.

Ce protocole ne rouvre ni la sélection L08-B (52001-52020, consommées) ni aucun jeu final (M04 91001-91005, 33201 ;
M05 95001-95010). Une vérification sur quelques graines de développement **n'est jamais une validation finale**.

## 1. Question

La configuration retenue expérimentalement en L08-B pour le supermarché (H_F0, moteur simplifié) garde-t-elle son
comportement quand la prévision vient de la **véritable chaîne M03 → M04 → M05** (import, version, autorisation
d'entraînement, `run_job`, reconstitution glissante `backcast`, contrat M04 → M05) ?

## 2. Configurations (même environnement, mêmes trajectoires exogènes)

| Code | Décideur | Prévision |
|---|---|---|
| T0 | secours F0 seul (`repli_F0`) | aucune |
| T1 | H_F0, moteur simplifié (`experiment_m05_l08a.make(env, "H_F0")`) | `sim_deciders.dev_forecast` |
| T2 | H_F0, chaîne réelle (`recette_m05_l08a_bis.BisDecider`, révision périodique 7 j, τ 0,90, F0, censure de référence) | M04 : sélection glissante sans futur parmi les candidats sans état déployés (`naive`, `seasonal_naive`, `weekday_mean`) |
| T2[m] | idem T2, candidat **imposé** `m` (diagnostic par modèle) | `naive`, `seasonal_naive`, `weekday_mean`, `ets` ; `lightgbm` et `ensemble` seulement sous cadence de réentraînement **déclarée** de 91 j (D-M05-75) |

T2[m] est un **diagnostic** : le modèle imposé n'est pas le modèle actif du run ; il ne sert à aucune sélection et
aucun T2[m] ne peut être « retenu ». Pour `lightgbm` et `ensemble`, le run M04 de l'espace est entraîné avec ces
modèles déclarés dans sa configuration ; un refus d'entraînement est publié, jamais remplacé.

Paramètres communs : 210 jours simulés, fenêtre d'évaluation à partir du jour 28 (`BURN_IN`), horizon 42,
historique 3 ans importé par M03 (jours de rupture, fermés ou inconnus absents du fichier), unité déclarée.

## 3. Graines et populations

| Usage | Graines (développement, non consommées avant L09) |
|---|---|
| Mise au point du runner (30 jours, sortie hors dépôt, jamais comparée) | 50598 |
| Mesure T0 / T1 / T2 | 50594, 50595, 50596 |
| Diagnostic par modèle T2[m] | 50594 (6 modèles) |
| Recette de bout en bout L09-C (données synthétiques d'interface) | 50597 |
| Réserve, non ouvertes | 50586, 50599 |

Population : entreprise `supermarche` de `m05_sim_companies` (8 séries, révision périodique, multiple 6, minimum 6).
Les autres entreprises ne sont pas remesurées : leurs verdicts L08-B sont conservés et traités par la matrice des
profils (`MATRICE_PROFILS_L09.md`), sans nouvelle campagne.

## 4. Mesures (par configuration et par graine)

Satisfaction des quantités, fréquence et durée de rupture, cycles sans rupture (définition L08-B §6, τ = 0,90, au
moins 20 cycles), stock moyen et maximal, coûts comparables, commandes A positives exécutables (chaîne) et exécutées
(simulateur), décisions sans réponse (C), décisions B et C par motif, délais observés (passation → première
réception), modèles réellement utilisés (sélection par émission), motifs du contrat M04 → M05, décisions plafonnées
par le contrat, temps et pic mémoire du processus. Admissibilité (L08-B §5.1) : conservation, trajectoires exogènes
identiques à T0, contraintes, aucune B/C exécutée comme A, aucune double commande, quantités entières.

Vérifications de chaîne publiées : version de données rattachée au run, modèle sélectionné, refus d'entraînement
sans autorisation, unité, horizons évalués, calendrier (aucun déclaré : inconnu), promotions (aucune déclarée),
prévisions historiques disponibles (origines reconstituées), cadence de réentraînement, repli M04, censure des
ruptures, Z1, contraintes fournisseur.

## 5. Critères (fixés avant mesure)

Comparaisons appariées par graine, en points (0,01).

1. **Admissibilité** : toute violation sur une graine → transfert **rejeté**.
2. **Seuil absolu** : satisfaction T2 ≥ 0,95 sur chaque graine ; sinon **rejeté**.
3. **Veto** : satisfaction T2 − T1 < −2 pts sur une graine → **rejeté**.
4. **Non-régression conjointe face à T1**, sur chaque graine : Δsatisfaction ≥ −0,5 pt, Δfréquence de rupture
   ≤ +0,5 pt, Δdurée de rupture ≤ +0,5 jour.
5. **Activité** : au moins une commande A positive exécutée par graine (une configuration sans A positive n'est pas
   recommandable, L08-B §6).
6. **Cycles** : si une graine compte au moins 20 cycles, part sans rupture ≥ 0,85 ; sinon cycles « données
   insuffisantes » (jamais un succès), noté.

Verdicts possibles :
- **transfert observé en développement** : 1-5 satisfaits sur les 3 graines (6 noté) ;
- **transfert non démontré** : aucun rejet, mais 4 ou 5 non satisfait sur au moins une graine ;
- **transfert rejeté** : règle 1, 2 ou 3.

Face à T0 (valeur ajoutée face au secours seul) : publiée, sans règle de choix. Le taux de A ne sert jamais à choisir.

Distinctions obligatoires dans le rapport : compatibilité technique, faisabilité, transfert observé en
développement, validation scientifique indépendante (**non réalisée**), adoption commerciale (**non autorisée**).

## 6. Conséquence pour l'interface (L09-B/C)

- Transfert observé : les propositions A du supermarché sont présentées comme « proposition calculée, qualification
  expérimentale (développement) », jamais comme recommandation commerciale.
- Transfert non démontré ou rejeté : l'interface fonctionne en **diagnostic et simulation** ; aucune proposition
  n'est présentée comme recommandation opérationnelle.

Dans tous les cas, les autres profils gardent leurs verdicts L08-B.

## 7. Arrêt, reprise, budget

- Une unité = une graine × une liste de configurations, dans un processus séparé ; résultats jamais écrasés ;
  reprise = unités déjà présentes sautées.
- Aucun changement de code ou de seuil après lecture des résultats ; aucune graine supplémentaire.
- Incident (exception, mémoire) : consigné tel quel dans le journal, sans relance silencieuse.
- Budget : environ 30 minutes de calcul local pour L09-A. Garde-fou mémoire `experiment_m05_l07.ram_guard`.

## 8. Résultats

Publiés dans `benchmark/l09/transfert/` (commit `8821efd`, protocole et runner gelés en `eb53ffc`) et
`RAPPORT_L09.md` §2-§3. Ajouté après mesure, sans changer aucune règle ci-dessus.

**Verdict : transfert observé en développement** (règles 1 à 6 satisfaites sur 50594, 50595 et 50596 ; aucun rejet).

| Graine | Satisfaction T0 / T1 / T2 | Δ T2 − T1 | Rupture T1 → T2 | A positives exécutées T1 / T2 | Cycles T2 (part sans rupture) |
|---|---|---|---|---|---|
| 50594 | 1,000 / 0,9986 / 0,9988 | +0,02 pt | 0,50 % → 0,58 % | 83 / 90 | 69 (0,928) |
| 50595 | 1,000 / 0,9991 / 0,9989 | −0,02 pt | 0,41 % → 0,58 % | 56 / 82 | 60 (0,917) |
| 50596 | 1,000 / 0,9986 / 0,9980 | −0,07 pt | 0,50 % → 0,50 % | 93 / 100 | 78 (0,936) |

Face à T0 (secours seul) : satisfaction −0,11 à −0,20 pt, stock moyen −23 à −29 % (publié, sans règle de choix).
Portée : développement, 3 graines, supermarché seulement ; validation scientifique indépendante **non réalisée** ;
adoption commerciale **non autorisée**. Graines 50594-50596 consommées.


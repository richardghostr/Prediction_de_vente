# M06-L08-A E — cas M04 réels : scénarios fixés avant exécution (01/01/2027)

Ce document est commité **avant** toute lecture des résultats. Il ne sera pas modifié après exécution ; les
résultats vont dans `RAPPORT_L08.md` §2.

**Règle : aucun entraînement supplémentaire.** Les trois cas sont lus sur les runs qui existent déjà sur l'instance
QA isolée. Aucun réglage M04 n'est modifié, et aucun jeu n'est construit pour provoquer un résultat.

- R1 : `recette-l07-promotions-et-replis` (entraîné en L07, graine 6407).
- R2 : `recette-l08-transversale-t3` (entraîné pendant la recette transversale L08, démonstration de 200 jours).
- R3 : `recette-l08-mille-references` (entraîné pour la mesure L08-A F, 1 000 références, graine 6408).

| Cas | Question | Lecture (API existantes, lecture seule) | Critère « observé » | Sinon |
|---|---|---|---|---|
| E1 | Un modèle **en service** lit-il réellement les promotions, et l'interface le dit-elle ? | `GET …/forecasts/overview` et `GET …/explain` : modèle actif, capacité de lecture du plan, promotions apprenables | le modèle actif lit le plan ET les promotions sont apprenables ET l'interface affiche « prises en compte » | « non observé » : l'interface doit alors dire « non prises en compte » ou « aucun effet appris » (UX-62) |
| E2 | Une **abstention réelle** (série retirée et signalée) est-elle affichée comme une abstention, jamais comme un 0 ? | `abstained` de la vue d'ensemble ; tableau `GET …/forecasts` | au moins une série en abstention, absente des totaux et signalée | « non observé » sur ces runs ; le contrat reste couvert par les tests L07 (fixture) |
| E3 | Un **intervalle d'agrégat** est-il publié étalonné directement, et jamais recomposé pour un magasin ? | `charts.*.forecast` (bornes) à l'échelle de l'entreprise, puis avec `store=` | bornes présentes pour l'entreprise ; bornes nulles avec motif pour un magasin | bornes absentes : « non publié » est alors affiché, jamais une fourchette inventée |

Aucun de ces cas ne vaut validation scientifique : ils vérifient que l'interface rapporte fidèlement ce que M04
publie.

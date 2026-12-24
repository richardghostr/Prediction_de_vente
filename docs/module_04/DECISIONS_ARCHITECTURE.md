# Module 04 — Décisions d'architecture

Numérotation D-M04-xx. Statut : **proposée** (L00, à valider par le propriétaire), **validée**, **remplacée**.

| Id | Décision | Raison | Statut |
|---|---|---|---|
| D-M04-01 | Trois jeux synthétiques séparés : **développement** (graine `DEV_SEED = 20261224`, réglages libres), **validation de lot** (origines internes au développement), **évaluation finale** (graines `FINAL_SEEDS` 91001-91005, scellées jusqu'à L11, jamais lues par un script de réglage ; contrôle automatique `test_final_seeds_sealed`). | ML-01 : le test historique a servi à régler le moteur. | proposée |
| D-M04-02 | Les performances « test » antérieures à M04 sont requalifiées « développement ». Aucune n'est citée comme estimation indépendante. | ML-01 | proposée |
| D-M04-03 | Critères de publication (`PLAN_VALIDATION.md` §4) fixés **avant** toute évaluation finale ; modifiables seulement par décision datée, jamais après lecture du jeu final. | Éviter l'ajustement a posteriori. | proposée |
| D-M04-04 | Le scénario d'information est explicite : chaque variable a un statut `connue d'avance` / `planifiée` / `reportée` / `inconnue`. Sans plan saisi, la sélection et les métriques publiées utilisent le scénario sans plan (promotion 0, dernier prix). | ML-02 | proposée |
| D-M04-05 | Un horizon n'est proposé à l'utilisateur que s'il a été mesuré sur le jeu de développement pour l'espace concerné ; sinon il est affiché « non évalué ». Horizons cibles : 7, 14, 28 ; 90 seulement si mesurable (historique suffisant). | ML-04 | proposée |
| D-M04-06 | Pas de nouveau modèle sans gain mesuré sur un profil et coût acceptable ; le plus simple gagne à précision équivalente. | Consigne « pas d'empilement ». | proposée |
| D-M04-07 | Calibration des intervalles sur un bloc distinct de celui de la sélection ; couverture publiée par niveau. | ML-06 | proposée |
| D-M04-08 | Série sans historique : repli déclaré (moyenne de profil ou de niveau supérieur), jamais un 0 silencieux ; la source du repli est publiée. | ML-05 | proposée |
| D-M04-09 | Migration `eval_set` uniquement par test différentiel (mêmes itérations retenues, prévisions identiques à 1e-9 près sur graine fixe). | ML-07 | proposée |
| D-M04-10 | Cible par défaut = ventes observées brutes, ruptures censurées ; ventes nettes et demande reconstruite = options mesurées en L01, affichées comme telles. | ML-08 ; utilisateurs non data scientists. | proposée |
| D-M04-11 | Réapprovisionnement hors périmètre (M05). M04 livre des quantiles calibrés utilisables par M05. | Consigne. | validée (consigne) |
| D-M04-12 | Ressources : un job lourd à la fois, contrôle de RAM avant chaque processus (seuil 1 Gio, > 3 × le pic mesuré de 317 Mio), « non mesuré » plutôt que forcer ; validation complète déléguée à la CI. | Machine 16 Go, souvent < 2 Go libres. | validée (consigne) |

# Démonstration autonome — scénario « Groupe Horizon Distribution » (M06-L10-BIS)

Pour montrer Horizon sans l'équipe de développement, sur des **données synthétiques**. Organisation, personnes,
magasins et marques sont fictifs. Rien n'est tiré d'une entreprise réelle. Aucune donnée personnelle.

## 1. Préparer (poste de test, jamais l'installation du propriétaire)

1. Dossier QA neuf hors du dépôt, avec le marqueur `.horizon-owner.json`
   (`{"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}`).
2. Serveur isolé (autre port que 8000) avec `WORKSPACES_DIR` et `HORIZON_SECURITY_DB` dans ce dossier,
   `HORIZON_ENV=development`, `HORIZON_TODAY=2025-08-23`, plus le worker de la file (`python -m src.workspace.queue_worker`).
   Mêmes variables que `HorizonCommon.ps1` ; voir `CLAUDE.md`, « Ne pas lancer horizon-start.bat si une instance tourne ».
3. Préparation (≈ 1 minute) :
   `HORIZON_PERSISTENT_QUEUE=0 HORIZON_ENFORCE_TRAINING_CONTEXT=0 python -X utf8 tests/e2e/scenario_commercial_m06.py <port> <dossier>/creds_commercial.json <dossier>/scenario.json`
   Le script crée l'organisation, deux comptes fictifs (direction = administrateur, magasin = lecteur ; mots de passe
   aléatoires écrits dans le fichier de comptes, hors du dépôt), importe les ventes, entraîne, publie les
   référentiels, déclare les données de stock et lance le calcul des recommandations. Il reprend là où il s'est
   arrêté s'il est relancé.

## 2. Parcours de 10 minutes

| Étape | Écran | Ce qu'on montre | Ce qu'on ne dit pas |
|---|---|---|---|
| 1 | Synthèse (Réseau alimentaire) | ventes prévues de la semaine en pièces et en kg, séparées ; stocks à vérifier ; priorités | le chiffre d'affaires : aucun prix importé, il est « non estimé » |
| 2 | Prévisions → une fiche | prévision d'une référence, fiabilité mesurée, « une quantité prévue n'est pas une quantité à commander » | qu'une prévision est une commande |
| 3 | Analyses → Par classification | ventes observées par famille, deux périodes comparées, « sans cause établie » | une cause aux hausses et baisses |
| 4 | Situation des stocks → Produits à suivre | file de travail du jour, une situation par ligne, « +N » pour les autres alertes | qu'Horizon passe les commandes : il n'en passe aucune |
| 5 | Fiche de stock | état de la décision en tête, quantité proposée, risque, projection | qu'un niveau A garantit un résultat |
| 6 | Référentiel produits | univers, rayons, familles, marques ; historique des versions | — |
| 7 | Commerce en ligne | second espace : ventes seules, stocks non déclarés, l'application dit ce qui manque | — |
| 8 | Compte lecteur | mêmes écrans en consultation seule, aucune action d'écriture | — |

Les niveaux A/B/C et les quantités sont ceux calculés par le moteur M05 sur ces données ; ils ne sont ni choisis ni
retouchés. La qualification des recommandations reste celle de M05 (expérimentale, supermarché seulement).

## 3. Après la démonstration

Arrêter le serveur et le worker par leur PID ; supprimer le dossier QA avec `horizon-clean.bat` (preuve
d'appartenance par le marqueur). Galerie de référence : `revue_l10_bis/index.html` (section « Scénario commercial »).

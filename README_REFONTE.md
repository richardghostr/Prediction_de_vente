# Horizon — Plan directeur de refonte

Baseline v1 — 15 décembre 2026. Reconstruction détaillée des orientations initiales, non transcription verbatim. Ce document décrit des objectifs, pas des fonctionnalités toutes réalisées. Branche de travail : refactor/horizon-security. Conserver README.md comme documentation d'utilisation.

## 1. Vision et périmètre
Transformer Prediction_de_vente en plateforme professionnelle de Demand Planning et Inventory Intelligence. Une entreprise importe ses historiques, contrôle leur qualité, entraîne un moteur adapté à ses données, obtient des prévisions et, si les informations nécessaires existent, des recommandations de réapprovisionnement explicables. Ne jamais promettre une précision universelle ni inventer les stocks manquants.
Publics : analystes, responsables commerciaux, supply chain, administrateurs. Parcours : créer espace → importer → mapper → valider → entraîner → évaluer → publier → prévoir → planifier → suivre les erreurs réelles.
Conserver les fondations utiles du moteur Python, FastAPI et stockage existants jusqu'à justification d'une migration. Toute suppression doit être motivée et testée.

## 2. Baseline technique et audit
Inventorier chaque fichier, dépendance, route, modèle, format de données et flux UI. Cartographier src/data, features, models, evaluation, inference, workspace, serve, web, configs, tests et docs. Reproduire les métriques et tests sur un environnement verrouillé. Distinguer données synthétiques, données réelles et résultats non reproduits. Documenter les anomalies avec fichier/ligne, preuve, impact, priorité, correction et test.
Risques identifiés : stockage local sans véritable autorisation tenant, concurrence des tâches, ingestion volumineuse, calibration limitée, sélection globale des modèles, test historique déjà consulté, prévisions longues insuffisamment évaluées, planification stock simplifiée. Les constats doivent être revalidés sur le code courant.

## 3. P0 — Sécurité, intégrité et socle logiciel
- Authentification réelle, sessions sécurisées, RBAC et autorisation objet sur chaque espace, import, run, modèle, export et tâche. Le Basic Auth opérateur provisoire ne constitue pas une isolation multi-tenant.
- HTTPS, secrets hors Git, rotation, protections CSRF selon mécanisme d'authentification, limites de débit, validation stricte, messages d'erreur sans secrets.
- Limiter les uploads au niveau transport et application, contrôler tailles décompressées, nombre de fichiers, chemins, archives, mémoire et espace disque; nettoyage transactionnel des temporaires. Ne jamais désérialiser de pickle non fiable.
- Écritures atomiques, verrouillage des mutations, sauvegardes et restauration testées, politique de rétention, suppression contrôlée et journal d'audit.
- Architecture modulaire : contrats explicites, services métier séparés du transport HTTP, configuration typée, logs structurés, exceptions métier, dépendances minimales.
- CI : lint, types si pertinents, tests unitaires/intégration, analyse de dépendances, build Docker reproductible; pas de fusion si régression critique.

## 4. P0/P1 — Entraînement asynchrone et concurrence
Objectif : soumettre sans bloquer HTTP, une tâche active par espace, capacité globale bornée, persistance et reprise sûre.
États : queued, claimed, running, done, failed, cancelled; distinguer interruption et annulation. Réservation atomique FIFO, identifiant stable de bout en bout, jeton interne, heartbeat, PID et identité de processus, supervision des sorties, récupération sans double exécution. Ne créer les processus que pour les places disponibles.
SQLite local est une étape, pas un ordonnanceur distribué. Évaluer PostgreSQL/queue externe si plusieurs hôtes. Protéger suppression, réimport, modification de configuration et publication contre les courses. Annulation coopérative puis arrêt contrôlé; aucune publication partielle. Quotas CPU/RAM/disque, threads BLAS/GBM, taille de file, timeout et politique de reprise. API/UI : progression, logs bornés, erreurs utiles, annulation et supervision. Docker : services API/worker séparés, volume commun, arrêt propre, healthchecks.
Validation : concurrence réelle, saturation, FIFO de réservation, crash avant/après spawn, crash dispatcher, restart, annulation, isolation, migration, Windows/Linux, charge et tests existants. Voir docs/REFONTE_MODULE_ENTRAINEMENT.md pour état évolutif.

## 5. P1 — Data Engineering et ingestion adaptative
Contrat canonique : date, identifiant produit, magasin/entité, quantité; prix, CA, promotion, stock, commandes et calendrier facultatifs avec unités et provenance. Ne pas confondre quantité et chiffre d'affaires. Mapping multilingue assisté avec confirmation humaine et mémoire par entreprise; scores heuristiques non présentés comme probabilités.
CSV/Excel/ZIP, encodages, séparateurs, dates locales, schémas larges/longs, jointures contrôlées, doublons et chevauchements, granularité, retours, valeurs aberrantes, trous temporels, ruptures censurant la demande. Pas de suppression silencieuse. Rapport qualité avant entraînement, traçabilité des transformations, empreintes et version des données. Import streaming/chunking et mesure mémoire. Refuser les formats ou historiques insuffisants avec explication; ne pas fabriquer les observations.
Séparer données brutes immuables, données normalisées, features et artefacts. Versionner le schéma et tester migrations. Jeux de tests multi-entreprises et cas limites.

## 6. P1 — Data Science, prévision et validation
Définir cible, granularité, horizon, fréquence, contraintes métier et disponibilité ex ante des covariables. Profiler séries régulières, saisonnières, intermittentes, rares, nouvelles; traiter cold start et demande censurée. Baselines naïve, saisonnière, moyenne jour de semaine; ETS, Croston/SBA/TSB selon pertinence, LightGBM/XGBoost globaux ou locaux, ensembles seulement si validation justifie. Deep learning non obligatoire; mesurer coût/bénéfice.
Découpage chronologique strict train/validation/test, rolling-origin, transformations ajustées uniquement sur train, lags et rolling décalés, aucun futur réel dans features. Tuning et sélection uniquement validation; test indépendant gelé; nouveau holdout si ancien test a influencé les choix. Refit final selon protocole documenté. Comparer à baseline, privilégier simplicité et robustesse; sélectionner par profil seulement si échantillons suffisants.
Mesures MAE, RMSE, WAPE avec dénominateur explicite, MASE, biais, sMAPE si utile; par horizon, série, volume, profil, agrégation et période. Ne pas masquer les échecs par une moyenne globale. Quantifier couverture, pinball loss, intervalles, calibration par horizon et profil, abstention si données insuffisantes; vérifier cohérence hiérarchique et non-négativité. Horizons 7/14/28/90 à évaluer séparément, ne pas extrapoler une performance mesurée à 7 jours.
Explicabilité : importance, diagnostics d'erreurs, facteurs disponibles, limites non causales. Scénarios promotions/prix seulement avec hypothèses explicites et données appropriées. Benchmark sur jeux réels autorisés et synthétiques séparés. Critères de publication : comparaison baseline, qualité, stabilité, reproductibilité, seuils métier documentés; possibilité de ne pas publier.

## 7. P1 — Inventory Intelligence
Distinguer demande prévue, ventes observées et stock disponible. Entrées : stock actuel, commandes ouvertes, lead time et variabilité, service cible, MOQ, lots, capacité, coûts de possession/rupture, péremption si applicable.
Calculer demande pendant lead time, stock de sécurité, point de commande, position de stock, quantité proposée, couverture, risques rupture/surstock. Quantiles calibrés et hypothèses explicites; ne pas présenter q90 sur 7 jours comme optimisation universelle. Simuler politiques (s,Q), (R,S) ou base-stock selon contexte; mesurer taux de service, fill rate, coûts, immobilisation, ruptures sur historique. Respecter contraintes et arrondis. Si données manquantes, afficher recommandation conditionnelle ou indisponible. Validation humaine, export, historique des décisions; aucune commande automatique sans autorisation.

## 8. P1 — Produit et UX/UI
Quatre univers cohérents : Business Intelligence (KPI, tendances, filtres, drilldown); Demand Intelligence (prévisions, intervalles, comparaison modèles, diagnostics); Inventory Intelligence (alertes, priorités, scénarios, recommandations); Data & AI Studio (imports, mapping, qualité, entraînements, runs, configuration).
Design system cohérent, navigation claire, responsive, accessibilité clavier/contraste, états chargement/vide/erreur, formats locaux, unités, infobulles, exports, pagination/virtualisation. Aucun graphique ou bouton fictif. Préserver les parcours existants et les contrats API ou migrer explicitement. React/TypeScript/Vite/Tailwind/shadcn/ECharts/TanStack Query sont des options à justifier, pas une obligation de réécriture. S'inspirer des principes de RELEX, Inventory Planner, Anaplan et Power BI sans copier leurs interfaces. Tester les parcours réels avec Playwright ou équivalent.

## 9. P2 — MLOps, exploitation et évolutivité
Registre versionné : données/config/code/dépendances, métriques, artefacts, statut de publication et rollback. Publication atomique; modèle précédent utilisable si entraînement échoue. Historiser les prévisions effectivement émises avec date d'émission et horizon; distinguer replays rétrospectifs. Monitoring dérive données/performance, qualité, latence, ressources, erreurs et alertes; réentraînement selon politique mesurée, pas automatique sans garde-fous.
Évaluer PostgreSQL pour métadonnées et stockage objet pour artefacts; migration testée, sauvegardes, rollback, isolation. API versionnée, OpenAPI, pagination, idempotence, connecteurs ERP/CSV planifiés. Assistant IA facultatif, réponses ancrées dans données autorisées, pas d'invention ni d'action irréversible autonome.
Déploiement Docker reproductible, environnement dev/staging/prod, secrets, healthchecks, logs, observabilité, CI/CD et procédures incident. Kubernetes seulement si besoin démontré.

## 10. Séquencement et critères de sortie
A. Audit reproductible et inventaire : rapport, baseline tests/métriques, risques.
B. Sécurité/intégrité et concurrence : tests de courses, crash, auth, restauration; aucun P0 non traité avant exposition publique.
C. Ingestion et qualité : contrats, jeux multi-sources, rapports et limites mémoire.
D. Moteur ML : benchmark indépendant, absence de fuite, calibration, abstention, registre.
E. Stocks : simulations, contraintes et recommandations justifiées.
F. UX : parcours complets, accessibilité, tests E2E et performances.
G. Industrialisation : déploiement, supervision, sauvegarde, rollback, documentation.
Les phases peuvent se chevaucher seulement si les dépendances sont maîtrisées. Ne pas changer de module tant que son périmètre de finalisation n'est pas validé.

## 11. Gouvernance et définition de terminé
Pour chaque chantier : objectif, fichiers, décisions/alternatives, tests avant/après, commandes et résultats réels, risques restants, critères d'acceptation. Commits cohérents sur branche dédiée; PR revue avant fusion; aucune donnée client ni secret dans Git. Ne pas annoncer de test passé sans exécution. Pas de métrique inventée. Documenter les limites et blockers. La baseline évolue par décisions explicites, non par effacement de l'historique.

## 12. Consolidation finale du module 01 — 15 décembre 2026

La consolidation du cycle d'entraînement a corrigé la fin de vie du worker après annulation, aligné les services Compose sur un artefact commun et un mode persistant cohérent, ajouté une vérification de compatibilité runtime/protocole dans la readiness et renforcé la validation de configuration. Les chemins workspace existants et la base SQLite restent préservés; aucun entraînement réel ni migration de données propriétaire n'a été déclenché par cette intervention.

- **Tests automatisés exécutés ici :** suite complète Linux/Python 3.13.17 — 270 réussis, 0 échoué, 18 avertissements, en 166,50 s. `compileall`, `git diff --check` et `bash -n tests/validate-training-docker.sh` passent.
- **Recette manuelle propriétaire :** les neuf scénarios et le complément après annulation sont rapportés validés avant cette consolidation; ils n'ont pas été présentés comme réexécutés par l'agent.
- **Limite d'environnement :** Docker CLI présent mais plugin Compose v2 absent et daemon inaccessible; PowerShell/Windows absent. Les scripts de recette sont fournis, mais Compose runtime et la recette Windows restent à exécuter sur la machine cible.
- **État au 15 décembre 2026 :** le module 01 satisfait ses critères de clôture fonctionnelle : suite Linux locale **276 réussis, 1 ignoré, 18 avertissements**; le test `test_project_dotenv_file_does_not_enable_persistent_queue` vérifie qu'un `.env` temporaire ne modifie pas l'environnement d'un lancement direct. Les workflows GitHub Actions push et pull request de `095d993` passent sur Linux et Windows, dont **11 tests Windows réussis** avec l'environnement initial persistant. Les déploiements Git automatiques Vercel sont désactivés et aucun nouveau déploiement n'a suivi les pushs de code. Réserves : Docker Compose v2/runtime n'a pas pu être vérifié dans ce sandbox et le contrôle externe GitGuardian de la PR reste en échec (déjà présent avant cette intervention); les jobs GitHub Actions Linux/Windows, eux, sont verts. Les avertissements et détails sont consignés dans [`docs/REFONTE_MODULE_ENTRAINEMENT.md`](docs/REFONTE_MODULE_ENTRAINEMENT.md) et [`docs/CI_CD.md`](docs/CI_CD.md).

## 13. Séquence des modules conservée

1. Entraînement et concurrence.
2. Sécurité, authentification et isolation multi-tenant.
3. Data Engineering et ingestion adaptative.
4. Data Science et Machine Learning.
5. Inventory Intelligence.
6. UX/UI.
7. MLOps et industrialisation.

## 14. Avancement du module 02 — snapshot historique du 15 décembre 2026 (remplacé par §15)

Le module 02 est en cours de consolidation sur `refactor/horizon-security`. L'import lourd est maintenant dirigé vers un processus enfant avec une limite mémoire imposée par le système (Linux `RLIMIT_AS`, Windows Job Object), un délai maximal et un verrou de capacité mono-hôte; Compose borne également CPU/RAM du service API. La CSP est désormais contraignante pour les scripts et ressources, après déplacement du bootstrap de thème vers un fichier local; les styles inline demeurent autorisés pour les gabarits existants et ECharts. Les nouvelles garanties et leurs limites doivent être confirmées par la suite de tests et le navigateur avant de clore SEC-06/SEC-07. Docker runtime, Windows natif, restauration complète, migration historique sur copie, GitGuardian et la matrice exhaustive restent à vérifier; l'exposition publique reste déconseillée et le module 03 n'a pas commencé.

## 15. Consolidation sécurité du module 02 — 16 décembre 2026

Cette section est l'état courant; le §14 reste un instantané historique du 15 décembre. Le lanceur Windows n'utilise pas d'attributs privés de `subprocess.Popen` : le worker est créé suspendu, affecté au Job Object à la création, puis repris après installation des limites. Les tests d'intégration produisent de vrais imports synthétiques CSV, XLSX et ZIP; GitHub Actions est configuré pour les exécuter sur Windows natif en Python 3.11 et 3.14. Le Job Object limite la mémoire engagée du processus/job, Linux `RLIMIT_AS` limite l'espace d'adressage virtuel; aucun des deux ne mesure le RSS global.

La QA navigateur authentifiée a couvert les graphiques du tableau de bord, la navigation entre workspaces, l'import multi-format, les formulaires d'organisation et de membres, l'entraînement synthétique et son annulation, les prévisions/exports, la déconnexion et la vue mobile 390×844. Les consoles contrôlées n'ont remonté ni erreur ni violation CSP; la CSP reste en application et n'a pas été relâchée. Les identifiants et données étaient synthétiques.

La restauration complète sur copie synthétique rapportée par le test automatisé est distincte d'une restauration réelle dans Docker, qui reste à valider sur l'hôte du propriétaire. Aucun workspace réel n'a été migré; aucune migration `--apply`, fusion dans `main`, fermeture de la PR #16 ou activité du module 03 n'a eu lieu. **SEC-06 et SEC-07 restent P1 ouverts** tant que les validations Docker/stockage et l'examen complet de la politique CSP dans l'environnement cible ne sont pas terminés. Voir `docs/security/SECURITY_TEST_REPORT.md` pour les commandes, résultats et limites.

### 16. Correctif de recette — 16 décembre 2026

La recette PowerShell traite le label OCI ponctué en JSON, le stockage vide/inaccessible et les erreurs de finalisation sans masquer l'échec primaire. Son mode `-SelfTest` est conçu pour tourner sous Windows PowerShell 5.1 et PowerShell 7 sans daemon Docker. Le worker Windows conserve le Job Object et les plafonds inchangés; son `stderr` est lu avec un plafond de 16 Kio puis résumé sans texte brut. La raison du code 101 reste ouverte jusqu'aux nouvelles exécutions natives CI. La suite Linux/Python 3.13 a passé 334 tests, ignoré 5 tests Windows, et émis 18 avertissements; cette preuve ne clôt pas la validation Windows/Docker. Le rapport technique détaillé et les commandes propriétaire sont dans `docs/RAPPORT_VALIDATION_MODULE_02.md`. SEC-06/SEC-07 restent ouverts; GitGuardian n'a pas été désactivé.

### Addendum — clôture du module 05 (28/12/2026)

Module 05 (Inventory Intelligence) **clos sous conditions, en développement local** : fonctions livrées et testées
(contrat d'inventaire, projection, éligibilité A/B/C, politiques, contraintes, simulateur, recommandations, rubrique
Stocks, journal des décisions). Validation scientifique : L11 non concluante, L11-BIS close à titre exceptionnel,
L11-TRANSFERT « transfert non démontré » ; aucune validation commerciale ni réelle, aucune recommandation globale.
Références : `docs/module_05/RAPPORT_CLOTURE_MODULE_05.md`, `SYNTHESE_VALIDATION.md`, `MATRICE_CLOTURE_STK.md`,
`REGISTRE_RISQUES.md`, `PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md`, `TRANSMISSION_MODULE_06.md`. Le module 06
(UX/UI, §8 et §10 F) n'est pas commencé.

### Addendum — clôture et intégration du module 06 (02/01/2027)

Module 06 (UX/UI) **clos sous conditions et intégré dans `main`, pour le développement local** (PR #32, fusion
`fc2ec51`, CI 6/6). Le module 05 est aussi dans `main` (PR #31, fusion `e77fe93`). Réserves : aucun utilisateur ni
lecteur d'écran réel, UX-59 reporté, UX-101 et UX-117 acceptés, SEC-06 et SEC-07 ouverts. Références :
`docs/module_06/RAPPORT_CLOTURE_MODULE_06.md` et l'audit `docs/audit_transversal/BILAN_MODULES_01_06.md`. Le module 07
(§9 et §10 G) n'est pas commencé.

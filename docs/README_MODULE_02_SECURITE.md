# Horizon — Module 02 : sécurité et isolation multi-tenant

> **État courant consolidé — 19 décembre 2026.** Ce document est conservé comme historique ; ses constats décrivent l'état à sa date. L'état courant de chaque réserve (module 02 compris : image Docker non root `USER 1000:1000`, MODEL-CONFIG résolu par ING-06, PR #16 et #19 fusionnées) est tenu dans [RAPPORT_CONSOLIDATION_MODULES_01_02_03.md](../docs/RAPPORT_CONSOLIDATION_MODULES_01_02_03.md).

Baseline de mission rédigée avant l'implémentation du module 02, 15 décembre 2026. Les constats décrivent l'état initial à cette date, pas le code courant. À lire avec README_REFONTE.md et docs/REFONTE_MODULE_ENTRAINEMENT.md; l'état intermédiaire et les risques résiduels sont consignés dans `docs/security/` et dans l'addendum de ce document.

## 1. Contexte et limites
Le module 01 est fonctionnellement clôturé sur la baseline fa45a25 : 276 tests réussis, 1 ignoré, 18 avertissements sous Linux selon le rapport de clôture; CI Linux/Windows verte sur 095d993 selon README_REFONTE.md; recette Windows native du propriétaire : 11 réussis, 68 avertissements, 40,81 s, code 0 après initialisation explicite du mode historique. Le script final isole désormais l'environnement du processus enfant. File SQLite persistante mono-hôte, schéma 5, protocole worker 3. Docker runtime sur la dernière révision et crash brutal pendant publication restent à confirmer. Préserver les verrous, empreintes, états, publication et compatibilité du module 01.
Politique CI/CD : conserver les tests push/PR Linux et Windows; aucun déploiement Vercel n'est autorisé dans cette mission. PR #16 ouverte, non fusionnée. GitGuardian Security Checks reste en échec et l'alerte exacte n'est pas accessible ici; aucune classification de faux positif n'est retenue. Le propriétaire doit l'examiner dans GitGuardian, sans désactiver le contrôle ni réécrire l'historique.
Objectif du module 02 : empêcher accès, modification et fuite de données entre entreprises, sécuriser identité, sessions, API, fichiers et opérations. Ne pas refondre les algorithmes, stocks, ingestion métier, UX générale ou ordonnanceur hors adaptations nécessaires.

## 2. Baseline constatée
- src/serve/access.py : Basic Auth opérateur facultatif, identifiants globaux via environnement, aucun compte individuel ni autorisation tenant. Sans mot de passe, middleware laisse passer. Contrôle Sec-Fetch-Site partiel, pas une protection CSRF complète.
- src/serve/api.py : routes globales /health, /model-info, /metrics, /predict et cache de modèle global; vérifier leur périmètre et empêcher toute exposition de données privées.
- src/serve/web.py : routes /api/spaces et /api/spaces/{space}/... (upload, assemble, import, quality, exclusions, unreliable, train, job, cancel, dashboard, forecasts, CSV, series, simulate, performance, tracking, plan, fill/download). Les gardes d'entraînement ne sont pas des autorisations utilisateur.
- Upload : MAX_UPLOAD=4 Gio, MAX_PARTS=10000, parsing multipart et fichiers tables.pkl internes. Auditer limites réelles, provenance des fichiers et désérialisation. Ne pas conclure à une exploitation sans preuve.
- Docker : port publié sur loopback, accès opérateur optionnel. Ne pas exposer publiquement avant validation.
Sources : fichiers cités, à relire sur HEAD avant toute modification.

## 3. Audit et modèle de menace
Inventorier toutes routes HTTP, montages statiques, docs OpenAPI, chemins CLI, fichiers, caches, artefacts, jobs, exports, logs et secrets. Identifier frontières de confiance, acteurs anonymes, membres, administrateurs, opérateurs, workers. Cartographier risques OWASP ASVS/API Security : BOLA/IDOR, élévation de privilèges, auth cassée, CSRF, XSS, injection, traversée de chemin, archive bomb, épuisement ressources, fuite logs, dépendances. Tests uniquement sur environnement autorisé et données fictives. Pour chaque constat : preuve, fichier/ligne, impact, gravité, correction et test.

## 4. Architecture identité et autorisation
Proposition à confirmer par audit : utilisateur, organisation/tenant, membership, workspace appartenant à un tenant; identifiants stables, contraintes FK/unique, migrations versionnées. Un tenant peut avoir plusieurs espaces. Rôles minimaux : administrateur plateforme (opérations explicites auditées, pas d'accès métier implicite), administrateur entreprise (membres et espaces de son tenant), analyste (lecture et opérations métier autorisées), lecteur (lecture seule). Définir matrice précise action/ressource/rôle; moindre privilège, deny by default, pas de rôle fourni par client. Invitations à durée limitée et usage unique; révocation, changement de rôle et désactivation effectifs. Pas d'inscription admin publique.
Choisir stockage identité durable (SQLite local acceptable si justifié, PostgreSQL si besoin démontré), sans migration globale inutile. Bootstrap admin sécurisé sans mot de passe par défaut, procédure de récupération. Argon2id ou mécanisme éprouvé équivalent pour mots de passe; jamais en clair. Limites login, réponses anti-énumération, reset à jeton aléatoire haché et expirant; ne pas simuler envoi email. MFA/SSO à évaluer, pas de promesse non implémentée.
Pour frontend même origine, privilégier session opaque serveur et cookie HttpOnly/Secure en HTTPS/SameSite adapté; rotation après login/élévation, expiration absolue et inactivité, révocation logout, CSRF token et validation Origin pour mutations. Si JWT choisi, justifier stockage, validation issuer/audience/expiration, rotation et révocation. HTTPS en production; dev local explicite. CORS allowlist, headers CSP adaptés, nosniff, frame-ancestors, referrer policy; tester UI.

## 5. Isolation exhaustive
Centraliser dépendance FastAPI et service d'autorisation par action et objet; identité tenant issue de session et membership vérifiés, jamais d'un header ou slug non vérifié. Filtrer listes, recherches, métriques, jobs, exports et caches. Vérifier appartenance de chaque identifiant enfant (run, upload, source, fill, job). Empêcher accès direct fichiers/static et chemins hors racine, symlinks et traversées; noms serveur. Cache indexé tenant/workspace/version, invalidation après révocation/mutation. Routes globales historiques : démo explicitement publique avec données synthétiques ou accès restreint; health minimal sans chemin/metadata privés. Ne pas exposer token worker ni config absolue.
Workers : identité technique limitée, tâches liées au tenant et workspace, validation avant admission et exécution, politique explicite de révocation pendant job; aucun contournement par CLI non autorisée. Garder verrous et capacité module 01. Autorisation avant opération coûteuse ou acquisition de verrou. Prévenir TOCTOU lors des mutations et changements de membership.

## 6. Sécurité ingestion et fichiers
Limite de corps ASGI/proxy effective même sans Content-Length, multipart borné, quotas tenant, stockage temporaire et nettoyage sur erreur/annulation, taille décompressée cumulée, ratio, nombre d'entrées, archives imbriquées, traversal, liens, formats non supportés. Streaming/chunks et limites mémoire; ne pas modifier la logique métier de mapping. Vérifier XLSX/ZIP, CSV injection dans exports, XSS dans noms/valeurs. Pickle/joblib uniquement artefacts internes de confiance, jamais upload arbitraire; permissions et intégrité, évaluer format sûr pour tables temporaires. Pas de secret dans logs ou erreurs. Tests avec petits seuils configurables, pas de charge destructive.

## 7. Intégrité, audit et exploitation
Secrets via environnement/secret store, validation config au démarrage, pas de valeurs par défaut sensibles, rotation et scan Git (ne pas réécrire historique sans accord). Permissions minimales, sauvegarde cohérente identité + workspaces + queue + registre, restauration testée, rétention et suppression contrôlée. Journal d'audit structuré : acteur, tenant, action, cible, résultat, timestamp, request ID; aucun mot de passe/token/donnée brute; accès restreint et protection contre altération selon menace. Documenter données personnelles, minimisation, rétention et droits sans prétendre conformité juridique certifiée.
Migration des espaces existants : sauvegarde, inventaire, attribution explicite à un tenant, aucun espace privé rendu public, dry-run, idempotence, rollback et test sur copie. Pas de perte des runs/jobs. Mode opérateur historique à retirer ou isoler explicitement; aucun bypass en mode sécurisé.

## 8. Interface limitée à la sécurité
Login/logout, gestion session expirée, sélection des organisations autorisées, administration membres/invitations et rôles, erreurs 401/403/404 cohérentes. Masquer actions interdites pour UX mais serveur reste autorité. Ne pas refondre les autres écrans. Préserver les parcours module 01.

## 9. Validation et critères de sortie
- Baseline suite existante, tests de régression et matrice route/action/rôle.
- Deux tenants A/B, plusieurs rôles, identifiants connus : aucune lecture/écriture croisée, y compris exports, jobs/cancel, cache, téléchargements, routes globales et chemins enfants; anonyme refusé sauf allowlist.
- Tests login/logout, expiration, rotation, révocation, fixation session, CSRF, brute force bornée, élévation rôle, invitations, CORS et headers.
- Tests upload chunked sans longueur, limites, archives malformées, traversal, symlinks, nettoyage, erreurs masquées; tests de concurrence auth/mutations.
- Migration et restauration sur copie, test E2E authentifié API→queue→worker→modèle, suite module 01, Windows/Docker si disponibles. Vérifier CI et dépendances; rapport des commandes et résultats réels.
- Aucun P0/P1 de sécurité bloquant non résolu avant exposition publique; documenter exceptions et limites. Pas de déclaration production-ready sans preuves.

## 10. Livrables et gouvernance
Audit avec preuves, architecture et ADR, matrice permissions, implémentation et migrations, tests, guide admin/utilisateur, configuration dev/prod, procédure sauvegarde/rollback, rapport final dans ce fichier (addendum daté). Commits cohérents sur refactor/horizon-security ou branche dérivée explicitement documentée; pas de merge main. Ne pas démarrer module 03. Ne jamais inventer résultats ni exposer données client. Sources de référence à consulter : https://owasp.org/www-project-application-security-verification-standard/ ; https://owasp.org/www-project-api-security/ ; https://cheatsheetseries.owasp.org/ ; https://fastapi.tiangolo.com/ ; https://www.sqlite.org/docs.html . Ces liens sont des références de travail, non une attestation d'audit externe.

## Addendum — progression et état du code (15 décembre 2026)

L'implémentation du module 02 a commencé sur la branche dédiée. Les documents initiaux ci-dessus restent la spécification et la baseline; ils ne doivent pas être lus comme un rapport d'état actuel.

### Présent dans le code

- Base SQLite identité versionnée avec utilisateurs, organisations, memberships, platform-admins, bindings, sessions, invitations, tentatives de login, audit et contextes de jobs.
- Mot de passe Argon2id, sessions opaques/CSRF, expiration et révocation; bootstrap et reset depuis la console locale; invitation à usage unique, expiration 72 h, livraison manuelle.
- RBAC par action et objet, workspace associé explicitement à une organisation, accès refusé par défaut, API globale historique restreinte, interface de membres/invitations.
- Validation de session et de contexte avant worker/publication; limites de corps ASGI, quotas tenant, contrôle ZIP, headers et readiness minimal.
- Migration des bindings sur mapping explicite avec snapshot SQLite; aucune donnée propriétaire n'a été migrée.

### Validation intermédiaire réellement observée

- Sélection API web : **47 tests passés** sur 15 décembre 2026; cela a inclus les anciennes routes, l'UI, l'import et les contrôles d'espaces. Le code a changé après cette exécution; rerun complet requis.
- Suite ciblée identité/CSRF/Origin/headers/body-limit : **9 tests passés** avant les derniers ajouts audit/snapshot; rerun requis.
- `git diff --check` est passé lors du précédent lot; `compileall` a passé pour les modules de sécurité et les tests initiaux.
- Une première exécution a trouvé puis corrigé un `PUBLICATION_STEP` non lié dans le mode historique. Elle a également montré que les tests d'anciennes routes attendent désormais des 404 pour les objets non visibles et que la readiness ne renvoie plus de détails de worker.
- Le parcours complet concurrent de deux tenants et deux processus worker doit être réexécuté après les changements finaux; aucun statut CI Windows/Docker/PR n'est revendiqué dans cet addendum.

### Risques et validations encore ouverts

- ZIP/CSV/Excel sont plafonnés par dépôt et par taille décompressée (256/512 Mio par défaut), mais restent matérialisés en mémoire; ce n'est pas un budget RAM ni du streaming. **SEC-06 P1 ouvert.**
- CSP est en `Report-Only`; elle ne bloque pas l'exécution. **SEC-07 P1 ouvert.**
- Pas de MFA/SSO, envoi e-mail, chiffrement applicatif, journal inviolable ou support multi-hôte.
- Backup SQLite unitaire est en cours d'ajout de test; restauration complète sur copie non exécutée.
- Windows natif, Docker runtime, proxy de production, test de charge et migration réelle non vérifiés; aucun déploiement effectué.

Le module 02 n'est pas terminé ni déclaré production-ready. La suite exhaustive et les rapports de résultats réels doivent remplacer cet addendum intermédiaire après validation finale. Voir `docs/security/SECURITY_AUDIT.md`, `THREAT_MODEL.md`, `SECURITY_ARCHITECTURE.md`, `PERMISSIONS_MATRIX.md`, `AUTHENTICATION.md`, `TENANT_ISOLATION.md`, `MIGRATION_AND_RECOVERY.md` et `SECURITY_TEST_REPORT.md`.

## 11. Compléments de recette — transition module 01 vers module 02
- Avant toute modification, vérifier HEAD, CI, politique Vercel et établir la baseline des tests. Distinguer preuves directes et résultats rapportés.
- Préserver les références portables et les anciens artefacts; migration d'identité sur copie uniquement, attribution explicite, refus des ressources orphelines ou ambiguës. Ne jamais rendre publics les espaces existants.
- Tester l'isolation de l'identité jusqu'au worker, y compris révocation, jobs en attente, publication, cache et téléchargements; définir les politiques de révocation et les limites de confiance du filesystem mono-hôte.
- Conserver les protections de capacité globale et ajouter des quotas tenant justifiés; vérifier qu'un refus d'autorisation ne consomme pas de slot.
- Utiliser OWASP ASVS 5.0.0 et API Security Top 10 2023 comme référentiels de traçabilité, sans revendiquer une certification. Référencer les exigences effectivement testées.
- Ne pas commencer le module 03, ne pas fusionner main, ne pas modifier les données réelles ni déployer. Documenter les limites et les actions locales restantes.

## État consolidé — 16 décembre 2026

Le précédent addendum du 15 décembre est un relevé historique, pas l'état de validation courant. L'intégration Windows lance maintenant CSV/XLSX/ZIP dans un sous-processus réel affecté atomiquement à un Job Object avant son exécution; GitHub Actions cible les runners Windows natifs en Python 3.11 et 3.14. La vérification du CI sur le commit livré et les résultats de la suite complète sont consignés dans [le rapport de validation](security/SECURITY_TEST_REPORT.md).

La QA navigateur authentifiée couvre les graphiques ECharts, le changement de workspace, les imports CSV/XLSX/ZIP, les formulaires et membres, l'entraînement et l'annulation, les prévisions, les téléchargements, la déconnexion et la mise en page mobile. Aucune erreur console ni violation CSP n'a été observée dans les parcours exercés; la politique CSP reste appliquée sans assouplissement. Les jeux de test sont synthétiques.

Le test de restauration complète sur copie synthétique reste une preuve distincte; **la restauration/récupération réelle avec Docker Compose n'a pas été exécutée dans ce workspace**. Aucune migration réelle ni migration `--apply` n'a été exécutée. SEC-06 reste ouvert, notamment faute de mesures du RSS/stockage global et de validation Docker. SEC-07 reste ouvert jusqu'à la vérification complète de la CSP et des en-têtes dans l'environnement cible. La PR #16 demeure ouverte, aucun merge dans `main`, et le module 03 n'a pas commencé.

### Addendum — recette et diagnostic Windows

La correction de la recette Windows et du capture stderr du worker est en cours de validation CI sur la branche de la PR. Les détails vérifiés localement, la reproduction du rejet ZIP par ratio, les résultats pytest et les commandes finales sont maintenus dans [`docs/RAPPORT_VALIDATION_MODULE_02.md`](RAPPORT_VALIDATION_MODULE_02.md). Ne considérer le code 101 comme expliqué qu'après collecte du résumé stderr borné sur Windows; le dépassement mémoire n'est pas établi par les compteurs historiques. Les rapports locaux ne doivent pas inclure de sortie stderr brute.

## Décision courante — clôture locale conditionnelle (17 décembre 2026)

Le commit applicatif `66e5663406e1c2ec47846801e0b6b23931fb7128` a obtenu, selon le rapport propriétaire `CLOTURE_MODULE_02_66E5663.md`, 34 tests ciblés réussis, sans échec ni test ignoré. Le rapport atteste la correction WAPE, l'entraînement périodique, la publication du modèle de production, la génération du rapport et du JSON strict, puis une prévision valide après entraînement. L'OS et la version Python ne sont pas précisés dans le résumé communiqué; ce rapport n'est pas versé au dépôt. Les campagnes précédentes et CI sur d'autres SHAs sont conservées comme preuves historiques, jamais comme validation automatique de `66e5663`.

**Le module 02 est clôturé conditionnellement pour continuer le développement local; il n'est pas certifié pour une exposition publique.** La validation Docker différentielle du dernier commit n'a pas été exécutée faute de ressources. SEC-06 (charge nominale, mémoire, timeout, streaming) et SEC-07 (CSP complète, HTTPS/proxy cible) restent P1 ouverts. Restent à confirmer sur la révision correcte : deux entraînements simultanés et la suite complète hôte Python 3.11. Quatre alertes GitGuardian sont non qualifiées; le contrôle reste activé et l'examen par le propriétaire est requis.

Invariant de configuration à porter dans la prochaine mission : préserver les overrides `models` et `selection` à travers `upgrade_config()`. Le code actuel réinitialise ces champs aux valeurs par défaut et le test existant ne prouve que l'idempotence; leur conservation n'est donc pas démontrée. L'affichage explicite `n/a` du gain relatif indéfini est reporté au module 04. La réinitialisation autonome du mot de passe est également reportée; sa cible de module reste à confirmer. Aucun code, migration, merge ou déploiement n'a été modifié/lancé; `vercel.json` conserve `git.deploymentEnabled: false`. Le module 03 n'est pas commencé et attend ses instructions spécifiques. Le registre détaillé et les critères de levée sont dans [le rapport de validation](security/SECURITY_TEST_REPORT.md#cloture-conditionnelle-locale--17-decembre-2026).

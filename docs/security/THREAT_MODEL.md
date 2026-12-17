# Modèle de menace Horizon

**Version :** intermédiaire, 15 décembre 2026. Périmètre : API FastAPI, interface même origine, identité SQLite, fichiers workspace, pipeline d’entraînement et worker mono-hôte.

## Actifs à protéger

- Identités, hashes de mot de passe, sessions et invitations.
- Appartenance utilisateur↔organisation et rôles.
- Données de ventes/imports, plans, rapports, exports et métadonnées.
- Configurations, jobs, logs, modèles sérialisés et résultats.
- Fichier SQLite d’identité, file d’entraînement, événements d’audit et secrets d’exploitation.

## Acteurs

| Acteur | Capacités / intérêts | Contrôles importants |
|---|---|---|
| Anonyme | Appelle des URL publiques, tente login/invitation et envoie des fichiers. | Allowlist réduite, limites de corps, erreurs génériques, limitation de login. |
| Utilisateur authentifié | Possède une session individuelle et peut connaître des slugs/IDs. | RBAC + appartenance exacte pour chaque ressource; CSRF sur mutations. |
| Viewer | Lecture des workspaces de ses organisations. | Refus des mutations, jobs, simulation, export et suppression. |
| Analyst | Importe, modifie, entraîne, simule et exporte dans ses organisations. | Contrôle objet à chaque requête; aucun accès croisé par identifiant enfant. |
| Org admin | Gère membres/invitations et espaces de son organisation. | Ne peut agir au-delà de son organisation; maintien du dernier admin actif. |
| Platform admin | Administration de la plateforme et des organisations. | Pas d’accès métier implicite; appartenance explicite exigée, sauf démo synthétique en lecture. |
| Worker | Exécute une tâche déjà admise, lit/écrit le workspace attribué. | Contexte de job durable revalidé; pas de cookie utilisateur; lease avant publication. |
| Compte compromis / utilisateur révoqué | Utilise cookies ou session ancienne après modification de rôle. | Expiration/révocation, relecture du statut et rôle à chaque requête et aux frontières du job. |
| Opérateur de l’hôte | Accès console, fichiers, variables et processus. | Confiance d’exploitation; permissions fichiers et sauvegardes; accès hôte hors frontière applicative. |

## Frontières de confiance et flux

1. **Navigateur → API** : cookies de session HttpOnly, cookie CSRF lisible par le navigateur et en-tête CSRF; Origin vérifié pour mutations quand présent. Tout JSON/fichier utilisateur est non fiable.
2. **API → politique d’autorisation** : principal issu de la session, jamais d’un rôle, tenant ou header client. La politique charge l’appartenance en SQLite et associe le slug à une organisation.
3. **Organisation → workspace** : une relation `workspace_bindings` explicite est obligatoire; noms/slugs et IDs connus ne prouvent pas l’accès.
4. **API → stockage local** : chemins vérifiés sous `WORKSPACES_DIR`, marqueur workspace et refus des symlinks aux frontières contrôlées. L’isolation reste logique sur un même hôte.
5. **API → queue → worker** : l’admission stocke job, utilisateur, tenant et workspace; le worker relit l’autorisation. Les verrous et garanties de publication du module 01 restent actifs.
6. **Import → parser** : CSV/XLSX/ZIP sont non fiables. Les archives sont contrôlées avant assemblage; les fichiers pickle/joblib ne sont pas acceptés par l’upload applicatif.
7. **Hôte / volume → services externes** : le modèle actuel est mono-hôte; contrôle de proxy, chiffrement des volumes, journaux distants et gestion de secrets relèvent de l’opérateur.

## Scénarios principaux

| Menace | Résultat visé | Défense présente | Risque restant |
|---|---|---|---|
| BOLA/IDOR via slug, job ou export | Lire/modifier le tenant B depuis A. | Binding et membership revalidés; erreurs 404 pour ressources invisibles; contrôles enfants dans routes/jobs. | La matrice de chaque identifiant secondaire doit rester couverte par des tests à mesure que les routes évoluent. |
| Élévation de rôle / mass assignment | S’attribuer `org_admin` ou `platform_admin`. | Rôles enum côté serveur; invitations ne contiennent que viewer/analyst/org_admin; mutations de membership réservées. | Pas d’outil UI pour toutes les opérations de désactivation; revue des nouvelles routes requise. |
| Vol/fixation/CSRF de session | Réutiliser une session ou provoquer une mutation. | Token opaque aléatoire, rotation, stockage hashé, cookie HttpOnly, expiration, invalidation, CSRF lié à la session. | HTTPS et Secure cookie doivent être activés en production; MFA absent. |
| Force brute / énumération | Tester beaucoup de mots de passe et découvrir les comptes. | Réponse uniforme, hash factice pour utilisateur absent, buckets email/pair et plafond de tentatives. | Réseau proxy non configuré; credential stuffing distribué et MFA restent des risques. |
| Révocation pendant job | Publier un résultat après retrait d’accès. | Contexte persistant, contrôle avant exécution et lease transactionnel à la publication. | Tests de courses exhaustifs en environnement Windows/Docker non exécutés. |
| ZIP bomb/traversée/symlink | Épuiser mémoire ou sortir des répertoires. | Validation des métadonnées et octets réellement lus, extraction `ZipFile.open()` bornée sur disque, limites cellules/feuilles, worker isolé avec plafond OS et slot unique. | Les DataFrames restent matérialisés; le benchmark synthétique ne mesure ni le conteneur, ni l’API parent; Docker et Windows natif restent à valider. |
| XSS/CSP/headers | Exécuter du script dans une session utilisateur. | `Content-Security-Policy` enforcing, scripts same-origin seulement, `object-src 'none'`, `base-uri 'none'`, `frame-ancestors 'self'`, plus échappement des contenus UI examinés. | Styles inline restent autorisés; la compatibilité authentifiée, l’absence de violations légitimes et le blocage navigateur d’un script inline doivent être vérifiés. La CSP ne remplace pas l’échappement. |
| Compromission hôte / altération audit | Lire DB, modèles ou modifier les journaux. | Permissions POSIX 0600 sur DB et snapshots, sauvegarde SQLite dédiée. | Pas de chiffrement applicatif, audit inviolable, restauration complète ni séparation physique tenant. |

## Références et limites

- OWASP ASVS 5.0.0 : exigences applicables consignées au niveau de chaque contrôle dans `SECURITY_TEST_REPORT.md`; aucune certification revendiquée.
- OWASP API Security Top 10 2023 : priorité BOLA, broken authentication, property/function authorization, unrestricted resource consumption et security misconfiguration.
- L’architecture ne constitue pas une isolation de processus, de conteneur ou de stockage par tenant. L’accès root/opérateur et les processus locaux privilégiés sont hors frontière de sécurité de l’API.

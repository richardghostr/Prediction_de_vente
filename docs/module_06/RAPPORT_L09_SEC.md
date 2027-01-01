# M06-L09-SEC — consolidation administrative et corrections ciblées M02 (01/01/2027)

Lot complémentaire autorisé par le propriétaire après validation fonctionnelle de M06-L09 au SHA `7ed6d66`, avec
l'autorisation explicite de modifier les composants M02 strictement nécessaires. Aucune refonte de l'authentification,
aucun déploiement, aucune fusion. L09-BIS et L10 non commencés.

Légende des preuves : **implémenté** (code livré), **testé** (test automatisé exécuté, commande et résultat cités),
**observé** (scénario réel sur l'instance QA isolée, comptes synthétiques), **non vérifié**.

## 1. SHA, branche, CI

- Départ : `7ed6d66` (vérifié : `feature/module-06-ux-ui` à jour, CI applicative 6/6 verte, GitGuardian en échec sur
  l'incident historique 46091224).
- Branche de correction : `fix/m06-l09-sec`, issue de `7ed6d66` ; PR brouillon ciblant `feature/module-06-ux-ui`
  (jamais `main`). Aucune fusion.
- Commits distincts : SEC-A `f59883d`, SEC-B `ee465b7`, SEC-C `e61d8c1`, SEC-D `ffb1173`, puis SEC-E, documents et
  captures (voir la PR pour les SHA finaux et la CI du dernier).
- Répertoires protégés inchangés depuis `7ed6d66` : `src/models`, `src/forecasting`, `src/inventory`,
  `src/evaluation`, `src/features`, `src/data`, `src/inference`, `src/workspace`, `src/ingestion`, `vercel.json`
  (`git diff --stat 7ed6d66..HEAD -- …` vide). `src/security` modifié (autorisé) : `auth.py`, `api.py`.

## 2. GitGuardian

- **Incident historique 46091224** : faux positif (chaînes factices `"abcdefghijklm"` d'un test de longueur, commit
  `24bec19`) ; valeurs remplacées en `7ed6d66` ; historique non réécrit ; **classement en attente du propriétaire**.
  Tant qu'il n'est pas classé, le contrôle GitGuardian reste rouge sur toute PR qui contient `24bec19` (dont celle-ci).
- Aucune règle, exclusion ni désactivation modifiée ; aucun force-push.
- **Nouvelles détections** : les tests L09-SEC ne contiennent aucun littéral de mot de passe (valeurs générées à
  l'exécution, `secrets.token_urlsafe`) ; le résultat GitGuardian des nouveaux commits est relevé dans la PR.
- CI applicative : relevée au SHA final (PR).

## 3. SEC-A — rattachement des espaces et audit

**Défaut (reproduit)** : `POST /api/security/workspaces/{slug}/assign` appliquait le rattachement, puis `_audit`
recevait `workspace_slug` qu'il ne déclarait pas : `TypeError`, réponse 500, aucun événement. Test de reproduction
permanent : `tests/unit/test_m06_l09_sec_assign.py::test_reproduction_assign_returns_success_and_writes_audit`
(échec constaté avant correction : `TypeError: _audit() got an unexpected keyword argument 'workspace_slug'`).

**Correction (implémentée)** :
- `auth._insert_audit(db, …)` écrit un événement dans la transaction de l'appelant ; `auth.audit_event` l'utilise
  (comportement inchangé pour les autres appels).
- `auth.assign_workspace` écrit le rattachement **et** son audit dans la même transaction `BEGIN IMMEDIATE`. Si
  l'audit échoue (`sqlite3.Error`), tout est annulé et `AuditUnavailable` est levée → **503** « Journal d'audit
  indisponible : aucune modification n'a été appliquée ». Aucun échec silencieux ; l'administrateur n'est jamais
  laissé croire qu'une opération appliquée a échoué, ni l'inverse.
- Résultat renvoyé : `outcome` = `created` / `reassigned` / `unchanged`. En réaffectation, l'organisation de départ
  reçoit son propre événement (`state: transferred_out`) **sans** l'identifiant de l'organisation d'arrivée ; le
  journal d'activité le traduit « Espace transféré vers une autre organisation ».
- `service.invalidate(slug)` après validation (purge du cache mémoire de l'espace).
- `_audit` de `api.py` accepte désormais `workspace_slug` (signature cohérente avec `auth.audit_event`).

**Testé** (`test_m06_l09_sec_assign.py`, 7 tests) : 1 réussite ; 2 audit enregistré ; 3 bonne organisation ; 4 bon
espace ; 5 auteur ; 6 refus non-administrateur de plateforme (403, y compris administrateur d'organisation) ; 7 session
absente ou inconnue (401) ; 8 CSRF absent ou faux (403) ; 9 espace inexistant (404) ; 10 organisation inexistante
(404) ; 11 rattachement existant (`unchanged`, audité) ; 12 réaffectation sans confirmation (409, rien écrit) puis
confirmée ; 13 double soumission (`reassigned` puis `unchanged`, un seul transfert) ; 14 validation (422) ; 15 échec
contrôlé de journalisation (503, rattachement inchangé, aucun événement) ; 16 caches et droits (cache purgé,
l'ancienne organisation perd l'espace en 404, la nouvelle le voit avec son rôle).

**Limite documentée** : les autres écritures M02 (invitation, rôle, retrait, organisation, désactivation) gardent un
audit écrit après validation (SEC-L09-E, P3, non constaté) ; proposition : même `_insert_audit` transactionnel.

## 4. SEC-B — limitation du changement de mot de passe

**Constat** : aucune limitation ; le limiteur de la connexion (`auth_attempts`, 10 échecs par adresse et 100 par
pair réseau sur 15 min glissantes, place réservée avant Argon2) ne couvrait pas `change-password`.

**Convention retenue (D-M06-101)** : au plus **5 échecs** de vérification du mot de passe actuel **par compte
authentifié** sur **15 minutes glissantes** (fenêtre de la connexion), puis **429** + `Retry-After` jusqu'à la sortie
de l'échec le plus ancien (aucun blocage permanent). Plus bas que la connexion : l'appelant détient déjà une session.
Compteur propre au compte (empreinte `password-change:<id>`), distinct de la connexion (une session volée ne peut pas
bloquer la connexion de la victime) et jamais par adresse réseau. Une réussite efface le compteur. Place réservée
avant Argon2 : la limite tient entre sessions, fils et **processus** (table SQLite partagée). Le nouveau mot de passe
n'est haché qu'après vérification. Contrat M02 inchangé : toutes les sessions du compte supprimées, nouvelle session
émise. Algorithmes inchangés (Argon2id).

Réponses : 400 `{code: current_password_incorrect, message: "Le mot de passe actuel est incorrect."}` ;
429 `{code: password_change_rate_limited, message: "Trop d'essais du mot de passe actuel. Réessayez dans N minutes ;
votre session reste ouverte.", retry_after}`. Refus audités (`credentials_rejected`, `rate_limited`) sans aucune
valeur saisie.

**Testé** (`test_m06_l09_sec_password.py`, 7 tests ; horloge contrôlée) : frontière exacte (5 échecs → 429 même
avec le bon mot de passe ; à `t0 + 899` → `retry_after = 1` ; à `t0 + 900` → rétabli) ; fenêtre glissante (échecs
espacés d'une minute → `retry_after = 900 − 240`) ; réussite qui efface le compteur ; autre utilisateur non concerné ;
connexion du compte limité non bloquée ; 12 tentatives parallèles → au plus 5 rejets comptés, aucun changement ;
aucun mot de passe en clair dans aucune table ; HTTP : messages français, `Retry-After`, `no-store`, session
conservée dans deux onglets après 429, journaux sans valeur saisie ; réussite : ancienne session 401, nouvelle 200,
CSRF exigé. **Observé** : recette transversale (contrôle complémentaire) et navigateur C6 (message affiché « Réessayez
dans 15 minutes »).

## 5. SEC-C — révocation des invitations

**Stockage (implémenté)** : table additive `invitation_revocations(token_hash PK → invitations, revoked_at,
revoked_by → users)` ; schéma d'identité **v1 → v2** (`DB_SCHEMA_VERSION = 2`). Aucune table existante modifiée :
une invitation historique sans ligne de révocation est simplement non révoquée. Identifiant public : 24 caractères
dérivés à sens unique de l'empreinte (`invitation_public_id`), calculable pour les invitations historiques ;
l'empreinte et le jeton ne sont jamais exposés.

**États** : `pending`, `accepted`, `expired`, `revoked` (`invitation_state`). Seule une invitation en attente est
révocable, par un administrateur de l'organisation (ou de la plateforme), rôle **revérifié dans la transaction**
d'écriture. Révoquée → refusée à l'acceptation par le serveur (lecture et transaction d'écriture). Acceptation et
révocation sont sérialisées (`BEGIN IMMEDIATE`) : un seul état final. Une invitation acceptée n'est jamais révoquée ;
aucun compte n'est supprimé ; la révocation ne retire aucun accès (retrait = `DELETE …/members/{u}`).

Route `POST /api/security/organizations/{o}/invitations/{id}/revoke` : 200 ; 404 (inconnue, mal formée, autre
organisation, organisation inexistante) ; 403 (non administrateur) ; 409 `{code, state, message}` (acceptée,
expirée, déjà révoquée) ; 503 (audit impossible, rien appliqué) ; CSRF 403. Audit `membership.invitation_revoke`
(rôle prévu, sans jeton), traduit « Invitation révoquée » avec l'adresse.

**Testé** (`test_m06_l09_sec_invitations.py`, 11 tests) : révocation puis lien refusé (deux essais) sans compte
créé ; historique (auteur, date) ; audit sans jeton ni empreinte ; déjà révoquée / acceptée (compte intact) /
expirée (horloge contrôlée) → 409 avec l'état ; acceptée puis membre retiré → « acceptée », `membership_active:
false` ; lecteur 403 ; autre organisation 404 (deux formes) ; inconnue, mal formée, organisation inexistante 404 ;
sans session 401, sans CSRF 403 ; 6 révocations concurrentes → 1 réussite + 5 « déjà révoquée », 1 événement ;
acceptation et révocation simultanées (4 tirages) → exactement un état final cohérent ; rôle retiré pendant l'action
→ refus, invitation toujours en attente ; liste : filtres, recherche, pagination, ordre, aucun secret ; **migration
v1 → v2 sur copie synthétique** (invitations identiques octet pour octet, invitation historique acceptable et
révocable, base plus récente refusée).

**Interface (implémentée, observée)** : action « Révoquer l'invitation » dans la liste des invitations en attente ;
confirmation nommant destinataire, organisation et rôle prévu, conséquences exactes, focus initial sur « Annuler »,
un seul envoi ; statut actualisé, message, historique conservé ; second onglet à liste périmée → « Cette invitation
est déjà révoquée », liste relue (C4).

## 6. SEC-D — performances UX-76

Mesure de l'ancienne implémentation (banc `tests/performance/benchmark_spaces_sec_d.py`, médiane de 5, cache disque
chaud, dossier QA marqué supprimé après exécution ; `captures/l09_sec/ux76_mesures.json`) :

| Espaces visibles | Avant (fonction) | Après | HTTP avant | HTTP après | Connexions SQLite avant → après |
|---:|---:|---:|---:|---:|---:|
| 10 | 39,9 ms | 7,5 ms | 41,4 ms | 16,7 ms | 11 → 1 |
| 100 | 392,7 ms | 69,3 ms | 325,4 ms | 61,1 ms | 101 → 1 |
| 500 | 1 519 ms | 251,5 ms | 1 536 ms | 267,0 ms | 501 → 1 |
| 1 000 | 3 070 ms | 507,1 ms | 3 159 ms | **521,3 ms** | 1 001 → 1 |

Décomposition de l'ancienne implémentation à 1 000 espaces : requête SQL 2,9 ms ; parcours du dossier 22,7 ms ;
contrôles et lectures de `workspace.json` 776 ms ; **rôle par espace 2 158 ms** (une connexion `memberships_for` par
espace) ; sérialisation JSON 0,9 ms. Accès disque non isolable du cache du système (mesure à chaud seulement).

Optimisation (implémentée) : rôle tiré de la jointure d'appartenance déjà faite ; `_workspace_meta` lit
`workspace.json` une fois (mêmes contrôles que `_workspace_path` : identifiant, liens symboliques, enfant direct,
identifiant déclaré) ; seuls les espaces rattachés sont lus ; racine et dossier résolus une fois. **Aucun cache de
permissions.** Objectif « moins d'une seconde à 1 000 espaces » : **atteint** (521 ms en HTTP, machine de référence).

Équivalence (testée, `test_m06_l09_sec_spaces.py`) : résultat **identique** (liste, ordre, identifiants, rôles,
organisations) à une copie de l'ancienne implémentation pour l'administrateur de plateforme, un membre de trois
organisations aux rôles différents dont une désactivée, un compte à appartenance retirée (liste vide), un compte
désactivé ensuite ; espaces rattachés absents, métadonnées d'un autre espace, fichier illisible, dossier non
rattaché exclus ; une seule connexion quel que soit le nombre d'espaces. UX-76 **résolu**.

## 7. SEC-E — finitions de l'administration

- **Invitations** (implémenté, observé) : en attente d'abord (échéance la plus proche), recherche par adresse
  (serveur), pagination 25 ; historique repliable (`<details>`) compté par statut, filtre Tous / Acceptées / Expirées
  / Révoquées ; « acceptée le … ; accès actif » ou « ; accès retiré depuis ».
- **Contexte** : le magasin sélectionné et « Ventes connues jusqu'au … » étaient affichés sur Administration et Mon
  compte (UX-82). Remplacés par le périmètre réel : « l'organisation « X » entière, tous ses espaces et tous ses
  magasins. Le magasin sélectionné et les dates de ventes ne s'appliquent pas à l'administration » ; « votre compte
  personnel, dans toutes vos organisations ». Aucun filtre magasin n'a jamais été appliqué aux membres (vérifié :
  les routes d'administration n'ont aucun paramètre magasin).
- **Dernier administrateur** : refus serveur conservé ; la ligne du membre explique pourquoi l'abaissement et le
  retrait sont indisponibles. Concurrence testée (`test_m06_l09_sec_last_admin.py`, 6 tests) : deux administrateurs
  qui s'abaissent ou se retirent mutuellement au même instant → une seule opération réussit, un administrateur actif
  reste.
- **UX-81** (défaut L09 révélé par l'audit) : sélecteur d'espace des paramètres sans largeur maximale (page de 543 px
  à 390 px avec un nom long) → borné.
- **Accessibilité** : voir §9.

## 8. Tests de sécurité exécutés (local, Windows, Python 3.14, venv unique)

- `pytest tests/unit/test_m06_l09_sec_*.py` : SEC-A 7, SEC-B 7, SEC-C 11, SEC-D 3, dernier administrateur 6.
- Ensemble ciblé (34 tests SEC + sécurité M02, administration, modules web, M06-L08, interface, suppression
  d'espace, configuration de production) :
  `python -X utf8 -m pytest -o addopts="" -q tests/unit/test_m06_l09_sec_*.py tests/unit/test_security_*.py
  tests/unit/test_m06_l09_admin_api.py tests/unit/test_m06_web_modules.py tests/unit/test_m06_l08_*.py
  tests/integration/test_api_ui.py tests/integration/test_delete_space.py tests/unit/test_production_security_config.py`
  → **150 réussis**, 0 échec (40 s).
- `node --test tests/web/*.test.mjs` → **115/115** ; lint bloquant `flake8 --select=E9,F63,F7,F82` → **0**.
- Assertion L09 modifiée (non affaiblie) : `test_invitations_listed_without_token…` vérifiait l'absence d'un statut
  « révoquée » inventé ; elle vérifie désormais la liste exacte des quatre états réels et `revocable`.
- Suite complète : déléguée à la CI (règle d'économie).

## 9. Recettes et accessibilité (observé, instance QA isolée port 8061, comptes synthétiques)

- **Recette transversale HTTP** (`tests/e2e/recette_transversale_m06_l09_sec.py`, `captures/l09_sec/recette_transversale_sec.json`) :
  **17/17 étapes** (connexion, organisation QA, espace, rattachement refusé sans confirmation puis confirmé,
  rattachement et audit d'arrivée et de départ, invitation, révocation, lien refusé, nouvelle invitation, acceptation,
  droits, changement de mot de passe, anciennes sessions fermées, rôle, retrait d'accès, isolation d'une deuxième
  organisation, déconnexion) et **7/7 contrôles** (session inconnue, rôle retiré pendant une action, limitation du
  mot de passe, autre compte non affecté, changement rapide d'organisation, double soumission, anciens comptes et
  invitations après migration).
- **Recette navigateur** (`tests/e2e/recette_m06_l09_sec.mjs`, `captures/l09_sec/recette_navigateur_sec.json`) :
  **11/11** (périmètre, confirmation, révocation et historique, lien révoqué refusé dans un autre navigateur, second
  onglet à liste périmée, acceptation, limitation affichée, retour arrière / avant, dernier administrateur, mobile
  390 px sans débordement, Mon compte).
- **Audit d'accessibilité** (`tests/e2e/a11y_m06_l04.mjs`, étendu par `secAudit` : périmètre, pagination et focus,
  confirmation de révocation — focus « Annuler », noms, Échap rend le focus —, révocation réelle et focus sur
  « En attente », historique ouvert au clavier, thème sombre, Mon compte ; le zoom 200 / 400 % de la page Membres
  couvre désormais la section invitations) : rapide **49/49, aucun constat** (201 configurations) ; **complet 49/49,
  aucun constat, 489 configurations** (465 s) ; **négatif 13/13** (chaque défaut injecté détecté). Rapports dans
  `captures/l09_sec/audit_l09sec_*.json`.
- Lecteur d'écran : NVDA absent du poste, non installé ; **non vérifié** avec un lecteur réel.
- Recette graphique manuelle : **non réalisée** (facultative).
- Données QA : la base d'identité QA (synthétique) a été copiée avant le premier démarrage
  (`securite_v1_avant_l09sec.sqlite`, hors dépôt) puis migrée v1 → v2 au démarrage ; les invitations d'essai laissées
  en attente par les passages interrompus ont été révoquées (aucune suppression). Un passage initial de l'audit a
  révoqué l'invitation en attente d'une recette L09 de l'organisation A (synthétique) avant que le test ne cible
  seulement ses propres invitations.

## 10. Compatibilité et migrations

- Schéma d'identité v2 : additif, appliqué automatiquement au démarrage par `initialize_database` (`CREATE TABLE IF
  NOT EXISTS`, puis `user_version = 2`). **Aucune migration exécutée sur l'installation du propriétaire.**
- Retour arrière : une application antérieure refuse une base v2 (« schema is newer », comportement M02) ; le retour
  arrière passe donc par la restauration de la sauvegarde à froid (procédure M05), comme pour les lots précédents.
- Invitations historiques : format inchangé, identifiant public calculable, acceptables et révocables (testé sur
  copie synthétique et observé sur la base QA migrée).
- Routes : ajouts seulement (révocation ; champs `outcome`, `counts`, `id`, `revoked_*`, `membership_active`,
  `revocable` ; paramètres `status`, `q`, `page`, `size`) ; `change-password` renvoie un `detail` structuré au lieu
  d'un texte anglais (l'interface gère les deux).
- Matrice des droits : fonction « Gérer les membres et les invitations » complétée de la route de révocation.

## 11. Défauts et réserves

- **SEC-L09-D** (P3, ouvert) : `change_membership` et `create_invitation` vérifient le rôle de l'auteur avant leur
  transaction d'écriture (fenêtre de quelques millisecondes) ; la règle du dernier administrateur est, elle,
  vérifiée dans la transaction.
- **SEC-L09-E** (P3, ouvert) : audit écrit après validation pour les autres écritures M02 (voir §3).
- **UX-85** (P3, ouvert) : adresses coupées à chaque caractère dans le tableau des membres à 1 366 px.
- SEC-06 (charge réelle) et SEC-07 (HTTPS, proxy, domaine) restent ouverts : aucune exposition publique.
- Capacités toujours absentes (documentées, jamais imitées) : mot de passe oublié, réinitialisation
  administrative, liste des sessions, MFA, SSO, envoi d'emails, signature des journaux, partage de vues.
  Note préparatoire : `NOTE_PASSWORD_RESET.md`.
- GitGuardian 46091224 : classement du propriétaire attendu.

## 12. Conditions pour poursuivre L09-BIS

1. CI applicative verte au SHA final de `fix/m06-l09-sec` et décision du propriétaire sur la fusion de cette branche
   dans `feature/module-06-ux-ui`.
2. Classement de l'incident GitGuardian 46091224.
3. Acceptation explicite du schéma d'identité v2 (retour arrière = restauration de sauvegarde).
4. Autorisation distincte de L09-BIS (catégories et rayons, `NOTE_L09_BIS.md`).

## 13. Finalisation (01/01/2027, après validation conditionnelle au SHA `eaea546`)

Autorisation du propriétaire : corrections résiduelles, acceptation du schéma v2 pour le développement et les tests
synthétiques, fusion de #33 dans `feature/module-06-ux-ui` si les conditions sont réunies.

| Point | Correction | Preuves |
|---|---|---|
| SEC-L09-D | `change_membership`, `create_invitation` (et `revoke_invitation`, factorisé) revérifient le droit de l'auteur dans la transaction d'écriture (`_require_organization_admin_tx`) | caractérisation **avant : 20 échecs sur 21** (écritures acceptées après retrait du droit) ; **après : 22/22** (`test_m06_l09_sec_tx_authz.py`, commit `1e97f7f`) |
| SEC-L09-E | audit dans la même transaction pour rôle, retrait, invitation, acceptation, organisation, désactivation, rattachement initial, mot de passe (changement, console) ; 503 `no-store` si impossible ; plus de doublon | inventaire `INVENTAIRE_ECRITURES_M02.md` ; test HTTP (5 routes : 503 sans modification, un événement par requête) ; base QA : aucun doublon (action, requête, cible) |
| UX-85 | coupure aux points naturels, largeurs minimales, empilement jusqu'à 960 px | `ux85_membres.mjs` (2 organisations synthétiques, 72 membres, administrateur unique, Unicode ; 320 à 1 920 px, clair / sombre, zoom 200 / 400 %) : **avant 54/58** (768 px : colonne de 72 px, 5,5 car./ligne), **après 58/58** ; captures `captures/l09_sec_fin/` examinées |
| Schéma v2 | aucune modification ; vérifications complètes | `test_m06_l09_sec_schema_v2.py` 6/6 ; `MIGRATION_IDENTITE_V2.md` (conséquences d'une restauration : révocations, rôles, sessions et comptes postérieurs perdus) |

Contrôles exécutés (Windows, Python 3.14, instance QA isolée port 8061) : ensemble ciblé sécurité, administration et
intégration **149 réussis** puis `tests/integration` + API M03 + calendrier M04 **159 réussis, 1 ignoré** ; tests web
**116/116** ; lint bloquant 0 ; recette transversale HTTP **17/17 + 7/7** ; recette navigateur **11/11** ; audit
d'accessibilité **négatif 13/13** (chaque défaut injecté détecté) et **complet 49/49, 0 constat, 489 configurations,
464 s** (`captures/l09_sec_fin/a11y_fin_*.json`). Lecteur d'écran réel : non réalisé.

Limites restantes (documentées, lots séparés proposés) : connexion et déconnexion auditées après coup ; dossier
d'espace non rattaché si le rattachement initial échoue ; trace de route du middleware « au mieux » ; garantie liée à
la sérialisation SQLite (à reprendre avec SEC-06).

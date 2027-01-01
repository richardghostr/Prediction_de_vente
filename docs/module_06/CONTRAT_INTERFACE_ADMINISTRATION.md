# Contrat d'interface : compte, droits et administration (M06-L09, 01/01/2027)

Périmètre : lectures ajoutées par L09 (`src/serve/admin_view.py`, `src/serve/permissions.py`) et écritures M02 **existantes**
réutilisées par l'interface (`src/security/api.py`, `src/serve/web.py`). L09 n'ajoute **aucune route d'écriture**
et ne modifie pas `src/security`. Toutes les réponses `/api/` portent `Cache-Control: no-store` (middleware M02).

## 1. Principes

1. Le serveur est la seule source de vérité : l'interface masque ou désactive un contrôle pour la lisibilité, jamais
   pour protéger. Chaque écriture est revérifiée par M02 (rôle, CSRF, organisation, dernier administrateur).
2. Une organisation inaccessible répond **404** (jamais révélée) ; un membre non administrateur reçoit **403** ; sans
   session, **401**. Identifiant d'organisation contrôlé (`[A-Za-z0-9-]{1,64}`, sinon 404).
3. Aucune réponse ne contient de jeton, d'empreinte, de hachage de session ou de mot de passe, d'identifiant de
   requête, de détail JSON d'audit ni de chemin local (`FORBIDDEN_KEYS`, `test_m06_l09_admin_api.py`).
4. Lectures légères : aucun calcul de prévision, aucune lecture des ventes ; l'état d'un espace est lu dans ses
   métadonnées (lignée, statut du modèle, manifeste d'inventaire, dernier travail).

## 2. Lectures L09

| Route | Schéma | Accès | Contenu |
|---|---|---|---|
| `GET /api/account` | `compte/1` | toute session | `user` (adresse, nom affiché, statut, création, administrateur de plateforme) ; `memberships` (organisation, rôle, libellé, nombre d'espaces rattachés, compté en une requête SQL) ; `session` (début, échéance, inactivité 30 min, durée absolue 12 h) ; `capabilities` (voir §4) |
| `GET /api/account/permissions` | `droits/1` | toute session | matrice (§3), `mine` (ses propres rôles seulement), `platform_admin` |
| `GET /api/admin/organizations/{o}/overview` | `administration/1` | administrateur de `o` (ou plateforme) | organisation, `my_role`, membres (total, par rôle, désactivés, administrateurs actifs), invitations (en attente, expirées), espaces (total), règles |
| `GET /api/admin/organizations/{o}/spaces?page&size≤50` | `administration/1` | idem | page d'espaces : nom, état (`empty`, `data`, `forecasts`, `model_behind`, `processing`, `missing`), dernière publication et ancienneté (date du serveur), modèle, lots d'inventaire ; `size=51` → 422 |
| `GET /api/admin/organizations/{o}/invitations` | `administration/1` | idem | adresse, rôle, statut (`pending`, `accepted`, `expired`), dates, auteur ; 200 au plus ; **jamais le jeton** ; note « ne peut pas être révoquée » |
| `GET /api/admin/organizations/{o}/activity?limit≤200` | `administration/1` | idem | événements traduits (invitation créée ou acceptée, rôle modifié, accès retiré, espace créé ou supprimé, fermetures, réglages de commande, autorisation d'entraînement, version publiée ou réactivée, entraînement demandé), acteur et cible par leur nom (« ancien membre », « espace supprimé ou non rattaché »), résultat, `other_operations` ; note « journal non signé : pas une preuve infalsifiable » |

## 3. Matrice des droits (`droits/1`)

Source unique : `src/serve/permissions.py`. Les rôles sont dérivés de `auth.ACTION_ROLES` (aucune liste recopiée).
Tests : `test_matrix_routes_exist_and_match_server_dependencies` (chaque route citée existe et sa dépendance FastAPI
correspond à l'action), `test_displayed_permission_equals_server_answer` (par rôle : permission affichée = réponse
réelle, refus = 403), recette transversale (étapes 7, 9, 13).

| Fonction | Lecteur | Analyste | Administrateur | Périmètre | Écriture | Protection serveur |
|---|---|---|---|---|---|---|
| Ventes, synthèse, analyses, prévisions, stocks (lecture) | oui | oui | oui | organisation → tous ses espaces | non | `_require_workspace_read` |
| Vues d'analyse personnelles | oui | oui | oui | utilisateur × organisation × espace | oui (les siennes) | propriétaire + liste blanche de paramètres |
| Exporter (CSV) | — | oui | oui | espace | non | `export` |
| Déposer, décider des anomalies, publier une version | — | oui | oui | espace | oui | `write` + transaction et verrou de publication |
| Autoriser l'entraînement, lancer ou annuler | — | oui | oui | espace | oui | `write` / `train`, autorisation liée à la version |
| Plan de promotions, jours de fermeture, cycle de commande | — | oui | oui | espace | oui | `write` (`_require_training_idle` pour le calendrier) |
| Saisir l'inventaire, recalculer, simuler, déclarer une décision | — | oui | oui | espace | oui | `write` / `simulate` |
| Mise en service d'un modèle | — | — | — | — | aucune commande | à la publication de l'entraînement |
| Membres, invitations, activité, créer un espace | — | — | oui | organisation | oui (sauf activité) | `require_organization_admin` |
| Supprimer un espace | — | — | oui | espace | oui | `delete` + saisie du nom |
| Créer une organisation | — | — | — | plateforme | oui | administrateur de plateforme |

Notes publiées avec la matrice : un bouton masqué ou désactivé n'est pas une protection ; un rôle s'applique à tous
les espaces de l'organisation (aucun droit propre à un espace) ; la démonstration est en lecture seule.

## 4. Écritures M02 utilisées (inchangées)

| Action dans l'interface | Route | Règles serveur vérifiées par les tests L09 |
|---|---|---|
| Changer mon mot de passe | `POST /api/auth/change-password` | mot de passe actuel exigé ; 12 à 128 caractères ; toutes les sessions supprimées puis une nouvelle créée. **Aucune limitation de débit** (risque, `DECISION_CAPACITES_ABSENTES_L09.md`) |
| Inviter | `POST /api/security/organizations/{o}/invitations` | lien renvoyé une seule fois, `delivery: "manual"`, 72 h ; déjà membre → 409 ; rôle invalide → 422 ; invitation répétée acceptée (deux invitations) |
| Accepter une invitation | `POST /api/auth/invitations/accept` | usage unique (second usage 400) |
| Changer un rôle | `PATCH /api/security/organizations/{o}/members/{u}` | dernier administrateur → 409 ; sessions de la personne supprimées ; CSRF 403 |
| Retirer un accès | `DELETE /api/security/organizations/{o}/members/{u}` | dernier administrateur → 409 ; sessions supprimées ; compte conservé |
| Créer un espace | `POST /api/spaces` | administrateur de l'organisation |
| Déclarer une fermeture | `PUT /api/spaces/{s}/calendar` | `known_since` et `source` obligatoires ; aucun entraînement en cours |

Avant l'envoi d'un changement de rôle ou d'un retrait, l'interface relit la liste des membres : si la personne a
changé entre-temps, rien n'est envoyé (« modifié ou retiré entre-temps »). Le récapitulatif nomme la personne, les deux
rôles et l'organisation (« Marie passera du rôle Analyste au rôle Lecteur dans l'organisation « X ». »), les droits
gagnés ou perdus (tirés de la matrice) et la fermeture des sessions.

## 5. Capacités déclarées absentes (`capabilities`)

`change_password: true`, `forgotten_password: false`, `admin_password_reset: false`, `session_list: false`,
`sign_out_everywhere: "via_password_change"`, `profile_edit: false`. L'interface les affiche comme « non disponible
dans cette version », sans bouton inactif qui suggérerait le contraire.

## 6. Stockage du navigateur

`localStorage` : `horizon.theme` (absent = réglage du système), `horizon.mode`, `horizon.single_keys`,
`horizon.horizon`, `horizon.space` (retiré à la déconnexion). `sessionStorage` : `horizon.recent.*` (purgés à la
déconnexion), `horizon.stkReturn`. Aucun mot de passe, jeton, donnée commerciale ni réponse d'API (recette B17).

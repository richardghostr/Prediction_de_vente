# Décision M06-L09 : capacités de compte et d'administration absentes (01/01/2027)

Statut : **adoptée** (D-M06-96). L09 présente ce que M02 sait faire et déclare le reste « non disponible dans cette
version ». Aucune architecture d'authentification n'est ajoutée sans autorisation distincte du propriétaire. UX-26
reste **partiellement ouvert**.

## 1. Mot de passe : cinq situations distinctes

| Situation | État | Ce que l'interface dit ou fait |
|---|---|---|
| Changement authentifié | **disponible** (M02, `POST /api/auth/change-password`) | mot de passe actuel exigé, 12 à 128 caractères, confirmation vérifiée avant envoi, champs vidés après envoi, `autocomplete` `current-password` / `new-password`. Message : sessions des autres appareils ou navigateurs fermées (les onglets d'un même navigateur partagent la session) |
| Mot de passe oublié | **absent** (PASSWORD-RESET, M02) | « aucune récupération en libre-service ; l'exploitant de la plateforme peut réinitialiser un mot de passe depuis la console du serveur » ; aucun lien, aucun formulaire |
| Réinitialisation par un administrateur | **absente dans l'interface** | seule la commande `reset-password` sur la console de l'hôte existe ; elle n'est ni exposée ni imitée |
| Invitation | **disponible** | lien à usage unique de 72 h, affiché une seule fois à l'auteur ; « Horizon n'a envoyé aucun message » |
| Activation | **disponible** (acceptation de l'invitation) | le nouveau membre choisit son nom et son mot de passe ; second usage refusé |

Non ajoutés, conformément à la mission : réinitialisation non authentifiée, mot de passe provisoire visible par un
administrateur, question secrète, envoi de mot de passe par email, jeton improvisé, stockage local de mot de passe,
contournement de session.

## 2. Autres capacités absentes

| Capacité | Pourquoi elle n'est pas livrée | Proposition (lot à autoriser) |
|---|---|---|
| ~~Révocation d'une invitation~~ | **livrée en M06-L09-SEC** (`POST …/invitations/{id}/revoke`, statut `revoked`, audit) | — |
| Liste des sessions, déconnexion d'un appareil | aucune route ; le jeton n'est stocké qu'haché | liste (début, dernière activité, appareil déclaré) sans empreinte ; « se déconnecter partout » = changement de mot de passe aujourd'hui |
| Modification du profil (nom affiché) | aucune route | `PATCH /api/auth/me` limité au nom affiché |
| Renommage d'un espace | aucune route | route d'écriture dédiée, audit, sans toucher au slug |
| Partage de vues enregistrées | exigerait un modèle de droits par vue (nouvelle architecture) | vues partagées en lecture dans une organisation, propriétaire seul modificateur ; reporté |
| Édition de `forecasting.zero_rule` (Z1) | aucun contrat d'administration ; réglage scientifique M04 | lecture seule (« non modifiable ici ») |

## 3. Risques constatés (M02, non corrigés en L09 ; **corrigés en M06-L09-SEC**, voir `RAPPORT_L09_SEC.md`)

1. **[Corrigé L09-SEC, SEC-B]** **Aucune limitation de débit sur `change-password`** : une session volée peut tenter des mots de passe actuels sans
   frein. Proposition : même limiteur que la connexion, par utilisateur. Dépend de M02.
2. **[Corrigé L09-SEC, SEC-A]** **Défaut `POST /api/security/workspaces/{slug}/assign`** (administrateur de plateforme, non utilisé par
   l'interface) : l'appel `_audit(..., workspace_slug=...)` (`src/security/api.py:272`) vise un paramètre
   inexistant. Le rattachement est appliqué, puis la route répond **500** (`TypeError`) et **aucun événement d'audit**
   n'est écrit. Constaté par un test jetable (non versionné). Correction proposée : ajouter `workspace_slug` à
   `_audit` et le transmettre à `auth.audit_event`, avec un test. `src/security` étant hors périmètre de L09, la
   correction attend une autorisation (branche `fix/…`).
3. **[Corrigé L09-SEC, SEC-D : 3,2 s → 0,52 s à 1 000 espaces]** `GET /api/spaces` relit chaque espace visible (`auth.accessible_spaces`) : 3,9 s pour un compte de 1 110 espaces
   (fixture Perf L09). L09 ne relit plus cette liste dans l'administration ; la coquille la lit encore une fois à
   l'ouverture (UX-76).

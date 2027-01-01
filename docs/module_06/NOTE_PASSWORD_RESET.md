# Note préparatoire — futur lot PASSWORD-RESET (M06-L09-SEC, 01/01/2027)

Note seulement : **rien n'est implémenté**. Le lot PASSWORD-RESET (réserve M02) exige une autorisation distincte.

## 1. État actuel (vérifié au SHA de L09-SEC)

- Changement authentifié : `POST /api/auth/change-password` (mot de passe actuel exigé, 5 échecs / 15 min par compte
  depuis L09-SEC, toutes les sessions fermées, nouvelle session émise).
- Réinitialisation : uniquement `python -m src.security.cli reset-password` sur la console de l'hôte
  (`auth.reset_user_password`, sessions supprimées). Ni route HTTP, ni interface.
- Aucun service d'envoi de message (ni SMTP, ni fournisseur). Aucune adresse n'est vérifiée.

## 2. Prérequis avant tout développement

1. **Canal de remise** : décision du propriétaire entre (a) lien remis hors ligne par un administrateur (même modèle
   que les invitations, sans envoi) et (b) envoi d'email, qui suppose un fournisseur, ses secrets hors Git, une
   adresse vérifiée et une politique anti-abus. (b) est une **nouvelle architecture**, à autoriser à part.
2. **Jeton** : aléatoire ≥ 256 bits, stocké **haché** seulement (comme `auth_sessions` et `invitations`), usage unique,
   durée courte (≤ 1 h proposée), invalidé par tout changement de mot de passe et par la désactivation du compte.
3. **Stockage** : table additive (schéma d'identité v3), migration testée sur copie synthétique comme v2 ; aucune
   modification des tables existantes.
4. **Réponses uniformes** : une demande pour une adresse inconnue répond comme une adresse connue (pas d'énumération).
5. **Limitation** : par adresse demandée et par compte, sur `auth_attempts` (même mécanisme que la connexion et SEC-B).
6. **Sessions** : à la réinitialisation, toutes les sessions du compte sont supprimées (comme `reset_user_password`).
7. **Audit** : demande, émission et usage tracés dans la même transaction que l'effet (`_insert_audit`, SEC-A), sans
   jeton ni empreinte.
8. **Réinitialisation par un administrateur** : droit à définir (administrateur d'organisation ou de plateforme
   seulement ?) ; un administrateur d'organisation ne doit pas pouvoir prendre le contrôle d'un compte membre de
   plusieurs organisations. Décision du propriétaire requise.
9. **Exposition** : aucune mise en ligne tant que SEC-06 et SEC-07 restent ouverts (HTTPS, proxy, domaine).
10. **Tests** : horloge contrôlée (expiration exacte), concurrence (deux usages simultanés → un seul succès),
    énumération, journaux sans secret.

## 3. Hors de ce futur lot

MFA, SSO, authentification externe, changement d'algorithme de hachage (Argon2id conservé).

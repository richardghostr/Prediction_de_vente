# Planche des captures M06-L09-SEC (01/01/2027)

Instance QA isolée (port 8061, comptes et organisations synthétiques). Les liens d'invitation sont masqués sur les
captures. Produites par `tests/e2e/recette_m06_l09_sec.mjs` (Edge sans interface).

| Capture | Ce qu'elle montre |
|---|---|
| [01-invitations-en-attente.png](01-invitations-en-attente.png) | Invitations en attente d'abord, échéance, recherche, pagination, action « Révoquer l'invitation » ; bandeau de périmètre de l'organisation |
| [02-confirmation-revocation.png](02-confirmation-revocation.png) | Confirmation nommant destinataire, organisation et rôle prévu ; focus sur « Annuler » |
| [03-historique-revoquees.png](03-historique-revoquees.png) | Historique repliable filtré sur les révoquées, auteur et date |
| [04-lien-revoque-refuse.png](04-lien-revoque-refuse.png) | Lien d'une invitation révoquée ouvert dans un autre navigateur : refus expliqué, aucun compte créé |
| [05-second-onglet-deja-revoquee.png](05-second-onglet-deja-revoquee.png) | Second onglet à liste périmée : « Cette invitation est déjà révoquée », liste relue |
| [06-mot-de-passe-limite.png](06-mot-de-passe-limite.png) | Changement de mot de passe limité : délai en minutes, session conservée |
| [07-dernier-administrateur.png](07-dernier-administrateur.png) | Explication « dernier administrateur actif » dans la ligne du membre |
| [08-mobile-invitations.png](08-mobile-invitations.png) | Invitations à 390 px, sans débordement |
| [09-mobile-revocation.png](09-mobile-revocation.png) | Confirmation de révocation à 390 px |
| [10-revocation-theme-sombre.png](10-revocation-theme-sombre.png) | Confirmation en thème sombre |
| [11-compte-perimetre.png](11-compte-perimetre.png) | Mon compte : périmètre « votre compte personnel », sans magasin ni date de ventes |

Données associées : `recette_navigateur_sec.json` (11/11), `recette_transversale_sec.json` (17/17 + 7/7),
`ux76_mesures.json` (UX-76), `audit_l09sec_*.json` (accessibilité).

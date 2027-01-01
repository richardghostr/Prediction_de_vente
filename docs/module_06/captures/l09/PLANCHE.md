# Planche M06-L09 : compte, préférences, administration (et correction L08)

Conditions :
- instance QA isolée (port 8061, `HORIZON_TODAY=2025-08-23`), Edge sans interface ;
- comptes synthétiques (`example.invalid`) et espace « Recette L08 centre de données » (graine d'interface 6408).

Captures produites par `node tests/e2e/captures_m06_l09.mjs 8061 <creds> docs/module_06/captures/l09`, sans erreur
JavaScript, puis relues. Fenêtre 1 366 × 900, sauf mention. Les captures à 390 px sont des pages entières.
- Le lien d'invitation est **remplacé dans la page par un texte masqué avant la capture** (05).
- Aucune fenêtre n'est confirmée.
- Seule l'invitation d'une adresse synthétique a été créée : elle n'a été transmise à personne.

Liens fixés au SHA `5642e6e` :

| # | Vue | Fichier | À observer |
|---|---|---|---|
| 1 | Mon compte, profil | [01-profil.png](https://github.com/richardghostr/Prediction_de_vente/blob/5642e6e/docs/module_06/captures/l09/01-profil.png) | informations réelles seulement, organisations et rôles, organisation active |
| 2 | Préférences | [02-preferences.png](https://github.com/richardghostr/Prediction_de_vente/blob/5642e6e/docs/module_06/captures/l09/02-preferences.png) | thème clair, sombre ou système ; mode ; raccourcis ; animations (réglage du système) ; « Ce que ce navigateur retient » |
| 3 | Organisation | [03-organisation.png](https://github.com/richardghostr/Prediction_de_vente/blob/5642e6e/docs/module_06/captures/l09/03-organisation.png) | comptes réels (membres par rôle, invitations, espaces), règles, sélecteur d'organisation |
| 4 | Membres et accès | [04-membres.png](https://github.com/richardghostr/Prediction_de_vente/blob/5642e6e/docs/module_06/captures/l09/04-membres.png) | recherche, filtres, actions nommées ; compte distinct de l'appartenance |
| 5 | Invitation créée | [05-invitation.png](https://github.com/richardghostr/Prediction_de_vente/blob/5642e6e/docs/module_06/captures/l09/05-invitation.png) | lien affiché une fois (**masqué**), « aucun message envoyé », statuts réels, « ne peut pas être révoquée » |
| 6 | Changement de rôle | [06-changement-role.png](https://github.com/richardghostr/Prediction_de_vente/blob/5642e6e/docs/module_06/captures/l09/06-changement-role.png) | « X passera du rôle Lecteur au rôle Analyste dans l'organisation « … » », droits gagnés, sessions fermées |
| 7 | Retrait d'accès | [07-retrait-acces.png](https://github.com/richardghostr/Prediction_de_vente/blob/5642e6e/docs/module_06/captures/l09/07-retrait-acces.png) | cible nommée, compte conservé, focus sur « Annuler » |
| 8 | Droits par rôle | [08-matrice-droits.png](https://github.com/richardghostr/Prediction_de_vente/blob/5642e6e/docs/module_06/captures/l09/08-matrice-droits.png) | matrice publiée par le serveur, rôle courant, « un bouton désactivé n'est pas une protection » |
| 9 | Espaces de travail | [09-espaces.png](https://github.com/richardghostr/Prediction_de_vente/blob/5642e6e/docs/module_06/captures/l09/09-espaces.png) | état lu sans calcul, ancienneté, modèle, lots de stock, pagination |
| 10 | Calendrier d'ouverture | [10-calendrier.png](https://github.com/richardghostr/Prediction_de_vente/blob/5642e6e/docs/module_06/captures/l09/10-calendrier.png) | déclaration datée (`known_since`, source), conséquences, livraisons distinctes, Z1 non modifiable |
| 11 | Confirmation sensible | [11-confirmation-sensible.png](https://github.com/richardghostr/Prediction_de_vente/blob/5642e6e/docs/module_06/captures/l09/11-confirmation-sensible.png) | son propre rôle, dernier administrateur : refus annoncé avant envoi (le serveur répond aussi 409) |
| 12 | Erreur métier | [12-erreur-metier.png](https://github.com/richardghostr/Prediction_de_vente/blob/5642e6e/docs/module_06/captures/l09/12-erreur-metier.png) | invitation d'un membre existant : message en français (409 M02 traduit) |
| 13 | Membres à 390 px | [13-mobile-membres.png](https://github.com/richardghostr/Prediction_de_vente/blob/5642e6e/docs/module_06/captures/l09/13-mobile-membres.png) | tableaux empilés, libellés par valeur, aucune colonne masquée |
| 14 | Activité, thème sombre | [14-theme-sombre-activite.png](https://github.com/richardghostr/Prediction_de_vente/blob/5642e6e/docs/module_06/captures/l09/14-theme-sombre-activite.png) | actions traduites, acteurs par leur nom, « journal non signé » |
| 15 | Correction L08 : import à 390 px | [15-correction-l08-import-mobile.png](https://github.com/richardghostr/Prediction_de_vente/blob/5642e6e/docs/module_06/captures/l09/15-correction-l08-import-mobile.png) | tableau des tables empilé, sections dépliables, rien d'indispensable masqué (remplace `l08/04-importer-mobile.png`) |

Rapports associés :
- `recette_m06_l09.json` (navigateur, 18/18) ;
- `recette_transversale_l09.json` (HTTP, 17/17 étapes et 9/9 contrôles) ;
- `perf_l09.json` (mesures) ;
- audits `audit_l09_*.json`.

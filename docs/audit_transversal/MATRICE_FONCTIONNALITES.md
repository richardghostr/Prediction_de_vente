# Matrice des fonctionnalités

Date : 02/01/2027, `main` `fc2ec51`. « Prévu » vient de `README_REFONTE.md`.
Testé = tests ou recettes cités dans les rapports de module. **Réel** = essayé sur une vraie entreprise ou par un vrai
utilisateur.

| Fonction | Module | Disponible | Testé | Réel | Ce qui manque |
|---|---|---|---|---|---|
| File d'entraînement, annulation, reprise | 01 | oui | oui | usage local du propriétaire | limite par organisation |
| Modèle précédent conservé après un échec | 01 | oui pour les prévisions | oui | non | cohérence côté stocks (TRV-02) |
| Comptes, organisations, rôles | 02 | oui | oui | usage local | — |
| Isolation entre organisations | 02 | oui | 928/928 | non | rattachement après suppression (TRV-03) |
| Invitations et révocation | 02 | oui | oui | non | envoi par courriel |
| Réinitialisation du mot de passe | 02 | console locale | oui | non | parcours en ligne |
| Import CSV, XLSX, ZIP | 03 | oui, 1 million de lignes au plus | oui | usage local | XLSX volumineux lent |
| Correspondance des colonnes | 03 | oui | jeu séparé figé | non | fichiers réels variés |
| Contrôle qualité et quarantaine | 03 | oui | oui | non | — |
| Versions, lignée, retour arrière des données | 03 | oui | oui | non | purge réelle |
| Connecteurs planifiés (ERP) | 03 / 07 | **non** | — | — | besoin à confirmer |
| Prévision 7, 14, 28, 56 jours | 04 | selon l'historique | oui | deux jeux publics, en développement | validation finale réelle |
| Prévision 90 jours | 04 | calculable, non proposée à l'écran | partiel | non | preuve de qualité |
| Intervalles | 04 | oui, sinon abstention | oui | couverture trop large sur un jeu réel | historiques courts |
| Nouveaux produits | 04 | repli déclaré ou abstention | oui | non | données comparables |
| Calendrier d'activité | 04 | oui | oui | un jeu public | prise en compte par les stocks (TRV-01) |
| Promotions | 04 / 05 | plan connu lu ; effet non chiffré côté stock | oui | non | preuve d'effet |
| Suivi de la qualité des prévisions | 04 | oui | oui | non | alerte envoyée à quelqu'un |
| Projection de stock | 05 | oui | oui | non | — |
| Recommandations A / B / C | 05 | oui, **conditionnelles** | oui | non | politique validée |
| Périssables, pièces de rechange | 05 | pas de politique recommandable | oui | non | données et protocole dédiés |
| Commande automatique | 05 | **non, volontairement** | oui | — | — |
| Journal des décisions | 05 | oui | oui | non | purge ou archivage planifié |
| Synthèse, prévisions, stocks, données | 06 | oui | 474/474 | **aucun utilisateur** | essai réel |
| Analyses des ventes, vues enregistrées | 06 | oui | oui | non | sauvegarde en ligne des vues (TRV-04) |
| Référentiel produits | 06 | oui | oui | non | — |
| Accessibilité | 06 | contrôles automatiques | 49/49 | aucun lecteur d'écran | essai NVDA |
| Firefox, Safari | 06 | non vérifié | non | non | recette courte |
| Registre de modèles, retour arrière | 07 | partiel : runs datés | partiel | — | pointeur, statut, retour arrière |
| Surveillance et alertes techniques | 07 | état de santé seulement | oui | — | tout le reste |
| Sauvegarde planifiée | 07 | **non** | — | — | planification, copie externe |
| API versionnée et documentée | 07 | **non** | — | — | à faire avant un client externe |
| Environnement de préproduction | 07 | **non** | — | — | hébergement, HTTPS |
| Assistant IA | 07, facultatif | **non** | — | — | non recommandé à ce stade |

# Feuille de route priorisée

Date : 02/01/2027. Proposition : chaque étape attend une autorisation du propriétaire. Identifiants :
[REGISTRE_RISQUES_TRANSVERSAL.md](REGISTRE_RISQUES_TRANSVERSAL.md).

## 1. Ordre recommandé

| Rang | Mission | Pourquoi à ce rang | Taille |
|---|---|---|---|
| 1 | **Lot correctif A** : TRV-01, 02, 03, 04 | petits défauts ; deux peuvent fausser une décision de stock, et M07 bâtirait dessus | M |
| 1 bis | **Réglages GitHub** par le propriétaire : TRV-05, TRV-28 | quelques réglages, aucun code | S |
| 2 | **Essai avec 5 utilisateurs** sur données synthétiques | le protocole est prêt ; ses résultats peuvent changer la suite | M |
| 3 | **M07 L00 à L03, et L05** | retour arrière, sauvegarde et alertes sont nécessaires à un pilote | plusieurs lots M |
| 4 | **Recherche d'une entreprise pilote** et accord sur les données | lève le doute principal ; délai non maîtrisé, à lancer pendant le rang 3 | — |
| 5 | **Validation réelle de M04**, selon le protocole gelé | à faire quand le code est stable, car l'ouverture est unique | L |
| 6 | **M07-L04**, réentraînement contrôlé | utile quand des données réelles arrivent régulièrement | M |
| 7 | **Consolidation de M05** : grand catalogue, délais variables | dépend de la qualité réelle de M04 | L |
| 8 | **UX-59** | confort à grand volume ; avancé si le pilote dépasse 5 000 références | M |
| 9 | **M07-L07**, préproduction, SEC-06 et SEC-07 | seulement si une exposition est décidée | L |

## 2. Comparaison des six pistes demandées

| Piste | Utilité immédiate | Risque réduit | Coût | Conclusion |
|---|---|---|---|---|
| Sécurité M02 (TRV-03, GitHub) | forte | fort | faible | **en premier** |
| Validation utilisateur | forte | fort, sur la compréhension | faible | **très tôt** |
| M07 | forte pour l'exploitation | fort | moyen | **ensuite, par petits lots** |
| Validation réelle M04 | forte | le plus fort sur la valeur | dépend d'un tiers | **préparer maintenant, exécuter plus tard** |
| Consolidation M05 | moyenne | moyen | élevé | **après M04** |
| UX-59 | faible aux volumes actuels | faible | moyen | **à la demande** |

## 3. Contenu du lot correctif A

| Défaut | Changement minimal | Preuve attendue |
|---|---|---|
| TRV-01 | empreinte de `settings.yaml` dans la fraîcheur et dans l'identifiant du jeu | modification du calendrier, d'une exclusion et de Z1 → « périmée » ; recalcul → nouvel identifiant ; rien de modifié → même jeu |
| TRV-02 | une seule fonction de choix du run | run validé non publié → prévisions et stocks gardent le même modèle |
| TRV-03 | retrait du rattachement à la suppression ; nettoyage si l'association échoue | deux organisations, même nom : aucune trace de l'une chez l'autre |
| TRV-04 | inclure les vues, ou supprimer l'outil en ligne | sauvegarde puis restauration avec une vue |

Pour TRV-01, les jeux déjà publiés peuvent devenir périmés : c'est l'effet voulu, à annoncer à l'utilisateur. Pour
TRV-03, prévoir un inventaire en lecture seule des rattachements orphelins existants avant tout nettoyage.

## 4. Conditions d'un pilote commercial

Pilote **accompagné** : une entreprise, une installation locale, décision humaine, aucune commande automatique.

- [ ] Lot A terminé et fusionné, CI verte.
- [ ] M07 L01 à L03 : retour arrière, sauvegarde externe restaurée une fois, alertes.
- [ ] Cinq séances utilisateurs ; les niveaux A, B et C compris sans aide.
- [ ] Accord écrit sur les données, leur durée de conservation et leur suppression.
- [ ] Critères d'entrée proposés : au moins un an d'historique, 1 000 références au plus, stock et délais connus.
- [ ] Mesure préalable sur ces données : erreur, biais, part A/B/C, temps et mémoire.
- [ ] Comparaison prévue avec la méthode actuelle de l'entreprise, critères écrits avant le début.
- [ ] Aucune promesse chiffrée de gain.

**État actuel : non prêt.**

## 5. Conditions d'une exposition publique

- [ ] Toutes les conditions du pilote, et ses résultats lus.
- [ ] SEC-06 et SEC-07 évalués en préproduction sur des mesures réelles.
- [ ] Réinitialisation du mot de passe en ligne ; limites par organisation.
- [ ] Audit de dépendances actif, image identifiée, retour arrière essayé.
- [ ] Revue de sécurité indépendante ; règles de conservation des données appliquées.

**État actuel : NO GO.** Aucun déploiement n'est autorisé.

## 6. Ce qu'il ne faut pas faire maintenant

- Ajouter un modèle, un serveur de suivi, PostgreSQL ou Kubernetes.
- Réécrire les grandes fonctions de M03 sans lot fonctionnel.
- Abaisser un seuil de M05 pour obtenir plus de recommandations A.
- Ouvrir un jeu final pour « voir ».
- Commander automatiquement.

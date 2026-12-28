# Matrice des profils non qualifiés — M05-L09-A

Statut : audit, sans nouvelle optimisation scientifique. Sources : `RAPPORT_L08_B.md` §5 (verdicts mesurés sur
52001-52020, moteur simplifié), `REGISTRE_DEFAUTS_STOCK.md` (STK-14 à STK-21), `RAPPORT_L09.md` §2 (transfert
vers le véritable M04, graines de développement 50594-50596).

> **Avertissement permanent.** Compléter un formulaire rend un calcul *possible* ; cela ne produit jamais
> automatiquement une recommandation A. Pour tous les profils ci-dessous sauf le supermarché, aucune politique
> n'est qualifiée : même avec des données complètes, Horizon propose au mieux une **simulation sous hypothèses (B)**
> ou demande une **décision humaine (C)**. Lever ces limites exige des travaux scientifiques (dernière colonne),
> pas une saisie.

| Profil | Informations en général disponibles | Informations manquantes typiques | Blocages scientifiques | Blocages opérationnels | Simulation possible | Actions de l'utilisateur | Travaux scientifiques nécessaires |
|---|---|---|---|---|---|---|---|
| **Supermarché** (ventes régulières, livraisons hebdomadaires) | ventes quotidiennes, relevés de stock, délais nominaux, conditionnement | commandes ouvertes complètes, calendrier de livraison, coûts | H_F0 conservée **au niveau expérimental** seulement (L08-B) ; transfert vers M04 réel : voir `RAPPORT_L09.md` §2 ; STK-14 (les A exécutables sont surtout « aucune commande »), STK-15 (censure) | réglages de commande à déclarer ; relevé récent obligatoire ; fournisseur unique ou déclaré | oui (projection, quantité, délai, retard, conditionnement, stock minimal) | déclarer réglages, relevés, délais, contraintes ; vérifier chaque A avant commande | validation indépendante sur graines finales (non ouvertes) ; données réelles ; correction STK-14/15 |
| **E-commerce** (promotions, ruptures fréquentes, manques) | ventes, promotions planifiées, stock disponible | historique de ruptures (censure), réservations, délais observés | verdict L08-B **données insuffisantes** : couverture par cycle 0,833 < 0,85, 16/20 graines évaluables ; censure non corrigée (STK-15) | ventes perdues non observées ; promotions non connues à l'origine = 0 | oui, niveau B | importer les relevés quotidiens et les promotions planifiées ; déclarer le mode de rupture | méthode de correction de la censure ; campagne dédiée avec plus de cycles évaluables |
| **Réseau** (plusieurs magasins, même fournisseur) | ventes par magasin, relevés par magasin | répartition du stock central, transferts entre magasins | **aucune politique recommandable** (aucun cycle évaluable, 0 A positive) ; G1 jamais qualifié (STK-17) | aucune table de transferts dans le contrat ; pas d'allocation entre magasins | oui, par magasin isolé (B) | importer les relevés de chaque magasin ; déclarer le calendrier de livraison | modèle multi-échelon (allocation, transferts) ; nouvelle campagne |
| **Fournisseur variable** (délais dispersés) | commandes et réceptions datées | délais observés en nombre suffisant (≥ 5 par fournisseur pour décrire la variabilité) | **aucune politique recommandable** ; 100 % C `etalonnage_heterogene` (STK-21) ; G1 inaccessible | délai nominal souvent faux ; réceptions partielles fréquentes | oui (délai et retard en hypothèses) | importer commandes **et** réceptions pour mesurer les délais ; ne pas saisir un délai moyen inventé | protection sous délai aléatoire étalonné ; campagne dédiée |
| **Périssables** (durée de vie courte) | ventes, lots et dates de péremption | durée de vie par lot, pertes déclarées | **aucune politique recommandable** : satisfaction 0,88 < 0,95 ; la référence **augmente le gaspillage** (+7 unités en moyenne) ; péremption non traitée par les politiques (STK-18) | lots rarement suivis ; démarque non importée | partielle : rupture oui, **gaspillage non calculé** (affiché « non calculable ») | importer les lots et dates de péremption ; suivre la démarque | politique avec âge du stock (FIFO, durée de vie) ; critère de gaspillage pré-enregistré |
| **Pièces** (demande rare et irrégulière) | ventes intermittentes, conditionnement | coûts de rupture et de possession, historique long | **aucune politique recommandable + revue humaine obligatoire** : satisfaction 0,727 ; prévision intermittente faible (Croston/SBA/TSB rejetés en M04) ; reprise après absence non qualifiée (STK-16, Z1) | coût inconnu = inconnu (jamais 0) | oui, niveau B, avec avertissement Z1 « une longue absence de vente ne prouve pas l'arrêt » | déclarer les coûts ; vérifier humainement chaque commande | modèle de demande intermittente qualifié ; politique (s, S) pour faible volume |
| **Historique court** (< 1 an, nouvelle entreprise ou produit) | quelques semaines de ventes | année de contrôle (365 j) pour l'étalonnage | étalonnage M05 impossible sans année de contrôle (STK-19) ; M04 : ETS exige ≥ 56 jours observés | sélection M04 sur peu d'origines | oui, niveau B ou C | continuer d'importer les ventes ; déclarer stock et délais dès maintenant | règles de démarrage à froid ; transfert entre produits proches (non engagé) |

## Lecture

- « Simulation possible » signifie que le simulateur de la fiche produit projette le stock sous les hypothèses
  saisies ; il ne qualifie aucune politique et n'écrit aucune donnée.
- Les colonnes « actions de l'utilisateur » sont reprises par la vue **Préparation des données** (motifs,
  effectifs, formulaire, action suivante), avec la mention « ne garantit pas une A ».
- Aucun profil n'est reclassé par cette matrice : les verdicts L08-B restent ceux du propriétaire.

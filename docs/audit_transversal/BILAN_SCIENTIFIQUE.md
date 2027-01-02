# Bilan scientifique des modules 04 et 05

Date : 02/01/2027. Aucune campagne lancée, aucune graine ouverte, aucun seuil ni verdict modifié. Chaque chiffre
vient du rapport cité.

Sigles : WAPE = erreur totale rapportée aux ventes totales (0,10 = 10 %) ; biais = tendance à prévoir trop (+) ou pas
assez (−) ; T0 = règle de secours seule ; T1 et T2 = Horizon plus secours, avec prévision simplifiée puis réelle.

## 1. Ce qui est démontré, et ce qui ne l'est pas

| Énoncé | Statut | Source |
|---|---|---|
| Sur données synthétiques, M04 fait un peu mieux que l'ancien moteur : 0,0925 contre 0,0948 (historique long), 0,0998 contre 0,1088 (court) | **Démontré en moyenne**, gain inégal : sur historique court, 2 graines sur 5 seulement | `module_04/RAPPORT_L11.md` §4-5 |
| M04 satisfait tous ses critères | **Réfuté** : 7 sur 9. Échecs : profil saison et tendance (1,053 pour 1,05 permis) ; intervalles sur historique court | même rapport |
| M04 bat une règle simple sur deux jeux publics réels | **Observé en développement** : −11,5 % et −28,7 % d'erreur. Pas une validation finale | `module_04/RAPPORT_CONSOLIDATION_COMPLEMENTAIRE.md` §6.3 |
| M04 est nettement meilleur que l'ancien moteur sur données réelles | **Non démontré** : −0,4 % et −4,3 % | même rapport |
| M04 est fiable sur une entreprise réelle | **Non vérifié** | L15 et jeux réels finaux non ouverts |
| Le transfert M04 → M05 est validé | **Non démontré** : échec d'une règle sur une graine | `module_05/SYNTHESE_VALIDATION.md` §2 |
| Une politique de stock est recommandable partout | **Non** : aucune recommandation globale | `module_05/RAPPORT_L08_B.md`, `RAPPORT_L11_BIS.md` |
| Horizon réduit le stock sans risque | **Non démontré** : stock plus bas, mais plus de ruptures que le secours seul | même synthèse |

## 2. Module 04 — points d'attention

| Sujet | Constat | Conséquence pratique |
|---|---|---|
| Généralisation | erreur ≈ 0,09 sur données synthétiques, 0,449 et 0,912 sur les deux jeux réels | ne jamais annoncer la précision synthétique à un client |
| Ventes intermittentes | erreur 0,41 à 0,61 en synthétique ; 0,85 sur Iowa | décider à la semaine ou au mois, pas au jour |
| Historique court | intervalles en abstention ; horizons longs non évalués | demander au moins un an d'historique pour un pilote |
| Biais | −11,5 % et −36,6 % sur les jeux réels ; trois corrections essayées et rejetées | risque de sous-commande ; afficher le biais par espace |
| Saisonnalité | échec faible mais réel sur le profil « saison et tendance » (ML-46) | comparer toujours au même jour de la semaine |
| Promotions | sans plan, prévisions trop basses de 40 à 50 % ces jours-là (`RAPPORT_L02.md`) | collecter les plans ; aucun effet causal revendiqué |
| Intervalles | 84,6 % pour 80 % en synthétique long ; 97,9 % sur Iowa ; 74,6 % sur un scénario e-commerce | trop larges ou trop étroits selon l'activité |
| Nouveau produit | repli par produit ou abstention, jamais un zéro caché | comportement sain, précision non prouvée |
| Alerte de suivi | le seuil tient compte du bruit | l'absence d'alerte ne prouve pas la stabilité |

Iowa décrit des commandes de magasins à un distributeur, pas une demande de consommateurs. Ses chiffres ne se
transposent pas tels quels à un supermarché.

## 3. Module 05 — points d'attention

| Sujet | Constat |
|---|---|
| Secours | environ **64 % des unités** de T2 viennent du secours. Le résultat est celui du couple, jamais d'Horizon seul |
| Service | le secours seul garde le meilleur service : 0,1 jour de rupture contre 5,8 pour T2, au prix de plus de stock (312 contre 239 unités) |
| Coûts | 14 224, 12 653 puis 12 153 EUR **hypothétiques** pour T0, T1, T2 : descriptifs, sans règle de jugement |
| Modèle actif | `weekday_mean` partout dans la campagne de transfert. Elle ne dit donc rien de LightGBM dans les stocks |
| Modèles à état | reconstitués seulement si la cadence de réentraînement est déclarée ; sinon niveau C (STK-19) |
| Grand catalogue | au banc : 65 A sur 100 références, mais **0 A sur 500 et sur 1 000** (STK-22) |
| Délais variables | aucune décision A à délais variables dans les campagnes (STK-21) |
| Périssables | aucune politique ; les pertes ne sont pas dans les coûts comparés (STK-18) |
| Promotions | une référence touchée passe de A à B, sans quantité corrigée |
| Ruptures passées | elles dégradent ensuite la confiance (STK-15) et la mesure même de la demande (STK-07) |

Le résultat sur grand catalogue mérite le plus d'attention commerciale. L'abstention est honnête, mais au banc 93 %
des références sont de niveau C à 1 000 références : l'outil n'y apporte pas encore d'aide à la commande. Ce banc
mesure la performance sur des données synthétiques ; la part réelle dépendra du catalogue.

## 4. Hypothèses encore ouvertes

Aucune n'est vérifiée. Chacune exigerait un protocole écrit avant la mesure, et des graines nouvelles.

| Hypothèse | Test envisageable | Critère à geler avant |
|---|---|---|
| Le biais réel vient de la cible quotidienne sur des ventes hebdomadaires | même jeu de développement, cible à la semaine | biais et erreur, par classe |
| Les intervalles trop larges viennent des nombreux zéros | méthode pour valeurs discrètes, évaluée à la semaine | couverture et largeur |
| Des groupes plus homogènes réduiraient les abstentions sur grand catalogue (deux regroupements, M1 et M2, déjà rejetés) | groupes nouveaux, définis avant la mesure | part de A **et** couverture, ensemble |
| LightGBM change les décisions de stock | reconstitution avec cadence déclarée | règles 1 à 6 existantes |

## 5. Apport des compétences scientifiques disponibles

| Compétence | Usage utile | À éviter |
|---|---|---|
| `ml-debugging` | arbre de diagnostic du biais, avant toute nouvelle variante | essayer des modèles au hasard |
| `scikit-learn` | calibration et validation temporelle | remplacer le protocole existant |
| `aeon` | comparaison ponctuelle pour les séries rares | dépendance de production sans gain mesuré |
| `statistical-analysis` | nombre de graines nécessaire, intervalle autour d'un écart | conclure sur un seul épisode |
| `shap` | explication locale pour un pilote | présenter une importance comme une cause |

Ces compétences n'ont pas été chargées pendant l'audit : aucune analyse nouvelle n'était permise.

## 6. Recommandations

1. **Ne pas ajouter de modèle maintenant.** Trois modèles pour ventes rares ont déjà été évalués et rejetés.
2. **Obtenir des données réelles avec accord écrit.** C'est le seul moyen de lever le doute principal.
3. Ouvrir L15 et les jeux réels finaux **une seule fois**, sur autorisation datée, selon les protocoles existants.
   Le critère déjà gelé « biais ≤ 15 % » risque de ne pas être satisfait sur Iowa, au vu du développement.
4. Mesurer la part A/B/C sur le catalogue du pilote avant toute promesse.
5. Garder l'aide conditionnelle, la décision humaine et l'absence de commande automatique.
6. Corriger TRV-01 et TRV-02 **avant** toute nouvelle campagne M05 sur la chaîne de production.

Maturité scientifique : **méthode solide, preuve encore insuffisante**. L'application sait dire quand elle ne sait
pas ; elle n'a pas encore montré qu'elle fait gagner une entreprise réelle.

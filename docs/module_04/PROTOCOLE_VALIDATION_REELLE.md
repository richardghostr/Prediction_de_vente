# Module 04 — Protocole de validation sur données commerciales réelles (pré-enregistré)

**Statut : préparé le 26/12/2026 (consolidation métier, lot E). Non exécuté, non autorisé.**

- Les parties finales des deux jeux réels sont scellées depuis K5. Elles n'ont jamais été lues.
- Leur lecture exige une autorisation écrite et datée du propriétaire et la variable
  `HORIZON_M04_REEL_FINAL_AUTORISE`.
- Le runner final n'existe pas encore. Il sera écrit et testé sur les parties de développement **avant** toute
  ouverture, avec les verrous du §3.

Ce protocole complète `PROTOCOLE_CONSOLIDATION_COMPLEMENTAIRE.md` §6, qui décrit les jeux, l'échantillonnage et le
sceau. Il ne remplace ni les 9 critères synthétiques ni L15 (`PROTOCOLE_L15.md`).

## 1. Jeux et nature des données

| Jeu | Partie finale scellée | Nature des quantités |
|---|---|---|
| Online Retail II | les 13 dernières semaines (du 10/09/2011 au 09/12/2011) | ventes facturées d'un détaillant en ligne (GBP) |
| Iowa | les 13 dernières semaines, plus 4 magasins disjoints des 12 de développement | **commandes de détaillants** auprès du distributeur, jamais une demande de consommateurs (USD) |

Les résultats d'Iowa ne sont jamais présentés comme une prévision de la demande des consommateurs.

**Samedis d'Online Retail II.** Ils restent des **jours inconnus**. Aucune facture n'existe ce jour-là dans
l'historique, mais une absence répétée de transactions ne prouve pas une fermeture (lot A). L'hypothèse
« samedi fermé » est une étude descriptive (`benchmark/metier_online_retail_calendrier.json`). Elle n'est
appliquée à la validation que si le propriétaire la confirme par écrit **avant** l'ouverture. Elle est alors
déclarée comme calendrier (source « propriétaire », date de disponibilité au début de l'historique).

## 2. Références

- M04, au SHA exact du lancement (arbre propre).
- L00 (`3b1f1b7`, `git archive`).
- Les baselines `naive`, `seasonal_naive` et `weekday_mean`, sur la population commune (série, origine, h ≤ 7,
  vérité et prévision connues pour tous les moteurs).
- Graine d'apprentissage 42, comme en K5.

## 3. Verrous (à implémenter et tester avant l'ouverture)

1. L'autorisation écrite et datée, plus `HORIZON_M04_REEL_FINAL_AUTORISE=1`. Sans l'une ou l'autre, le refus
   intervient avant toute lecture.
2. Un sceau d'ouverture unique, écrit avant la lecture. Il contient la date, l'autorisation, le SHA et
   l'empreinte des parties scellées publiée en K5. S'il existe déjà, le runner refuse : aucun rejeu.
3. L'empreinte de chaque partie scellée doit être égale à celle publiée en K5, sinon refus.
4. Les scripts de développement n'ont toujours aucun chemin vers `sealed/` (test existant).

## 4. Critères commerciaux (fixés avant mesure, par jeu)

Chaque critère reçoit l'un des statuts « satisfait », « non satisfait » ou « non applicable », avec son motif. Une
métrique indisponible vaut « non vérifiable », qui compte comme non satisfait.

| Id | Critère | Seuil |
|---|---|---|
| R-biais | Biais sur 7 jours, global | \|biais\| ≤ 15 % |
| R-biais-profil | Biais par classe de demande portant au moins 10 % du volume | \|biais\| ≤ 25 % |
| R-baselines | weekly_WAPE de M04 rapporté à la meilleure baseline, même population | ≤ 1,00 au global ; aucune classe de ≥ 10 % du volume au-dessus de 1,10 |
| R-L00 | weekly_WAPE de M04 rapporté à celui de L00 | ≤ 1,02 |
| R-abstentions | Abstentions de M04 | pas plus que L00 et ≤ 1 % des lignes ; chacune motivée |
| R-unités | Agrégats additionnant deux unités ou deux devises | 0 |
| R-fermetures | Prévision positive sur un jour fermé confirmé et connu à l'origine | 0 ligne ; non applicable sans calendrier déclaré |

**Indicateurs publiés sans verdict** :

- couverture 80 % et 95 % et C5-D ;
- pinball 10/50/90 ;
- weekly_WAPE par horizon (h1-7, h8-14) ;
- part de Z1 et volume réel sur ces lignes ;
- temps et RSS.

**Lecture.** Elle est publiée par jeu, sans agrégat entre jeux. La décision reste au propriétaire. Un critère
non satisfait est publié tel quel : aucun seuil n'est assoupli, aucune requalification n'est faite, rien n'est
rejoué.

## 5. Ce qu'on peut attendre, dit avant mesure (chiffres du développement, K5 et lot B)

**Online Retail II** :
- biais −11,5 % : R-biais probablement satisfait ;
- rapport à la meilleure baseline 0,885 ;
- rapport à L00 0,996.

**Iowa** :
- biais −36,6 % (classe `intermittent`, 80 % du volume : −38,5 %) : R-biais et R-biais-profil **probablement non
  satisfaits** ;
- rapport à la meilleure baseline 0,713 : R-baselines probablement satisfait.

Le lot B a montré que les trois hypothèses de correction du biais dégradent toutes le weekly_WAPE au-delà de 2 %
(`benchmark/metier_iowa_hypotheses.json`). Le diagnostic attribue 56 % du biais de test du développement à Z1 :
des séries sans commande depuis 56 jours qui recommandent. Aucune correction n'a été adoptée. Le biais d'Iowa est
une limite connue, publiée avant ouverture.

**Couverture.** Elle est supérieure au nominal sur Iowa : 97,9 % pour 80 % attendus, en quotidien, à cause de la
masse de zéros (ML-45). Elle est publiée sans verdict.

## 6. Ressources

- Un seul jeu à la fois, en sous-processus borné.
- En développement, Online Retail II a pris environ 1 min et 5,3 Gio de RSS pour l'arbre de processus (en
  ensemble), et Iowa environ 1 min et 3,5 Gio.
- Il faut au moins 6 Gio libres avant chaque jeu.

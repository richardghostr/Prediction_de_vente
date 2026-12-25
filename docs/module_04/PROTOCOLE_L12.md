# Module 04 — Protocole L12 : robustesse et adaptation métier (pré-enregistré avant mesure)

Date : 25/12/2026. Règles communes de `PROTOCOLE_L11_BIS.md` §0 (données de développement seulement, profil du
générateur jamais transmis au moteur, un traitement lourd à la fois, threads bornés).

## 1. Campagne multi-scénarios (§4.7 de la mission)

Générateur **distinct** et documenté `tests/performance/m04_scenarios.py` (le générateur historique `m04_synth`
est inchangé) ; une entreprise par scénario, graines 30301-30308 :

| Scénario | Jours | Mécanismes | Couvre |
|---|---|---|---|
| alimentaire | 365 | binomiale négative surdispersée (k = 4), semaine marquée ; 3 séries dormantes puis reprise ; 3 séries toujours nulles | commerce alimentaire, reprise d'activité, séries nulles |
| saisonnier | 730 | saison annuelle multiplicative forte (pic d'été ou de fêtes) | commerce saisonnier |
| pieces_detachees | 365 | rotation 2 à 8 % des jours, tailles irrégulières (1 à 10) | pièces détachées, très faible rotation |
| ecommerce | 365 | croissance, lundi fort, 4 événements commerciaux, un pic isolé par série | commerce électronique, événements, pics |
| promotions_frequentes | 365 | 30 % de jours en promotion (+80 %), creux le lendemain | promotions fréquentes |
| reseau_lancements | 365 | mêmes produits dans 6 magasins (multiplicateurs 0,5 à 3), magasin récent (60 j), lancement d'un produit dans 2 magasins (21 j), un produit en kg sauf dans un magasin (pièce), 3 produits sans comparable (10 j) | réseau multi-magasins, lancements, démarrage à froid, unités |
| activite_recente | 160 | 12 séries surdispersées | activité récente |
| interruptions | 365 | fermeture de 3 semaines (jours **inconnus**), hausse et baisse durables (×1,8, ×0,5 sur 100 j), variation progressive | ruptures, fermetures, changements de régime |

Mesure : configuration livrée (`calibration_strategy` = `bloc`), un apprentissage par scénario, test-dev de chaque
entreprise. Publiés par scénario et par type de série : weekly_WAPE (si défini), MAE, biais, couverture des
intervalles, part des replis et des abstentions, modèle retenu, temps, RSS. Comparaison aux baselines du même run.
Aucune décision n'est prise sur cette campagne seule : elle **décrit** la robustesse et sert de vérification aux
règles ci-dessous.

## 2. Règles étudiées (décisions sur graines A du L11-BIS, vérification sur graines B et sur la campagne)

### Z1 — séries nulles bien observées (§4.1)

Règle : à une origine, une série dont les **56 derniers jours sont tous observés et nuls** (aucun jour inconnu, au
moins 56 jours d'historique) reçoit une prévision **0** (méthode tracée `zero_observe`) ; dès qu'une vente est
observée, la règle cesse au plus tard à l'origine suivante. Jamais appliquée à un jour inconnu, à une série sans
historique ou à moins de 56 jours observés.

Mesures, appliquées sans réapprentissage aux prévisions de test-dev du modèle retenu : part de prévisions
positives sur les séries toujours nulles (faux positifs), unités prédites injustifiées, lignes touchées sur les
autres profils, erreur et délai après reprise (scénario « alimentaire »).

Adoption : faux positifs ≤ 5 % sur les séries toujours nulles (graines A) ; règle appliquée à moins de 1 % des
lignes des autres profils et MAE non dégradée ; délai de reprise ≤ 1 origine ; confirmation sur B et sur
« alimentaire ».

### H1 — deux composantes pour les ventes rares (§4.2)

Hypothèse nouvelle (non étudiée en L05, qui portait sur Croston, SBA et TSB) : la probabilité de vente dépend du
jour de semaine. Prévision = p(jour de semaine) × taille moyenne d'une vente. p = part des jours de vente parmi les
jours observés du même jour de semaine sur 12 semaines, rétrécie vers le taux de la série (poids a priori de
4 jours) ; taille = moyenne des ventes positives sur 12 semaines (au moins 3 ventes, sinon toute l'histoire).
Comparée au modèle retenu, à ETS et à `weekday_mean` sur les séries intermittentes, faible volume, très faible
rotation : MAE, weekly_WAPE (si défini), biais, score de Brier et calibration par déciles de p.

Adoption comme **candidat facultatif** (pas dans la liste par défaut) seulement si MAE **et** weekly_WAPE sont
meilleurs que le modèle retenu de 3 % au moins sur A, et non pires sur B et « pieces_detachees ». Sinon rejet.

### C2 — exceptions de sélection par classe (§4.5)

Mesuré en L11-BIS (`learn_routing` sur classes calculées par le moteur, exception confirmée sur le bloc
d'étalonnage). Adoption : règles de `PROTOCOLE_L11_BIS.md` §2 ; une exception qui gagne en s'abstenant est exclue
(population commune).

### Démarrage à froid (§4.3)

Audit de `fallback.py` : défaut ML-49 (unités) reproduit puis corrigé. Tests unitaires des cas : même produit dans
d'autres magasins, unités incompatibles, unité inconnue, volumes très différents, produit sans comparable, magasin
récent, historique très court. Ajustement par niveau relatif du magasin : **étudié seulement** (rapport
d'échelle des produits communs, stable si au moins 3 produits communs et dispersion < 50 %) ; adopté seulement s'il
réduit la MAE des lignes de repli « même produit » de 10 % au moins sur « reseau_lancements » sans dégrader les
autres lignes. Jamais de répartition entre produits, jamais de données d'une autre organisation.

### Régimes (§4.4) et promotions (§4.6)

Régimes : mesure descriptive sur « interruptions » et « ecommerce » (moteur, baselines, B1 de L11-BIS comme
pondération récente) ; aucune suppression d'anomalie. Une adaptation n'est adoptée que si elle améliore la
weekly_WAPE de 5 % au moins sur ces types sans dégrader les autres scénarios de plus de 2 %.

Promotions : faisabilité d'un modèle secondaire de simulation **étudiée sans implémentation** si les conditions de
la mission (validation séparée, plan connu à l'origine, périmètre explicite, aucun remplacement silencieux)
ne sont pas réunies par l'existant ; l'indisponibilité avec motif (D-M04-59) est vérifiée.

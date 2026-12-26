# Module 04 — Protocole de la consolidation métier finale (pré-enregistré)

Ce protocole répond à la demande du propriétaire du 26 décembre 2026, « Consolidation métier finale du moteur
M04 ». Il est commité **avant toute mesure** des lots A à E.

Branche : `feature/module-04-consolidation-complementaire` (PR #29), à partir de `b4f6ea1`.

Invariants :

- le verdict L11 reste 7/9, NO GO ; les 9 critères historiques restent inchangés ;
- C5-D reste un indicateur complémentaire ;
- ML-45 et ML-46 restent ouverts sauf preuve ;
- les sceaux et les résultats historiques ne sont pas modifiés ;
- les jeux finaux synthétiques et les parties scellées des jeux réels restent fermés ; L15 n'est pas ouvert et
  `HORIZON_M04_L15_AUTORISE` reste désactivée ;
- aucune fusion, aucun déploiement, aucun Docker local, aucun nouveau venv ;
- un seul traitement lourd à la fois ; budget indicatif de 30 minutes de calcul pour les expériences nouvelles ;
- aucun réentraînement automatique ; le module 05 n'est pas commencé ;
- les achats d'alcool d'Iowa sont des **commandes de détaillants**, jamais une demande de consommateurs.

## 1. Lot A — Calendrier d'activité (ML-55)

### 1.1 Statuts distingués

| Situation | Source | Apprentissage | Erreur quotidienne | Semaine | Prévision |
|---|---|---|---|---|---|
| Jour ouvert, vente observée | M03 `observed` | oui | oui | valeur | modèle |
| Zéro de vente observé | M03 `explicit_zero` | oui | oui | 0 | modèle |
| Jour inconnu (aucune donnée) | M03 `unknown` | non | non | **semaine incomplète** | modèle |
| Rupture de stock | M03 `stockout` | non | non | semaine incomplète | modèle |
| Jour fermé confirmé | M03 `closed` (décision `temporal.closed_weekday`) ou calendrier | non | non | **0 réel, prévision comptée** | 0 si la fermeture est connue à l'origine |
| Fermeture planifiée connue à l'origine | calendrier, `known_since` ≤ origine | — | — | — | **0, motif « fermeture »** |
| Ouverture exceptionnelle | calendrier `open`, ou vente observée un jour déclaré fermé | oui | oui | valeur | modèle si connue à l'origine |

Règles :

- l'absence de transaction, même répétée, n'est **jamais** une preuve de fermeture. Un jour inconnu reste
  inconnu ;
- la détection automatique ne fait que **proposer** une entrée de calendrier à confirmer ;
- une vente observée un jour déclaré fermé n'est jamais effacée. Elle est comptée comme une contradiction
  (« vente un jour déclaré fermé ») et publiée ;
- un zéro observé, inconnu ou imputé sur un jour fermé confirmé devient `closed` ;
- les ruptures et les valeurs invalides gardent leur statut.

### 1.2 Calendrier déclaré

Il est déclaré par espace dans `settings.yaml` (schéma `horizon.settings/1.2`) et copié dans la configuration
effective (clé `calendar`). Chaque entrée porte les champs suivants :

- `kind` : `weekly_closed` (jours habituels de fermeture, `weekdays` 0 = lundi), `closed` (fermeture
  exceptionnelle) ou `open` (ouverture exceptionnelle) ;
- un périmètre : colonnes de série facultatives, par exemple `store_id`. Absent = tous les magasins ;
- `start` et `end` facultatifs pour `weekly_closed`, obligatoires pour `closed` et `open` ;
- `known_since` (obligatoire) : date à laquelle l'information était disponible ;
- `source` (obligatoire) : provenance de la décision.

**Disponibilité.** À une origine o, une entrée ne compte pour la prévision que si `known_since` ≤ o. Il en va de
même au backtest, à l'étalonnage, au suivi et en production. Pour la vérité (statut d'un jour passé), le
calendrier courant complet s'applique. Une ouverture connue à o l'emporte sur une fermeture connue à o.

**Versions.** Chaque run publie le document du calendrier et son empreinte. Si le calendrier courant diffère de
celui de l'entraînement, la prévision l'applique et le signale ; elle ne le refuse pas. Le calendrier est une
information sur le magasin, pas un paramètre du modèle : il s'applique aussi aux modèles entraînés avant cette
consolidation. Sans calendrier, le comportement est identique à `b4f6ea1`.

### 1.3 Mesure

Erreurs quotidiennes (MAE, WAPE, biais) :

- les jours fermés en sont **exclus** ;
- ajouter des zéros structurels n'améliore donc aucune métrique quotidienne.

Sommes hebdomadaires (`uncertainty.weekly`, `metrics.weekly_sums`, suivi) :

- un jour fermé compte pour un **réel nul et sa prévision effective** : prévoir sur un jour fermé reste une
  erreur visible ;
- une semaine dont les seuls jours sans valeur sont des jours fermés est complète ;
- une semaine qui contient un jour inconnu reste incomplète.

Nouvelles mesures, publiées dans la validation, le rapport, le suivi et le journal :

- jours fermés prévus ;
- jours fermés prévus à une valeur > 0 ;
- volume prévu sur les jours fermés et sa part du volume prévu ;
- ventes observées un jour déclaré fermé.

### 1.4 Reproduction avant correction

Les tests de ML-55 (`tests/module04/test_m04_k5_closed_days.py`) sont reformulés **avant** toute correction, puis
constatés en échec au `b4f6ea1`. Ils portent sur une fermeture **confirmée**, en deux formes :

- statut `closed` publié par le module 03 ;
- calendrier déclaré, pour la prévision.

Ils ne portent plus sur une absence de transactions. Le test « un jour inconnu propre à une série rend la
semaine incomplète » est conservé.

### 1.5 Scénarios vérifiés (tests synthétiques, graine fixe)

1. **A1. Fermeture hebdomadaire confirmée** : prévision 0 avec motif « fermeture » ; semaine mesurable ;
   quantiles nuls.
2. **A2. Calendriers différents entre deux magasins** : seul le magasin concerné est mis à 0.
3. **A3. Ouverture exceptionnelle déclarée et connue à l'origine** : le jour est prévu par le modèle.
   Non déclarée : la vente est conservée et comptée comme contradiction.
4. **A4. Fermeture temporaire** (`closed` sur une période) : 0 seulement si `known_since` ≤ origine ; connue
   après l'origine, la prévision émise reste celle du modèle et l'erreur est mesurée.
5. **A5. Activité intermittente sans fermeture déclarée** : aucun jour mis à 0, aucune semaine rendue mesurable.
   Huit samedis sans transaction ne produisent qu'une **proposition**.
6. **A6. Données manquantes** : un jour inconnu d'une série dans une semaine laisse la semaine incomplète, même
   si un autre jour est fermé.
7. **A7. Calendrier modifié après l'entraînement** : la prévision applique le calendrier courant et publie
   l'écart.
8. **A8. Anciens espaces** : sans calendrier, prévisions, métriques et statuts sont identiques à `b4f6ea1`
   (suite `tests/module04` complète).
9. **A9. Isolation multi-tenant** : lecture et écriture du calendrier sous le même contrôle que les périodes non
   fiables (RBAC, CSRF, espace inactif). Un membre d'une autre organisation reçoit 404 ; un lecteur, 403.
10. **A10. Agrégats** : les jours fermés comptent pour 0 dans les totaux par jour, magasin et entreprise, et
    les abstentions restent distinctes.
11. **A11. Métriques** : prévoir 10 sur un jour fermé n'améliore aucune métrique quotidienne et dégrade la
    semaine. Ajouter 1 000 jours fermés prévus à 0 ne change ni la MAE quotidienne ni le WAPE hebdomadaire.

### 1.6 Données réelles (développement seulement)

Online Retail II est rejoué sur le développement à deux reprises :

- **sans** calendrier : les samedis restent des jours **inconnus**, et le résultat est identique à K5 au code
  près ;
- avec une **hypothèse de fermeture** déclarée à part, `weekly_closed` samedi, `source` = « hypothèse d'étude :
  aucune facture le samedi dans l'historique de développement ». Elle est publiée comme hypothèse, jamais comme
  une fermeture établie.

## 2. Lot B — Biais sur Iowa (commandes de détaillants)

### 2.1 Diagnostic préalable (avant toute hypothèse)

Il porte sur le développement Iowa seulement :

- complétude par magasin et par mois ;
- validité des zéros interprétés : part des zéros sur des jours sans aucune facture du magasin, et de ceux sur
  des jours où le magasin a commandé d'autres produits ;
- fréquence naturelle de commande par magasin (jours de commande par semaine, jour de semaine dominant) ;
- distribution des quantités positives ;
- profils magasin et produit ;
- changements de niveau (comparaison par trimestre) ;
- couverture de Z1 ;
- contribution de chaque modèle au biais, par classe de demande.

### 2.2 Hypothèses (3 au plus, des plus légères aux plus lourdes)

| Id | Hypothèse | Mécanisme |
|---|---|---|
| H-B1 | Prévision hebdomadaire directe | Total des 7 jours = moyenne des totaux hebdomadaires des 8 dernières semaines connues de la série. Pas de restitution quotidienne, sauf profil de jour de semaine stable (justification publiée). |
| H-B2 | Correction prudente du biais | Facteur multiplicatif r = Σ réel / Σ prévu appris sur la **validation** du développement, par classe de demande, appliqué au test du développement seulement si l'intervalle bootstrap 90 % par semaine exclut 1. Facteur borné à [0,5 ; 2]. |
| H-B3 | Repli adapté aux profils intermittents à commandes volumineuses | Pour les classes `intermittent` et `sporadique_volumineux` : taux moyen quotidien des 8 dernières semaines (zéros compris), c'est-à-dire l'espérance et non la médiane, seul ou en moyenne simple avec M04. |

Les pistes déjà rejetées (C1, C2, B1, H1, niveau relatif, adaptation aux ruptures, `partage`) ne sont pas
rejouées.

### 2.3 Données et comparaisons

- **Ajustement** : prévisions de **validation** du run M04 sur le développement Iowa (origines de validation).
- **Vérification** : prévisions de **test du développement**. Elles ont déjà été lues, à titre descriptif, en
  K5. La vérification n'est donc pas aveugle, ce qui est déclaré.
- Les parties scellées ne sont jamais lues.
- **Comparaisons** : M04 actuel, L00, meilleure baseline (`naive`, `seasonal_naive`, `weekday_mean`), sur les
  mêmes lignes communes.
- **Mesures** :
  - MAE ;
  - weekly_WAPE (définition moteur et définition stricte) ;
  - biais ;
  - couverture 80 % ;
  - pinball 10/50/90 ;
  - stabilité : écart-type du weekly_WAPE par origine ;
  - abstentions.

### 2.4 Règle d'adoption (fixée avant mesure)

Une hypothèse est **adoptable** seulement si **toutes** les conditions suivantes sont tenues, à l'ajustement
**et** à la vérification :

- B-a : |biais| réduit d'au moins 10 points par rapport à M04 ;
- B-b : weekly_WAPE (moteur) pas plus de 2 % au-dessus de M04, en relatif ;
- B-c : MAE quotidienne pas plus de 5 % au-dessus de M04, en relatif. Si l'hypothèse ne restitue pas de
  quotidien, la condition est déclarée non applicable et l'hypothèse **ne remplace pas** la prévision
  quotidienne ;
- B-d : pinball moyen pas plus de 2 % au-dessus de M04, et couverture 80 % pas plus éloignée de 0,80 que M04
  de plus de 5 points ;
- B-e : stabilité : écart-type du weekly_WAPE par origine pas plus de 10 % au-dessus de M04 ;
- B-f : abstentions non augmentées.

Une hypothèse adoptable sur Iowa n'est intégrée au moteur que si elle ne dégrade pas Online Retail II (même
banc) de plus de 2 % sur le weekly_WAPE moteur. Sinon elle reste documentée et n'est **pas** adoptée.

## 3. Lot C — Statut « signal insuffisant »

H-K2b est conservée telle quelle. Le statut « signal insuffisant » (`insufficient_signal`, libellé « Surveillance
peu fiable : signal insuffisant ») **remplace seulement « stable »**. Une alerte « à surveiller » ou « dégradée »
n'est jamais masquée. Il est déclenché si l'une des conditions suivantes est vraie :

- S1 : moins de 4 semaines mesurables depuis la mise en service, donc pas de règle de biais ni de moyenne sur
  4 semaines ;
- S2 : seuil de biais T = max(10 % ; 2,5·√(φ̂ / F₄)) **supérieur à 50 %**. Une hausse ou une baisse de moitié
  sur 4 semaines ne se distingue alors pas du bruit au seuil H-K2b ;
- S3 : au moins 2 des 4 dernières semaines sont sans vente ou sans prévision (erreur indéfinie).

Les jours fermés n'en déclenchent aucune : ils comptent pour un réel nul. Les observations manquantes réduisent
F₄ et passent par S2 ou S3. Le statut publie :

- la condition déclenchée ;
- le seuil T ;
- l'écart minimal détectable ;
- le nombre de semaines.

Il ne publie aucun score de confiance et ne lance aucun réentraînement.

**Banc** : `experiment_m04_k2_monitoring.py`, nouveaux scénarios et option `--signal`. Graines neuves :
ajustement 33101 + tirage, vérification 33201 + tirage, 200 tirages, 12 semaines ; lecture aux semaines 8 et 12.

**Adoption** (fixée avant mesure, ajustement puis vérification) :

- C-a : stable à 30 séries : part des tirages en « signal insuffisant » à la semaine 8 ≤ 5 % ;
- C-b : intermittent et intermittent_hausse à 4 séries : parmi les tirages sans alerte à la semaine 8, part en
  « signal insuffisant » ≥ 80 % ;
- C-c : hausse et baisse à 30 séries : « signal insuffisant » ≤ 5 % à la semaine 8 ;
- C-d : alertes (« à surveiller » et « dégradée ») identiques à H-K2b sur tous les scénarios et tous les
  tirages, par construction ;
- C-e : « stable » affiché à tort pendant une dérive durable, à la semaine 8 (4 séries : hausse, baisse,
  intermittent_hausse) : pas en hausse par rapport à H-K2b.

**Tests unitaires** :

- petits volumes ;
- série stable ;
- hausse durable ;
- baisse durable ;
- ventes rares ;
- fermetures ;
- observations manquantes.

## 4. Lot D — Commande d'archivage du journal

C'est de l'ingénierie, sans hypothèse statistique. La commande est
`python -m src.evaluation.journal_cli archive --space <dossier d'espace> --before <AAAA-MM-JJ> [--run <id>]
[--execute]`. Elle a le comportement suivant :

- simulation par défaut ;
- inventaire des émissions concernées ;
- estimation de l'espace récupérable ;
- chemin contrôlé : dossier d'espace sous `WORKSPACES_DIR` ou dossier QA marqué `.horizon-owner.json`, liens
  et jonctions refusés ;
- espace unique ;
- archive vérifiée avant tout retrait (`journal.archive`) ;
- résultat détaillé ;
- idempotence : une seconde exécution ne trouve rien ;
- verrou d'écriture du journal de l'espace : refus si une émission est en cours.

Elle ne fait aucune purge définitive et ne crée aucune tâche automatique. Elle est testée sur données
synthétiques seulement, jamais sur les espaces du propriétaire.

## 5. Lot E — Préparation de validation

Les fichiers suivants sont mis à jour :

- `PROTOCOLE_L15.md` ;
- le protocole des jeux réels.

Ils reçoivent des critères commerciaux réalistes, pré-enregistrés :

- biais ;
- comparaison aux baselines ;
- abstentions ;
- unités ;
- fermetures.

L15 et les parties finales réelles restent fermés.

## 6. Défaut mobile

Le titre « Comprendre ces prévisions » se coupe sur plusieurs lignes à côté de ses badges, à 390 px
(`RECETTE_E2E_L14.md` §4). Correctif CSS : sous 600 px, les badges passent sous le titre. Il est vérifié par un
contrôle statique de la feuille de style. La recette graphique reste facultative.

## 7. Journaux et ressources

- Journaux QA à partir de 322.
- Artefacts dans `%TEMP%\horizon-qa-m04-metier-*`, marqués `.horizon-owner.json`, nettoyés par
  `horizon-clean.bat`.

## 8. Addendum daté du 26/12/2026 — arbitrage final de Z1 (enregistré avant mesure)

Demande du propriétaire : « Dernier arbitrage Z1 et clôture M04 ». Les expériences des lots A à E ne sont pas
relancées. Le seuil du lot C n'est pas amendé.

**Comparaison.** Moteur actuel (Z1 active, défaut) contre moteur identique avec `forecasting.zero_rule: false`.
Les deux passent par le **pipeline complet** (sélection, étalonnage, test) : l'effet de Z1 sur la sélection des
modèles est donc inclus. Graine d'apprentissage 42 ; un sous-processus à la fois.

**Données de développement seulement** :

- Iowa : partie de développement du banc K5, test du développement. Les parties scellées ne sont jamais lues.
- Scénarios synthétiques L12 (`m04_scenarios`, graines inchangées) :
  - « alimentaire » : séries toujours nulles et reprises après dormance ;
  - « pieces_detachees » : rotation très faible.

**Mesures.** Test du développement, modèle retenu par chaque run, h ≤ 7, lignes communes aux deux runs :

- weekly_WAPE et MAE ;
- biais ;
- modèle retenu ;
- prévisions positives injustifiées : part des lignes à prévision positive et unités prévues sur les séries
  toujours nulles. Il s'agit du type `toujours_nul` en synthétique, et des séries sans aucune vente connue
  jusqu'à la fin de la validation pour Iowa ;
- ventes manquées à la reprise : sur les lignes dont la série avait ses 56 jours précédant l'origine tous
  observés et nuls (lignes éligibles à Z1, calculées sur les données), réel total et ventes manquées
  Σ max(réel − prévu, 0) ;
- MAE et biais par type de série en synthétique.

**Règle d'adoption (fixée avant mesure).** La politique « Z1 désactivée par défaut » n'est adoptée que si
**toutes** les conditions suivantes sont tenues :

- Z-a (Iowa) : weekly_WAPE sans Z1 ≤ 0,98 × weekly_WAPE avec Z1, MAE pas plus de 2 % au-dessus, et |biais|
  réduit d'au moins 5 points ;
- Z-b (« alimentaire ») : prévisions positives sur les séries toujours nulles ≤ 5 % des lignes (critère L12,
  D-M04-83) ;
- Z-c (« alimentaire » et « pieces_detachees ») : weekly_WAPE (MAE si elle est indéfinie) pas plus de 2 %
  au-dessus du moteur avec Z1.

**Sinon, le comportement actuel est conservé** : Z1 reste active par défaut et désactivable par espace. Un
avertissement explicite est ajouté : une longue période sans vente ne prouve pas l'arrêt d'un produit, et des
commandes très espacées peuvent être sous-prévues.

Si Z-a est tenue sans Z-b ou Z-c, la désactivation par espace est documentée, chiffres à l'appui, comme une
option utile pour des commandes de type Iowa. Elle n'est **jamais** activée automatiquement. Aucun paramètre de
Z1 (fenêtre de 56 jours) n'est ajusté après lecture.

**Surveillance (sans nouveau seuil ni banc).** Le suivi calcule déjà le seuil de biais effectivement appliqué par
H-K2b ; il sera publié (sans changer la règle) et montré à l'utilisateur quand le statut est « stable », pour qu'il comprenne qu'une absence
d'alerte ne garantit pas la stabilité sur de faibles volumes. Les statuts restent ceux de H-K2b.

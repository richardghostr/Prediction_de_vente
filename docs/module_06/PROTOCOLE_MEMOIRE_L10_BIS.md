# Protocole complémentaire — stabilité mémoire du navigateur (UX-101), M06-L10-BIS

Gelé le 02/01/2027, **avant toute nouvelle mesure**. Il complète le protocole L10 (`PROTOCOLE_PERFORMANCE_L10.md`,
V-PERF-01c) sans le remplacer.

## 1. Statut du critère historique

- V-PERF-01c (± 10 % du tas après 50 et 100 navigations, référence après un tour des six vues) reste **le critère
  officiel**. Son verdict L10 (**non atteint** : +60,8 % et +68,7 %) n'est pas modifié rétroactivement.
- Le script historique `tests/e2e/perf_m06_l10.mjs --only heap` est rejoué sans changement sur le SHA candidat, à
  titre de comparaison.
- Les critères du §5 sont des **conventions d'ingénierie proposées par le propriétaire pour ce projet**. Ils qualifient
  la stabilité en usage prolongé ; ils ne remplacent pas V-PERF-01c.

## 2. Outil et environnement

- Script : `tests/e2e/mem_m06_l10_bis.mjs` (mesures) ; les instantanés de diagnostic sont pris par un **passage séparé**
  du même script (`--diag`), jamais pendant un passage de mesure.
- Serveur QA isolé (port 8061), données synthétiques, espace `recette-l10-supermarche-2` (le même qu'en L10), compte
  administrateur de recette. Navigateur Edge (Chromium) piloté par CDP, **profil neuf à chaque exécution**.
- Aucune collecte mémoire n'est ajoutée à l'application. La collecte forcée est demandée par l'outil
  (`HeapProfiler.collectGarbage`) au moment des mesures seulement.
- Un seul traitement lourd à la fois sur le poste ; RAM libre notée au début de chaque exécution.

## 3. Phases

| Phase | Définition |
|---|---|
| Démarrage à froid | première Synthèse après connexion, avant tout autre écran (point `froid`) |
| Montée en charge | un tour des six vues (Synthèse, Prévisions, Stocks, Référentiel, Analyses, Données) : point `0` |
| Navigation prolongée | cycle fixe des six vues ; points de mesure à 10, 25, 50, 100, 200, 300, 500 navigations |
| Régime stabilisé | fenêtres **100–150** et **450–500** : un point toutes les 10 navigations (6 points par fenêtre) |
| Inactivité | 120 s sans action sur la Synthèse, puis mesure (`inactif`) |
| Changement d'espace | ouverture d'un second espace de l'organisation (six vues), 65 s (au-delà du TTL de 60 s du cache API), retour à l'espace initial (`retour`) |
| Déconnexion | déconnexion, écran de connexion, mesure (`deconnexion`) |
| Campagne longue | 1 000 navigations, **une exécution**, seulement si les trois exécutions de 500 sont valides et si la RAM libre le permet |

Chaque point est pris sur la Synthèse, page complète (nombre de nœuds stable sur trois lectures espacées de 500 ms),
comme en L10.

## 4. Grandeurs relevées à chaque point

Passage de mesure : tas JS utilisé **sans collecte** (`Runtime.getHeapUsage`) puis **après collecte** ; compteurs
`Memory.getDOMCounters` (documents, nœuds — y compris détachés encore retenus —, écouteurs JS) ; éléments du document ;
instances de graphiques attachées (`[_echarts_instance_]`) ; mémoire privée des processus de rendu du navigateur
(système) ; durée de la navigation (ancre → page prête).

Passage de diagnostic (`--diag`, séparé) : instantanés du tas après collecte à 100 et 500 navigations (catégories V8 :
code compilé, chaînes, objets, fermetures ; éléments détachés ; instances par constructeur) ; minuteries, observateurs
et écouteurs de `window`/`document` comptés par une instrumentation **de l'outil** injectée avant le chargement ; après
changement d'espace + 65 s, recherche dans l'instantané des chaînes propres à l'espace quitté.

## 5. Critères complémentaires pré-enregistrés

Pour chaque exécution valide *e* :

- `G(e)` = (médiane du tas après collecte sur 450–500 − médiane sur 100–150) / médiane sur 100–150.
- **C1 — tas stabilisé** : médiane des `G(e)` sur les trois exécutions **≤ 10 %**.
- **C2 — objets retenus** : nœuds (`getDOMCounters.nodes`, après collecte) : médiane 450–500 ≤ médiane 100–150 × 1,05
  + 200 dans chaque exécution.
- **C3 — composants détruits** : documents ≤ 1 et instances de graphiques attachées ≤ 6 à chaque point stabilisé ;
  éléments détachés (diagnostic) : pas de croissance entre 100 et 500 au-delà de 5 %.
- **C4 — écouteurs** : écouteurs JS (après collecte) : médiane 450–500 ≤ médiane 100–150 × 1,05 + 20 dans chaque
  exécution ; minuteries et observateurs actifs (diagnostic) non croissants entre 100 et 500.
- **C5 — espace quitté** : après changement d'espace + 65 s, aucune chaîne propre à l'espace quitté (identifiant d'espace,
  code produit propre à cet espace) n'est retenue en dehors des structures de cache explicitement autorisées
  (cache API à TTL de 60 s, référentiel par espace à TTL de 60 s, choix d'unité par espace) — constat du diagnostic.
- **C6 — temps de navigation** : médiane des durées de navigation 450–500 ≤ médiane 100–150 × 1,20 dans chaque
  exécution.

## 6. Validité et traitement des résultats instables

- Une navigation non prête en 20 s, une erreur JS, une attente expirée ou une collecte refusée **invalide l'exécution**
  (aucune valeur partielle retenue). Une exécution invalide est rejouée **une seule fois** ; deux invalides ⇒ résultat
  « insuffisant ».
- Moins de trois exécutions valides ⇒ C1 « insuffisant », jamais « atteint ».
- Aucune valeur n'est écartée a posteriori ; toutes les exécutions (valides ou non) sont publiées dans
  `RESULTATS_MEMOIRE_L10_BIS.json`.

## 7. Décision (règle fixée d'avance)

1. Fuite applicative identifiée (C2, C3, C4 ou C5 en échec, ou C1 en échec avec une catégorie autre que le code
   compilé en croissance) : la reproduire, écrire un test, corriger la cause, mesurer avant/après, vérifier les
   régressions.
2. C1 à C6 atteints et croissance initiale attribuée au code compilé : V-PERF-01c reste **non atteint** ; UX-101 peut
   passer au statut « **croissance initiale bornée, plateau démontré en développement** » (réserve maintenue pour le
   critère historique), avec la distinction croissance initiale / fuite durable documentée.
3. Résultats insuffisants ou contradictoires : la réserve UX-101 est conservée telle quelle.

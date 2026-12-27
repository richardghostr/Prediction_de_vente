# M05-L08-A-BIS — Protocole : consolidation opérationnelle et intégration réelle M04 → M05

Statut : **versionné avant toute mesure comparative** (départ `08cceb8`). Décisions du propriétaire reconduites :
- F0 reste la référence de secours ;
- F1, P1, M1 et M2 restent rejetées ;
- R15 reste candidate ;
- R1b reste un déclassement prudent ;
- aucun seuil n'est assoupli ;
- L08-B n'est pas autorisé.

Ce lot ne cherche jamais à augmenter le nombre de décisions A.

## 1. Graines

Graines consommées avant ce lot :
- 50501-50503, 50510-50512, 50540, 50550 ;
- 50560-50562, 50565-50567, 50570, 50571 ;
- 50575-50577, 50580-50585, 50587.

Aucune n'est réexécutée pour décider.

| Usage | Graine | Règle |
|---|---|---|
| Mise au point : banc, équivalence des optimisations, recettes | 50588 | jamais publiée comme mesure |
| Diagnostic e-commerce E0-E3 (lecture libre) | 50589 | une exécution par scénario |
| Vérification indépendante des conclusions e-commerce pré-enregistrées (§6) | 50590 | une exécution, lue après la publication du diagnostic 50589 |
| Diagnostic STK-21 (fournisseur variable) | 50591 | lecture libre |
| Recette de bout en bout M03 → M04 → M05 | 50592 | une exécution |
| P2 (péremption), si le budget le permet | 50593 | sinon inutilisée et déclarée |
| Réserve (incident d'exécution) | 50586 | publiée si utilisée |

Graines de sélection (52001-52020), finales (95001-95010), M04 (91001-91005, 33201) et jeux réels : interdits.

## 2. STK-19 — prévisions historiques hors échantillon glissantes

**Hypothèse H19** : le 100 % C de la recette L08-A vient de l'absence de prévisions hors échantillon antérieures au bloc
de contrôle d'un an, et non d'un défaut des seuils.

**Matrice de faisabilité analytique** :
- historiques de 6, 12, 24, 36 et 60 mois ;
- durées de protection de 5, 7, 12, 14 et 28 jours ;
- τ = 90 % et 95 %.

Elle repose sur les règles en vigueur :
- n_min(τ) = ⌈5 / (1 − τ)⌉, soit 50 et 100 ;
- fenêtres disjointes par série (pas = 7 ⌈d/7⌉ jours, origines hebdomadaires) ;
- étalonnage terminé avant t − 365 ;
- contrôle sur l'année qui précède t ;
- au moins 2 origines ; groupe d'au moins 5 séries.

La matrice indique, par portée (série seule, ou groupe ou global de 8 séries), si la qualification est atteignable.
Elle est publiée telle quelle : aucun seuil n'est réduit.

**Architecture retenue (la plus simple qui respecte les garanties)** : procédure versionnée
`src/forecasting/backcast.py`, extension additive de M04.
- Candidats : modèles M04 **sans état appris** seulement. La prévision à l'origine o ne lit que l'historique ≤ o, ce qui
  est contrôlé par le code (`fit` non redéfini). Défaut : naive, seasonal_naive, weekday_mean. Les GBM sont exclus,
  car ils exigeraient un réentraînement par origine : leur cas est publié en C motivé.
- Origines hebdomadaires ; horizon 42 jours (au moins la plus longue durée de protection étalonnée, 35 jours).
- **Sélection glissante sans futur** : à l'origine o, critère weekly_WAPE de M04 sur les fenêtres complètes dont le
  dernier jour est ≤ o, sur les 182 jours précédents. Départage par ordre de complexité. Moins de 8 origines évaluables :
  premier candidat dans l'ordre de complexité, avec la marque `selection_par_defaut`. Le modèle gagnant actuel n'est
  jamais appliqué rétroactivement.
- **Provenance** : chaque ligne porte `provenance = "historique_simule"`, la version de procédure, son empreinte, le
  run et la version de données. La prévision de la décision à t (origine t − 1) porte `provenance = "emise"`. Les deux
  ne sont jamais confondues ni mélangées au journal des prévisions émises de M04.
- **Incrémental** : un cache conserve les prévisions déjà calculées avec l'empreinte des données ≤ dernière origine
  calculée. Seules les nouvelles origines sont calculées. Le cache est invalidé explicitement (motif publié) si la
  procédure ou les données antérieures changent. y_true n'est jamais mis en cache : il est relu dans la version
  courante.
- Étalonnage M05 inchangé : fenêtres dont le dernier jour précède t − 365 ; contrôle sur l'année suivante, jamais
  réutilisée pour étalonner.

**Critères** (techniques, sans adoption de politique) :
- (a) tests d'absence de fuite : modifier les données postérieures à o ne change ni la prévision à o ni la sélection
  à o ; ajouter des jours ne modifie pas les lignes déjà calculées ;
- (b) cache invalidé quand une donnée antérieure change ;
- (c) recette §9 : au moins un A positif exécuté avec le vrai moteur M04, sinon causes exactes et maintien du blocage.

## 3. STK-20 — contrat M04 → M05

Adaptateur versionné `src/inventory/forecast_contract.py`. Il vérifie chaque point listé par la mission et renvoie, par
série, « consommable » ou un motif du catalogue (B ou C).

Règles :
- durée de protection > horizon évalué → refus ;
- horizon commercial ≠ horizon évalué ;
- unité absente ou différente → C, jamais supposée compatible ;
- prévision émise après la décision → écartée ;
- version de données ou calendrier différents de l'entraînement → B ;
- run ou modèle non aligné → C ;
- intervalles M04 absents → aucune incertitude fabriquée, la protection M05 reste la seule source ;
- quantiles journaliers jamais sommés.

Chaque cas est testé.

## 4. STK-14 — quantités exécutables

- Déclarations ajoutées : nature de l'unité (`denombrable`, `divisible`, inconnue).
- Pas, conditionnement, multiple, minimum, plafond et capacité inchangés, en fractions exactes.
- Règles :
  - pas déclaré → appliqué ;
  - pas déclaré absent et unité dénombrable → commande à l'unité (règle métier publiée `pas_unite_denombrable`) ;
  - pas déclaré absent et unité divisible → quantité telle quelle ;
  - nature inconnue et besoin non entier → B `pas_de_commande_inconnu`, avec la question à poser (préparée pour L09).
- Publication séparée : besoin théorique, admissibles, proposition, excédent ou déficit, commandabilité, motif.
- Une quantité fixe (s, Q) n'est jamais modifiée.
- Test : toute commande A jugée exécutable par la chaîne est exécutée par le simulateur à l'identique.

## 5. Optimisation du simulateur

Seules les optimisations à résultat identique sont admises : mêmes décisions, quantités, stocks, réceptions, coûts,
métriques et motifs A/B/C, vérifiés sur 50588 par comparaison exacte des tables. Aucun état dépendant d'une trajectoire
n'est partagé entre politiques. Les temps avant et après sont publiés, avec une estimation du coût de L08-B.

## 6. E-commerce : diagnostic E0-E3 (pré-enregistré)

Mêmes trajectoires exogènes de base. Seule la demande promotionnelle diffère selon le scénario ; l'information de la
prévision est décrite ci-dessous.
- E0 : aucune promotion.
- E1 : promotions annoncées au plus tard 14 jours avant leur début. La prévision centrale de développement applique un
  facteur promotionnel estimé **sur l'historique connu à t seulement** (rapport des ventes observées non censurées en
  promotion annoncée / hors promotion ; à défaut d'au moins 10 jours de promotion observés, aucun facteur et motif B
  `effet_promotion_non_estime`).
- E2 : promotions non annoncées (situation L08-A).
- E3 : calendrier incomplet ou modifié (la moitié des promotions non annoncées, un quart annoncées puis déplacées).
- Oracle (diagnostic seulement, jamais une stratégie) : facteur vrai connu.

Stratégies : repli F0 seul et H + F0, avec pas déclaré.

Mesures :
- satisfaction ;
- cycles sans rupture après une commande A ;
- attente ;
- stock moyen et maximal ;
- coût ;
- besoins sans réponse ;
- commandes exécutées par source.

**Conclusions pré-enregistrées vérifiées sur 50590** :
- D1 : les cycles A de E0 atteignent τ − 5 points (au moins 20 cycles) ;
- D2 : E2 reste sous τ − 5 points ;
- D3 : E1 améliore les cycles A de E2 d'au moins 5 points.

Une conclusion non confirmée est publiée comme non confirmée. Aucun coefficient de sécurité n'est ajouté.

## 7. STK-21 — fournisseur variable

Diagnostic sur 50591 : décomposition du verdict `etalonnage_heterogene` (dispersion par série, durées mélangées,
délais par série, commandes non reçues, nombre de délais connus). Toute correction candidate est pré-enregistrée en
addendum avant mesure. Sinon : B ou C conservé, avec un motif compréhensible et l'information à fournir.

## 8. STK-18 — P2

Secondaire. Pré-enregistrée en addendum seulement si le budget le permet (graine 50593) ; sinon reportée et déclarée.

## 9. Recette de bout en bout

Cas A à H (graine 50592), par les vrais chemins :
- M03 : import, version, autorisation d'entraînement ;
- M04 : apprentissage, production, procédure glissante ;
- M05 : adaptateur, chaîne, simulateur pour l'exécution.

Contrôles : isolation entre deux organisations aux identifiants identiques, absence de fuite, conservation, versions,
cohérence prévision / projection, absence de double commande, capacités, B et C jamais transformés en A.

Une preuve technique d'exécutabilité n'est pas une validation scientifique.

## 10. Ressources

- Budget visé : 60 min de calcul local cumulées.
- Priorité : STK-19, STK-20, STK-14, optimisation, recette, e-commerce, STK-21, P2.
- Un traitement lourd à la fois ; garde-fous mémoire inchangés.
- Toute expérience reportée est déclarée.

## 11. Addendum de mise au point (27/12/2026, graine 50588, avant toute graine 50589 à 50592)

Constats de mise au point (sortie hors dépôt) et corrections, versionnés avant les mesures :

1. **Sélection glissante (STK-19)** : la version 1 de `backcast._weekly_wape` exigeait 7 jours connus par semaine.
   Un commerce fermé le dimanche n'avait donc aucune semaine mesurable, et la sélection restait « par défaut ».
   Correction : le weekly_WAPE suit la règle de M04 (`metrics.weekly_sums`, ML-31) : semaine complète dans le temps,
   jours sans vérité absents des sommes, même population pour tous les candidats. La procédure passe en
   **version 2**, ce qui invalide les caches v1 (motif `procedure_modifiee`). Test de reproduction ajouté.
2. **Période connue sans ligne finale** : la veille de la décision peut n'avoir aucune ligne (dimanche fermé).
   `build` / `emit` acceptent `known_through`. Les jours manquants y sont des lignes à cible **inconnue**, jamais 0.
   Sans `known_through`, le refus est maintenu. Test d'équivalence avec des NaN explicites ajouté.
3. **Règle de fermeture identique** : un jour fermé connu vaut 0 prévu, dans la prévision centrale comme dans les
   prévisions d'étalonnage. Sinon le stock de sécurité devient négatif par construction (B
   `stock_securite_negatif` observé à la mise au point).
4. **Unité** : M03 détecte la colonne d'unité parmi les colonnes non associées. La recette ne l'associe donc pas dans
   le mapping. Le cas « unité absente » est exercé sur un espace supermarché dédié, sans colonne d'unité.
5. **Historique court** : M03 refuse l'import sous 140 jours (20 semaines). Le cas E est publié comme refus M03.
   Aucune prévision ni décision n'est produite.
6. **Recette** : décisions sur 28 jours (graine 50592). Les jours simulés ne sont pas réimportés dans M03 : la
   version reste celle du jour 0 (réserve publiée). Le modèle actif du run doit appartenir aux candidats sans état
   de la procédure. Le run de l'espace est restreint à ces candidats et à l'horizon 42 par son `pipeline.yaml`
   (réglage déclaré de l'espace, sans réglage de M04).
7. **E-commerce** : E1 et E3 sont **reportés**. Aucun plan de promotions annoncé n'existe dans le simulateur ni dans
   la chaîne, et le construire dépasse le budget du lot. Seuls E0 (mêmes tirages, sans promotion) et E2 sont mesurés.
   D1 et D2 sont évaluées sur 50589 puis vérifiées sur 50590. D3 n'est pas évaluée. Aucun critère n'est abaissé.
8. **STK-21** : diagnostic par contrefactuels sur la graine 50591, sur la même entreprise :
   - V : délais variables ;
   - V_fixe : délai réel et historique fixés à 5 jours ;
   - V_hist_fixe : délais réels variables, historique déclaré fixe.
   Aucune hypothèse n'est adoptée. Toute hypothèse issue du diagnostic serait pré-enregistrée pour L08-B.
9. **P2 (STK-18)** : reportée (budget).

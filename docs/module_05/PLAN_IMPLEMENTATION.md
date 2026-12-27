# M05 — Plan d'implémentation

Chaque lot commence par l'autorisation du propriétaire et se termine par un push, une CI verte et un rapport
`RAPPORT_Lxx.md`. Aucun lot ne change un critère de validation après lecture d'un jeu de sélection ou final.

| Lot | Périmètre | Dépendances | Critères d'acceptation (mesurables) | Défauts |
|---|---|---|---|---|
| **L00** | Audit, architecture, plans, caractérisation | — | 7 documents ; tests de caractérisation verts ; sonde publiée | — |
| **L01** | Contrat `horizon.inventory` : position, commandes, réceptions, délais, contraintes, calendriers de livraison, coûts. Import facultatif par le parcours guidé M03 (mapping, qualité, versionnement). Lecture « telle que connue à t ». **Confinement STK-05 et STK-06** en premier commit, si le propriétaire l'approuve | L00 ; M03 (mapping, versions) | Tous les champs ont leur origine (obligatoire, facultatif, déclaré, inconnu). Unités incompatibles refusées. Aucune valeur par défaut silencieuse. Test de non-fuite (valeur connue après t invisible à t). Stock disponible, initial et final distingués (STK-07). Ventes seules : aucun changement de comportement | STK-01, 05, 06, 07 |
| **L02** | Disponibilité et projection : position projetée jour par jour, réceptions attendues, calendriers d'ouverture et de livraison, ruptures intrajournalières si les données existent | L01 | Projection exacte sur cas calculés à la main. Fermeture respectée (aucune réception un jour fermé). Jour inconnu signalé, jamais fermé. Conservation : stock initial + réceptions − ventes = stock final | STK-07 |
| **L03** | Demande sur la durée de protection, stocks de sécurité et niveaux de service. Étalonnage **direct** des totaux sur L+R jours. Étalonnage par profil si l'effectif suffit, sinon abstention. Niveaux A/B/C | L02 ; M04 (quantiles, profils) | Couverture par profil à ±5 points de la cible sur les scénarios de développement, **ou** abstention motivée. Aucune somme de quantiles (test). Z1 → revue humaine (test). Seuil de censure fixé avant mesure | STK-02, 03, 04, 08 |
| **L04** | Politiques : couverture, (s, Q), (s, S), (R, S), stock de sécurité empirique, quantiles de protection. Paramètres expliqués | L03 | Chaque politique est reproduite sur des cas d'école (valeurs de référence). Quantité suggérée = cible − position, jamais la cible seule (STK-06) | STK-06, 08 |
| **L05** | Contraintes (minimum, multiples, plafonds) et économie (EOQ conditionnelle, coûts). Arrondis tracés | L04 | EOQ refusée sans coûts déclarés (test). Contraintes respectées dans 100 % des suggestions. Écart dû à l'arrondi publié | — |
| **L06** | Profils difficiles : intermittent, commandes rares, Z1 et reprise, historique court (ML-45), saisonnier (ML-46), fournisseur à délais variables, périssables sans données de péremption | L03-L05 | Chaque profil a sa règle A/B/C, testée. Aucune quantité A sur un profil sans étalonnage propre | STK-03, 12 |
| **L07** | Simulateur chronologique et scénarios synthétiques indépendants (10 entreprises et cas limites, `PLAN_VALIDATION.md` §2) | L02-L06 | Bilan de conservation exact. Vérité connue retrouvée sur les cas d'école. Ventes perdues estimées séparées des observées. Reproductibilité par graine | — |
| **L08** | Backtesting décisionnel : développement → sélection des politiques par profil → critères gelés avant le jeu final | L07 | Protocole pré-enregistré. Comparaison avec les politiques simples sur la même population. Graines de sélection et finales séparées et scellées | STK-04 |
| **L09** | API, explicabilité, interface : recommandations versionnées (données, prévision, stock, politique), hypothèses, sources, niveau A/B/C. « Compléter votre fichier » distingue prévision et quantité à commander | L04-L08 ; M02 (RBAC, CSRF) | Toute recommandation est rejouable à partir de son empreinte. Aucun texte de promesse non mesurée (test). Contrôles d'accès et limites M02 inchangés (tests de sécurité). Recette e2e isolée | STK-05, 06, 09, 10 |
| **L10** | Suivi et journalisation : décisions émises puis issues observées (service, rupture, surstock), par profil, avec effectif et écart toléré | L09 ; journal M04 | Journal en ajout seul, archivable. Aucune alerte sous l'effectif minimal, avec la mention « non évalué » | STK-11 |
| **L11** | Validation finale (une seule ouverture) et intégration | L01-L10 | Critères gelés en L08. Verdict GO ou NO GO publié tel quel. Sauvegarde à froid avant fusion | — |

Ordre et adaptations proposés par rapport à la demande :

- le confinement STK-05/06 est rattaché à L01 ;
- L06 précède L07 pour que les scénarios testent les règles de profil.

Le reste est inchangé.

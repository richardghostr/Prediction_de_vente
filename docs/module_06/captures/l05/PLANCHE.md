# Planche M06-L05 — espace Approvisionner, avant / après

Instance QA isolée (port 8061, `HORIZON_TODAY=2025-08-23`), données synthétiques (jeu M05-L10 réutilisé, vraie chaîne
M03 → M04 → M05), Edge sans interface. Captures « après » produites par `node tests/e2e/recette_m06_l05.mjs` (75/75,
aucune erreur JavaScript) ; captures « avant » : `captures/avant/` (état de `main` avant M06). Toutes ont été relues.

Liens GitHub directs (branche `feature/module-06-ux-ui`) :
`https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/`.

| Vue | Après (L05) | Avant | Ce qui change |
|---|---|---|---|
| Situation | [01](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/01-situation-des-stocks.png) | [20](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/avant/20-stocks-1366-clair-simple.png) | faits calculables seuls ; « À décider » (catégories exclusives, chaque référence comptée une fois) séparé des indicateurs qui se recouvrent ; un seul état de calcul |
| File 1 366 px | [02](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/02-file-1366.png) | [28](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/avant/28-stocks-produits-1366.png) | file de travail filtrée par le serveur, filtres actifs retirables, règle d'ordre publiée, aucun score |
| File + fiche 1 920 px | [03](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/03-file-et-fiche-1920.png) | [25](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/avant/25-stocks-1920-clair-simple.png) | liste et fiche côte à côte à partir de 1 500 px |
| Rupture | [04](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/04-rupture.png) | [35](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/avant/35-fiche-stock-1366.png) | risque dit en une phrase datée, projection avec ventes perdues projetées |
| Niveau A | [05](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/05-niveau-A.png) | 35 | « éligibilité technique, pas une garantie » |
| Niveau B | [06](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/06-niveau-B.png) | 35 | quantité indicative, hypothèses et motif principal traduits |
| Niveau C | [07](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/07-niveau-C.png) | 35 | aucune quantité ; motif et action suivante |
| Réception tardive | [08](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/08-reception-tardive.png) | 35 | commande en retard, statut traduit, délais et leur source |
| Simulation | [09](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/09-simulation-avant-apres.png) | — (absente) | Référence / Scénario / Différence ; hypothèses visibles ; aucune donnée modifiée |
| Décision | [10](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/10-enregistrement-decision.png) | [29](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/avant/29-stocks-suivi-1366.png) | décision depuis la fiche (choix groupés, quantité seulement si « modifiée ») |
| Historique | [11](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/11-historique-decision.png) | 29 | historique réel de la référence, événements identiques regroupés |
| Fournisseur | [12](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/12-fournisseur.png) | [30](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/avant/30-stocks-fournisseurs-1366.png) | décomptes et informations manquantes, aucune note de fournisseur |
| File mobile | [13](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/13-file-mobile.png) | [10](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/avant/10-stocks-375-clair-simple.png) | une situation par ligne, le reste annoncé (« +N ») |
| Fiche mobile | [14](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/14-fiche-mobile.png) | [34](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/avant/34-fiche-serie-375.png) | fiche en pleine page, retour qui restaure filtre, défilement et focus |
| Sombre | [15](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/15-sombre.png) | [47](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/avant/47-stocks-1366-sombre-simple.png) | même fiche en thème sombre |
| Données manquantes | [16](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/16-donnees-manquantes.png) | [51](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/avant/51-stocks-sans-inventaire-1366.png) | stock « inconnu », jamais 0 ; motif, action et lien de saisie pré-remplie |

Note de lecture : la capture 01 est une capture pleine page ; la barre latérale y paraît s'arrêter à 768 px parce
qu'elle est fixée à la hauteur de la fenêtre (artefact de capture, pas un défaut d'affichage).

## Démonstration : file → fiche → simulation → retour à la référence → décision → produit suivant

Séquence de captures commentées (`node tests/e2e/demo_m06_l05.mjs`, 1 366 × 768, aucune erreur JavaScript ;
[`demo/demo.json`](demo/demo.json)). Ce n'est pas une vidéo.

| Étape | Capture | Commentaire |
|---|---|---|
| 1 | [file](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/demo/d1-file.png) | file « Produits à suivre » : situation, disponible, réception, proposition, suivi |
| 2 | [fiche](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/demo/d2-fiche.png) | fiche ouverte depuis la file (retour, rang « n sur N », suivante) |
| 3 | [simulation](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/demo/d3-simulation.png) | « et si la réception avait 2 jours de retard ? » |
| 4 | [retour à la référence](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/demo/d4-retour-reference.png) | « Rétablir l'initial » : scénario effacé, projection de référence seule |
| 5 | [décision](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/demo/d5-decision.png) | « Reportée », déclarée seulement |
| 6 | [produit suivant](https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l05/demo/d6-produit-suivant.png) | confirmation, puis référence suivante de la file |

Rapports : [recette](recette_m06_l05.json) (75 contrôles, nature « réel » ou « fixture ») ·
[audit d'accessibilité rapide](audit_l05_rapide.json) (22/22, 0 constat) · [performances](perf_l05.json)
(`RAPPORT_L05.md` §7).

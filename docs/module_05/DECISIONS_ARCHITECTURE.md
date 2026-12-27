# M05 — Décisions d'architecture

| ID | Date | Décision | Motif |
|---|---|---|---|
| D-M05-01 | 27/12/2026 | Base du module 05 : `main` au SHA `64ca303` (fusion de la PR documentaire #30). Branche `feature/module-05-inventory-optimization`, PR brouillon vers `main` | Autorisation du propriétaire |
| D-M05-02 | 27/12/2026 | Trois niveaux de décision : A chiffrée, B simulation conditionnelle, C abstention ou revue humaine. Conditions dans `ARCHITECTURE_CIBLE.md` §2 | Ne jamais produire une quantité plus précise que l'information |
| D-M05-03 | 27/12/2026 | Le contrat M04 → M05 (11 règles C1 à C11) est obligatoire et testé lot par lot | Réserves M04 (ML-45, ML-46, REEL-BIAIS, REEL-Z1) |
| D-M05-04 | 27/12/2026 | Demande sur la durée de protection par étalonnage **direct** des totaux sur L+R jours, ou par trajectoires ; jamais une somme de quantiles journaliers | Dépendance entre les jours |
| D-M05-05 | 27/12/2026 | Données opérationnelles dans un contrat distinct `horizon.inventory`, bitemporel (date d'effet, date de connaissance). Chaque champ a une origine : obligatoire, facultatif, déclaré ou inconnu | Pas de fuite temporelle, pas de défaut silencieux |
| D-M05-06 | 27/12/2026 | Aucune politique adoptée d'office. Sélection par profil en L08, selon des règles pré-enregistrées | Hétérogénéité des profils (sonde L00) |
| D-M05-07 | 27/12/2026 | Pas de coût supposé : sans coûts déclarés, choix par niveau de service déclaré. EOQ refusée | Hypothèses de l'EOQ |
| D-M05-08 | 27/12/2026 | Le `stock_90` existant reste en service jusqu'à son remplacement démontré. Ses textes trompeurs (STK-05, STK-06) font l'objet d'un **confinement proposé**, non appliqué en L00 | « Ne rien supprimer sans défaut démontré » ; arbitrage du propriétaire |
| D-M05-09 | 27/12/2026 | Graines réservées : développement 50501-50599 ; sélection 52001-52020 ; finales 95001-95010, jamais utilisées avant L11 | Séparation développement, sélection et validation |
| D-M05-10 | 27/12/2026 | Aucune commande réelle automatique, aucune intégration fournisseur | L'utilisateur garde le contrôle |
| D-M05-11 | 27/12/2026 | Périssables : aucune optimisation de péremption sans dates de lot ni durée de vie fournies | Pas d'information inventée |

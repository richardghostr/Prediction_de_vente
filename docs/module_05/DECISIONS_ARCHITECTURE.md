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
| D-M05-12 | 27/12/2026 | Confinement de STK-05, 06, 09 et 10 dans un commit distinct (`fe85fba`), limité aux textes, à l'API (`stock_90_meaning`) et au remplissage de fichiers. Moteur M04 inchangé. Défauts « confinés », non résolus | Décision du propriétaire (L01 §A) |
| D-M05-13 | 27/12/2026 | Contrat `horizon.inventory` v1.0 (`CONTRAT_INVENTAIRE.md`) : 8 tables facultatives, provenance par ligne, statut de valeur (connue, déclarée, estimée réservée au moteur, inconnue), aucune somme de mesures de stock | D-M05-05 |
| D-M05-14 | 27/12/2026 | Stockage par lots immuables dans `<espace>/inventory/`, identifiés par l'empreinte de leur contenu, publiés par `ImportTransaction` (verrou, journal, retour arrière M03-L06). Ni les versions de ventes, ni les modèles, ni `settings.yaml` ne sont modifiés | Préserver les espaces existants et l'atomicité |
| D-M05-15 | 27/12/2026 | Vocabulaire de mapping propre à l'inventaire (`src/inventory/mapping.py`), avec la normalisation et les niveaux en mots de M03, **séparé** du moteur de mapping des ventes | Ne pas modifier les propositions faites sur les ventes ni le jeu de mapping figé |
| D-M05-16 | 27/12/2026 | Ancienne colonne de stock : statut `non_qualifiee` par défaut, aucun relevé n'en est tiré sans déclaration explicite (`qualify_legacy_stock`). Les relevés qualifiés sont datés de connaissance à l'import, jamais à leur date d'effet | Pas de réinterprétation silencieuse ; pas de fuite |
| D-M05-17 | 27/12/2026 | Import par l'interface et routes HTTP d'inventaire reportés à L09 (RBAC, CSRF, quotas M02). En L01, la couche de service seulement | Pas de nouvelle surface exposée avant l'explicabilité |

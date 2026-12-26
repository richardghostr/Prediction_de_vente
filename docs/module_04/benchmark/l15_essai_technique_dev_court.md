# ESSAI TECHNIQUE sur les données de DÉVELOPPEMENT : aucune conclusion

Rapport produit automatiquement par `tests/validation/runner_m04_l15.py` depuis le JSON de résultat. Ne pas le modifier à la main : toute lecture complémentaire va dans `RAPPORT_L15.md`.

- SHA mesuré : `5dc26fe5788a7dd8061ef4863470655664127d23` (arbre propre)
- Références : L00 `3b1f1b74a3eb5e569c7eb7fceaddbdfd8eb90138`, M04 L11 `e89844524267d74d395b76ac4ca16939958da18a`
- Durée : 64.0 s ; Python 3.14.1
- **Verdict mécanique : aucune conclusion (essai technique sur les données de développement)**

## Critères gelés (fonctions du runner L11, seuils inchangés)

| Critère | Statut | Motif |
|---|---|---|
| 1_non_regression | satisfait |  |
| 2_par_profil | non satisfait |  |
| 3_biais | non satisfait |  |
| 4_horizons | satisfait |  |
| 5_intervalles | non satisfait |  |
| 6_stabilite | satisfait |  |
| 7_ressources | non vérifiable |  |
| 8_scenario | satisfait |  |
| 9_non_regression_suite | non vérifiable | aucune preuve CI fournie (--ci-evidence) |

## Indicateurs complémentaires (définis avant mesure, sans verdict)

- weekly_WAPE, WAPE et biais de M04 consolidé, M04 L11 et L00 sur la population commune aux TROIS moteurs
- ratio par profil (M04 consolidé / meilleure baseline et M04 L11 / meilleure baseline)
- part de prévisions positives sur les séries toujours nulles (effet de Z1)
- abstentions et couverture de chaque moteur
- couverture 50 / 80 / 95 % centrale et effectifs par niveau, M04 consolidé et M04 L11
- dispersion entre graines de la weekly_WAPE (min, max)

### Entreprise « court »

| Graine | Lignes communes | weekly_WAPE consolidé | weekly_WAPE L11 | weekly_WAPE L00 | Abstentions (cons. / L11 / L00) | Couverture 80 % (cons. / L11) |
|---|---|---|---|---|---|---|
| 20261225 | 448 | 0,0983 | 0,0983 | 0,1206 | 0 / 0 / 0 | — / — |

Dispersion entre graines (weekly_WAPE min – max) : m04_consolide 0,0983 – 0,0983 ; m04_l11 0,0983 – 0,0983 ; l00 0,1206 – 0,1206

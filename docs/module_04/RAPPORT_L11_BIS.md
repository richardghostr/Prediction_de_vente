# Module 04 — Rapport L11-BIS (étalonnage court, saison et tendance, intégrité du runner)

Date : 25/12/2026. Départ : `68266a0` (fin L11). Protocole pré-enregistré : `PROTOCOLE_L11_BIS.md` (commit `34d4430`,
avant toute mesure). Résultats bruts : `benchmark/l11bis_ml45_ml46.json` (33 runs, 6 analyses ML-46, décision
calculée par `experiment_m04_l11bis.py decide`).

**Le résultat L11 est inchangé** : 7/9, C2 et C5 non satisfaits, NO GO. Le premier jeu final n'a été ni relu ni
rejoué. Toutes les mesures ci-dessous portent sur des graines de développement **nouvelles** : A = 30101 à 30103
(ajustement), B = 30201 à 30203 (vérification).

## 1. Synthèse

| Sujet | Décision | État |
|---|---|---|
| ML-45 étalonnage court | aucune variante adoptée (règle 2 non satisfaite : couverture 80 % moyenne 86,2 % sur A, au-dessus de 85 %) ; l'abstention est conservée ; options `partage` et `anterieur` disponibles, défaut `bloc` | **ouvert** |
| ML-46 saison et tendance | C1 passe sur A mais n'est **pas confirmée** sur B (global −0,9 %, `aberrations` +4,3 %) ; C2 et B1 rejetées | **ouvert** |
| ML-47 statut d'étalonnage | le statut est dérivé des niveaux réellement disponibles | **résolu** (test) |
| ML-48 (R1/R2) pinball du runner | population unique pour tous les niveaux et les deux moteurs ; effectifs publiés par niveau ; aucun effet sur L11 | **résolu** (test) |

## 2. Commits et preuves

| SHA | Objet |
|---|---|
| `34d4430` | protocole pré-enregistré, plan de consolidation |
| `71e5252` | reproductions ML-47 et ML-48 (xfail stricts, échec constaté sur le code d'avant) |
| `48188e4` | stratégies d'étalonnage (défaut inchangé), correction ML-47 et ML-48, marqueurs retirés |
| `8c403f2`, `e699e79` | banc à clé de cache ; garde-fou sur les graines du premier jeu final |

CI de `5bf93a6` (le même code, plus L12-a) : run 51858742513, **succès**. Tests ciblés locaux après correction :
124 réussis (`test_m04_l11bis_*`, `test_m04_l00_defects`, `test_m04_l10_runner`, `test_m04_l02_protocol`,
`test_m04_l09_uncertainty`). Lint bloquant : 0.

## 3. ML-45 — historique court

**Audit.** Entre 140 et 364 jours, il y a 4 origines de validation et 1 origine d'étalonnage (`max(1, n // 3)`).
La purge ne retire rien. `uncertainty.MIN_ORIGINS = 2`, donc tous les niveaux sont en abstention.

En dessous de 140 jours, l'import est refusé : 90 et 120 jours donnent « Historique de N jours : il en faut au moins
140 (20 semaines) … » (mesuré).

**Variantes** (`validation.calibration_strategy`) :
- V1 `partage` : les 2 dernières origines de validation vont à l'étalonnage ;
- V2 `anterieur` : le bloc par défaut est complété par 2 origines antérieures au train (fin − 7 et − 14 jours). Le
  modèle retenu est réappris **sur les seules données antérieures** à chaque origine ; l'absence de date
  postérieure est contrôlée et testée.

Aucun minimum n'a été abaissé. Les historiques ≥ 365 jours ne sont pas modifiés, par construction et par test.

**Mesures au test-dev** (moyenne sur 3 graines, min-max entre parenthèses) :

| Hist. | Variante | Gr. | Orig. étal. | Lignes | Cov. 50 | Cov. 80 | Cov. 95 central | Larg. rel. 80 | σ cov. 80 / origine | Pinball | Abst. | RSS Mio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | V0 `bloc` | A, B | 1 | — | abst. | abst. | abst. | — | — | — | 100 % | — |
| 160 | V1 | A | 2 | 224 | 0,637 | 0,865 (0,857-0,873) | 0,978 | 0,909 | 0,014 | 0,767 | 0 | 242 |
| 160 | V2 | A | 3 | 336 | 0,686 | 0,882 (0,846-0,904) | 0,987 | 0,901 | 0,017 | 0,744 | 0 | 242 |
| 180 | V1 | A | 2 | 224 | 0,619 | 0,860 (0,817-0,915) | 0,972 | 0,915 | 0,024 | 0,817 | 0 | 242 |
| 180 | V2 | A | 3 | 336 | 0,631 | 0,842 (0,817-0,868) | 0,978 | 0,858 | 0,025 | 0,826 | 0 | 244 |
| 160 | V1 / V2 | B | 2 / 3 | 223 / 335 | 0,653 / 0,615 | 0,877 / 0,862 | 0,984 / 0,981 | 0,915 / 0,889 | — | 0,779 / 0,799 | 0 | 241 |
| 180 | V1 / V2 | B | 2 / 3 | 224 / 336 | 0,662 / 0,659 | 0,875 / 0,888 | 0,977 / 0,982 | 0,884 / 0,901 | — | 0,786 / 0,777 | 0 | 242 |
| 365 | V0 | A | 2 | 498 | 0,591 | 0,857 (0,848-0,868) | 0,972 | 0,731 | 0,022 | 0,993 | 0 | 265 |
| 730 | V0 | A | 4 | 1 079 | 0,612 | 0,865 (0,858-0,875) | 0,969 | 0,695 | 0,018 | 0,858 | 0 | 354 |
| 730 | V0 | B | 4 | 1 081 | 0,605 | 0,843 (0,832-0,855) | 0,965 | 0,668 | 0,023 | 0,885 | 0 | 357 |

La pinball dépend de l'échelle de chaque entreprise : elle ne se compare qu'à historique égal. V0 à 160 et
180 jours n'a pas été relancé pour lui-même : son abstention est structurelle et prouvée par
`test_m04_l11bis_calibration`.

**Application de la règle** (graines A, 160 et 180 jours) :
1. aucune abstention : V1 et V2 satisfont ;
2. couverture 80 % moyenne dans [75, 85] : V1 donne **86,3 %** et V2 **86,2 %**. **Non satisfait** ;
3. et 4. sans objet.

**Décision : aucune variante adoptée. L'abstention est conservée et ML-45 reste ouvert.** B n'a servi qu'à
décrire : la règle interdit d'essayer une autre variante après l'avoir lu.

**Lecture.** La surcouverture d'environ 86 % se retrouve aussi à 365 et 730 jours avec la méthode par défaut
(85,7 %, puis 86,5 % sur A et 84,3 % sur B). Elle tient à la méthode `RATIO_V2` (statistique d'ordre prudente),
pas aux historiques courts. Les variantes donnent donc à 160-180 jours des intervalles comparables à ceux d'un
historique long. La règle pré-enregistrée était plus stricte que ce que la méthode obtient ailleurs. Ce constat
**ne change pas la décision**, qui suit la règle.

L'adoption de V2 avec une nouvelle règle (par exemple « couverture ≥ 80 % et ≤ couverture des historiques longs
+ 2 points ») serait une décision du propriétaire, à pré-enregistrer avant un nouveau banc. Voir §7.

V1 change parfois le modèle retenu : weekly_WAPE +5 % sur 180 A s30102 et sur 160 B s30202, car la sélection ne
porte alors que sur 2 origines. C'est un argument contre V1.

**Statut global (ML-47).** En abstention, le statut publié est maintenant « étalonnage non évalué : motif », et
non plus « évalué ». Avec V1 et V2, il vaut « évalué » : 2 ou 3 origines, 224 ou 336 lignes.

## 4. ML-46 — saison et tendance

Entreprises de 730 jours, configuration livrée, familles évaluées **sans réapprentissage** à partir des prévisions
de validation et de test-dev de tous les candidats. Les profils du générateur ne servent qu'à ventiler les
mesures ; le routage C2 utilise les classes calculées par le moteur à chaque origine.

| Variante | A : ratio `saison_tendance` / meilleure baseline | A : weekly_WAPE global (gain) | A : pire autre profil | B : ratio | B : global (gain) | B : pire autre profil |
|---|---|---|---|---|---|---|
| actuel (moteur M04) | 1,019 | 0,0885 | — | 0,967 | 0,0878 | — |
| C1 combinaison 1/WAPE | 0,949 | 0,0875 (+1,1 %, 3/3 graines) | `aberrations` +1,8 % | 0,983 | 0,0886 (−0,9 %) | `aberrations` **+4,3 %** |
| C2 routage par classe | 1,019 | 0,0882 (+0,3 %, 2/3) | — | 1,022 | 0,0888 (−1,1 %) | `promotions` **+4,7 %** |
| B1 tendance amortie | 1,041 | 0,1088 (−23 %) | `aberrations` +45 % | 1,003 | 0,1101 (−25 %) | `aberrations` +62 % |

**Décision.**
- **C1** satisfait les règles 1 à 4 sur A. Elle **n'est pas confirmée sur B** : le global est dégradé (règle 3) et
  `aberrations` de +4,3 % (règle 2). Elle est donc **rejetée**.
- **C2** est rejetée par la règle 4 sur A : gain de 0,3 %, non systématique.
- **B1** est rejetée par les règles 2 et 3.
- La famille A (variables) n'est pas sondée : sa condition d'ouverture (B1 ou C1 corrige **et** une tendance non
  captée) n'est pas remplie.

**ML-46 reste ouvert.**

**Lecture.** Avec les graines de développement, le moteur actuel satisfait déjà le seuil en moyenne : 1,019 sur A
et 0,967 sur B. Graine par graine, il va de 0,93 à 1,09 (1,092 pour s30102). L'échec L11 (1,053) se situe dans
cette dispersion. Il ne révèle pas un défaut systématique que l'on pourrait corriger sur le développement. Seul un
nouveau jeu final scellé (L15) dira si le critère 2 est tenu.

## 5. Intégrité du runner (ML-48)

**R1 (reproduit puis corrigé).** La pinball était calculée niveau par niveau, sur les lignes finies de chaque
niveau. Une valeur absente en 0,5 ou 0,9 changeait donc la population d'un seul moteur.

La correction utilise un masque unique `ok_rows` : y et les trois niveaux doivent être finis pour les **deux**
moteurs. La pinball n'est publiée que si toutes les lignes sont complètes.

**R2.** `n_by_level` (M04, L00) et `pinball_rows` sont publiés.

**Effet sur L11 : aucun** (vérifié sans rejeu). Les quantiles L00 de `3b1f1b7` sont finis dès que la prévision
l'est. Ceux de M04 sont présents ou absents pour toute la table. Les 18 131 lignes « long » de L11 étaient complètes.

**Écart de protocole déclaré.** Le §3 prévoyait la correction dans un runner L15 distinct. Elle a été faite dans
`tests/validation/runner_m04_l11.py` (`48188e4`). Ni le JSON `l11_validation_finale.json` ni le sceau
`l11_ouverture.json` n'ont été modifiés. Le runner exécuté reste lisible au SHA `e898445`, et le sceau interdit
tout rejeu. Le runner L15 partira de la version corrigée.

## 6. Ressources

- 33 runs : 160 et 180 jours entre 17 et 31 s, 365 jours entre 84 et 93 s, 730 jours entre 115 et 241 s.
- RSS de l'arbre : 241 à 363 Mio. `OMP_NUM_THREADS` = 4, un sous-processus à la fois.
- Temps de banc : environ 9 min (160-180 jours) et 21,5 min (365-730 jours), puis 2 min d'analyse.
- Le budget de 30 min est dépassé d'environ 3 min, à cause de la lenteur des runs B à 730 jours.
- Cache à clé (historique, graine, variante, SHA, configuration). Dossier de travail : `%TEMP%\horizon-qa-l11bis`,
  avec marqueur de propriété.

## 7. Décisions du propriétaire (non prises ici)

1. ML-45 : garder l'abstention, ou pré-enregistrer une nouvelle règle de couverture pour V2 (`anterieur`) et la
   tester sur de **nouvelles** graines de développement.
2. ML-46 : accepter que le critère 2 ne soit jugé que par le nouveau jeu final L15 (dispersion entre graines
   comparable à l'écart observé), sans nouvelle variante.

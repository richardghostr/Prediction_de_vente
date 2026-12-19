# Benchmark indépendant du mapping (L04-A, consigne E)

Publié à part du benchmark de développement (`tests/performance/benchmark_mapping.py`, jeux L03). Les niveaux
et les scores restent des **indices heuristiques**, jamais des probabilités : on publie ici des comptes et des
parts observés sur ces jeux.

## Protocole

| Étape | Commit | Contenu |
|---|---|---|
| 1. Jeux et critères figés | `e5fc10b` | `mapping_holdout/data/{dev,calibration,final}.json`, `CRITERES.md`, `MANIFEST.json` (SHA-256) ; aucune exécution |
| 2. Moteur évalué | `a6fb540` | moteur L03 + L04-A (aucune modification du moteur de mapping depuis L03 ; L04-A ne touche que les dates) |
| 3. Banc | `a00cb03` | `run_holdout.py` : vérifie les empreintes, refuse un second passage du jeu final |
| 4. Exécution | `a00cb03`, moteur propre (`engine_dirty: false`) | `dev`, puis `calibration`, puis `final`, **une seule fois** |

- Trois jeux disjoints : 20, 20 et 30 tables de 96 lignes. Leurs en-têtes ne se recoupent pas (comparaison
  après normalisation de la casse, des accents et de la ponctuation) et n'apparaissent dans aucun jeu L03
  (`TUNING`, `EVAL_HEADERS`, entreprises K à X).
- Le moteur n'a été modifié ni avant ni après l'exécution du jeu final. Les jeux `dev` et `calibration`
  n'ont pas non plus servi à le régler. Ils sont publiés pour comparaison.

## Résultats

| Mesure | dev | calibration | **final** |
|---|---|---|---|
| M1 : part de justes parmi les affectations proposées | 1,000 | 1,000 | **1,000** (142/142) |
| M2 : couverture (champs attendus trouvés) | 0,971 | 0,951 | **0,934** (142/152) |
| M3 : abstention correcte (champ absent laissé vide) | 1,000 | 1,000 | **1,000** (29/29) |
| M4 : erreurs critiques (toutes / « Forte correspondance ») | 0 / 0 | 0 / 0 | **0 / 0** |
| M5 : part de justes parmi les « Forte correspondance » | 1,000 | 1,000 | **1,000** (142/142) |
| M6 : questions bloquantes par table | 0 | 0 | **0** |
| En-tête : top-1 (colonnes ayant un concept) | 0,975 | 0,902 | **0,942** |
| En-tête : exactitude des suggestions fortes | 1,000 | 1,000 | **1,000** |
| En-tête : abstention (colonnes sans concept) | 1,000 | 0,571 | **0,000** |

Seuils du jeu final (`CRITERES.md`) : S1, S2, S3, S4 et S5 sont **atteints**.

Résultats bruts : `tests/performance/mapping_holdout/results/*.json`. Chacun contient l'empreinte du
manifeste, le SHA du commit, les erreurs une par une et le détail par table.

## Lecture critique

- **Abstentions du jeu final (10 champs).** Les dates `Date ticket`, `Fecha ticket`, `Verkaufstag` et
  `DATE_JOUR` n'ont pas été reconnues, pas plus que le libellé `Artikeltext`. Aucune n'a produit d'erreur :
  le champ reste à choisir, ce qui coûte une sélection manuelle.
- **Colonnes sans concept.** `Caisse` (numéro de caisse) est rapprochée de « numéro de transaction », et
  `Client` de « client ». Aucune de ces colonnes n'alimente un champ du contrat : l'erreur est sans
  conséquence sur l'import, mais une abstention aurait été plus juste. La mesure d'abstention « en-tête »
  (0 sur le jeu final) le montre ; c'est une limite.
- **Indépendance limitée.**
  - Les jeux sont synthétiques et écrits par l'auteur du moteur.
  - Le contenu des colonnes est simple : codes, entiers, prix réguliers, dates sans ambiguïté.
  - Les en-têtes combinent souvent des mots que le vocabulaire connaît : 8 sur 46 en `dev`, 8 sur 46 en
    `calibration` et 12 sur 46 en `final` y figurent tels quels (`Quantity`, `Absatz`, `Branch`…). Le
    benchmark mesure donc surtout la composition et le contrôle par le contenu, pas la découverte de mots
    inconnus.
- **Conséquence.** Ces chiffres ne valent pas estimation de l'exactitude sur des fichiers réels. Un jeu
  d'évaluation construit par un tiers, à partir de fichiers réels anonymisés, reste nécessaire (risque
  reporté dans `RAPPORT_L04.md`).
- **Toute correction du moteur suggérée par ces résultats** (par exemple l'abstention sur `Caisse`)
  exigera un jeu final v2, avec une nouvelle graine et de nouveaux en-têtes. Le jeu v1 ne pourra plus
  être présenté comme indépendant.

## Reproduire

```
python -X utf8 tests/performance/mapping_holdout/run_holdout.py dev
python -X utf8 tests/performance/mapping_holdout/run_holdout.py calibration
# final : refusé si results/final.json existe (jeu déjà consommé)
```

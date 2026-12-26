# Module 04 — Protocole de la nouvelle validation finale (L15)

**Statut : préparé, non exécuté, non autorisé.**
- Aucune donnée finale n'a été générée.
- Aucune graine finale n'existe : elles seront tirées au moment de l'ouverture.
- L15 ne pourra être lancé que sur autorisation écrite et datée du propriétaire.

Le résultat de L11 (SHA `e898445`, 7/9, NO GO) reste **historique et inchangé**. Le premier jeu final
(91001-91005) est consommé et ne sert à rien ici.

## 1. Ce qui ne change pas

- **Les 9 critères et leurs seuils** (`PLAN_VALIDATION.md` §4, gelés le 25/12/2026, D-M04-24).
- **Les arbitrages a à i** (`PROTOCOLE_L11.md` §4, D-M04-79) : moyenne des 5 graines sans exclusion, population
  commune, toute abstention supplémentaire de M04 compromet C1 et C2, repli C2 seulement si la baseline retenue
  sur la validation est la meilleure du profil, intervalles centraux (95 % = P2,5-P97,5), RSS de l'arbre de
  processus, preuve chiffrée des horizons, scénario `sans_plan`, CI sur le SHA exact.
- **Les conditions d'abstention** : un niveau d'intervalle en abstention rend C5 non satisfait ; une métrique
  indisponible rend le critère non vérifiable, ce qui compte comme non satisfait.
- **Les entreprises** : « long » (730 jours, 10 profils × 4 séries) et « court » (160 jours, 4 profils × 4 séries)
  du générateur `m04_synth`, **inchangé**.
- **L'application des critères** : faite par les fonctions du runner L11 (`analyse_seed`, `criteria`),
  importées et jamais recopiées.

## 2. Trois références

| Moteur | Code | Rôle |
|---|---|---|
| M04 consolidé | SHA du dépôt au lancement, arbre propre | moteur jugé : 9 critères gelés (graines d'apprentissage 42 et 7) |
| L00 | `3b1f1b7` (`git archive`, empreinte publiée) | référence des critères, comme en L11 |
| M04 L11 | `e898445` (`git archive`, empreinte publiée) | indicateurs complémentaires seulement (graine 42), sans verdict |

## 3. Verrous (runner `tests/validation/runner_m04_l15.py`)

1. **Autorisation** : `--autorisation "<référence écrite et datée>"` et `HORIZON_M04_L15_AUTORISE=1`. Sans
   l'une ou l'autre, le refus intervient avant toute création de dossier ou de donnée. Cette variable est distincte
   de celle de L11.
2. **Sceau unique** `benchmark/l15_ouverture.json`, écrit **avant** toute génération. Il contient la date,
   l'autorisation, le SHA, l'empreinte du générateur, les graines et la commande. S'il existe, le runner refuse :
   aucun rejeu.
3. **Graines tirées à l'ouverture** : 5 graines prises par tirage cryptographique (`secrets`) dans
   [100 000, 1 000 000[, hors de toutes les graines connues du dépôt (développement, L11-BIS, L12, premier jeu
   final). Elles n'existent nulle part avant l'ouverture : personne ne peut régler le moteur dessus.
4. **Générateur inchangé** : l'empreinte SHA-256 de `tests/performance/m04_synth.py`, fins de ligne normalisées,
   doit valoir `56f33724238e6c4c004523abfd92633cb6c8f7d1ee6949bc1c81dccbff9b3d5d` (gelée à la préparation).
   Sinon, refus. Toute modification du générateur fait aussi échouer `test_generator_fingerprint_is_frozen` : elle
   devient visible et doit être datée.
5. **Arbre propre** (`src`, `configs`, `tests/validation`, générateur), sinon refus.

Ces verrous sont vérifiés par `tests/module04/test_m04_l15_runner.py`, sans aucune génération :
- refus sans autorisation de l'environnement ou sans autorisation écrite ;
- refus après ouverture ;
- refus sur arbre modifié et sur générateur modifié ;
- tirage hors des graines connues ;
- sceau écrit avant la première étape ;
- critères importés du runner L11.

## 4. Indicateurs complémentaires (définis avant mesure, sans verdict)

1. weekly_WAPE, WAPE et biais de M04 consolidé, M04 L11 et L00, sur la population commune aux **trois** moteurs.
2. Pour chaque profil, rapport à la meilleure baseline, pour M04 consolidé et pour M04 L11. Ces rapports servent à
   lire le critère 2 et l'effet de ML-46.
3. Part de prévisions positives sur les séries toujours nulles pour les trois moteurs : effet de Z1, D-M04-83.
4. Abstentions et couverture de chaque moteur.
5. Couverture des intervalles centraux 50, 80 et 95 % et effectifs, pour M04 consolidé et M04 L11. Ces chiffres
   servent à lire C5 et ML-45.
6. Dispersion de la weekly_WAPE entre graines (min, max).

Ils ne modifient aucun verdict et ne servent à aucun choix après lecture.

## 5. Ce qu'on peut attendre, dit avant mesure

- **C5 « court »** reste en abstention : l'étalonnage court n'a pas été changé (ML-45, D-M04-81). Sauf décision
  contraire du propriétaire avant ouverture, C5 sera **non satisfait** pour « court ».
- **C2** dépend de la graine : sur les graines de développement, le rapport `saison_tendance` va de 0,93 à 1,09
  (ML-46, D-M04-82).

L15 ne peut donc pas conduire à un GO scientifique sans une décision préalable sur ML-45. Le propriétaire peut :
- lancer L15 tel quel, comme mesure indépendante du moteur consolidé ;
- d'abord trancher ML-45 (nouvelle règle d'étalonnage pré-enregistrée, banc sur de nouvelles graines de
  développement), puis lancer L15.

## 6. Politique en cas d'échec

Elle est identique à celle de L11 (`PROTOCOLE_L11.md` §5) :
- échec publié tel quel ;
- aucun seuil assoupli ;
- aucune requalification ;
- jamais de rejeu.

Une correction après L15 exigerait un **troisième** jeu final et une décision datée.

## 7. Ressources et commandes

- Durée estimée : environ 1,5 fois L11 (32,6 min), soit 50 min, à cause du troisième moteur.
- Un sous-processus à la fois, avec au moins 2 Gio libres.
- Essai technique autorisé avant L15, sur les entreprises de développement de L10 et sans conclusion :

```powershell
& $PY -X utf8 tests/validation/runner_m04_l15.py --jeu dev --work "$env:TEMP\horizon-qa-l15-essai" `
    --out "$env:TEMP\horizon-qa-l15-essai\essai.json"
```

- Commande prévue pour L15, **après autorisation seulement** :

```powershell
$env:HORIZON_M04_L15_AUTORISE = "1"
& $PY -X utf8 tests/validation/runner_m04_l15.py --jeu final --autorisation "<référence datée>" `
    --work "$env:TEMP\horizon-qa-l15" --out docs/module_04/benchmark/l15_validation_finale.json `
    --ci-evidence "<sha>:<run-id>:success"
```

Le rapport automatique comprend le JSON publié (`criteria`, `per_company_seed`, `complementary`) et sa
lecture Markdown, écrite à côté (même nom, extension `.md`, fonction `render_report`). Celle-ci ne calcule
aucun critère. Son verdict est mécanique :
- « aucune conclusion » pour `--jeu dev` ;
- GO technique seulement si les 9 critères sont « satisfait » ;
- NO GO sinon, un critère « non vérifiable » comptant comme non satisfait.

La décision reste au propriétaire. Le rapport rédigé (`RAPPORT_L15.md`) reprend ces chiffres sans les
recalculer. Tests : `test_m04_l15_runner.py::test_report_*`.

# Matrice de recette globale M06-L10 (L10-L) — 01/01/2027

Branche `feature/m06-l10` (PR brouillon #35 → `feature/module-06-ux-ui`). Étiquettes : [T] testé automatiquement,
[M] mesuré, [O] observé sur capture, [NV] non vérifié. Aucune campagne scientifique finale n'a été rejouée ; aucune
graine réservée n'a été utilisée.

## 1. SHA testés

| Rôle | SHA | Contenu |
|---|---|---|
| Premier candidat | `3faa04a` | fin du développement L10 (UX-92 à UX-108) |
| Deuxième candidat | `46ed504` | + UX-110, UX-111, UX-112 : régressions **révélées par la recette globale sur `3faa04a`** |
| (recette seule) | `eb22d72` | recette L09-SEC C7 alignée sur UX-111 ; code applicatif identique à `46ed504` |
| **Candidat final** | **`2e3b575`** | + UX-113 : défaut **révélé par les recettes M04 et M03 rejouées (V-NR-03) sur `eb22d72`** |
| Commits documentaires ultérieurs | voir §7 | matrices, rapports, galerie : aucun code exécuté par l'application |

Entre `3faa04a` et `2e3b575`, aucun fichier Python n'a changé (`git diff --stat` : JS de l'interface, `index.html`,
scripts de recette, documents). Les suites Python exécutées sur `3faa04a` portent donc sur le code Python du candidat.

## 2. Première passe sur `3faa04a` (ce qui a été trouvé)

| Recette | Résultat | Analyse |
|---|---|---|
| L02 | 100/102 | UX-14 : la première tabulation atteignait « Exporter CSV » et non « Aller au contenu » → **UX-111**, régression réelle introduite par UX-74 (L09) |
| L06 | 40/43 | R-06 et B-21 : assertions écrites pour le contrat d'analyse 1.0, périmées depuis le contrat 1.1 (L07) et 1.2 (L09-BIS) ; B-02 : **UX-110**, la mention « sans cause établie » exigée par le contrat §13 avait disparu en L07 (recette L06 non rejouée depuis L06) |
| L10 | 19/20 | J2 : « Historique et versions » hors ligne, note grise au lieu d'une erreur annoncée → **UX-112** (et, par relecture du code, même défaut dans Fiabilité des modèles) |
| 17 autres recettes | toutes vertes | — |

Aucune assertion n'a été affaiblie. R-06 exige désormais davantage (points comparables = classés + autres, ET
comparables + effets de périmètre = total, ET total = variation publiée) ; B-21 compare le contrat affiché à celui que
renvoie l'API au lieu d'un numéro figé ; J2 interdit en plus les faux vides ; J2b est ajouté.

## 3. Recettes M06 rejouées sur le candidat final `2e3b575` (serveur QA isolé 8061 + worker de file)

Une recette à la fois (script hors dépôt `recettes_l10l_c.sh`, étiquette `l10f`), sorties dans
`%LOCALAPPDATA%\Horizon-QA\horizon-qa-m06-l00-ow8qpoi1\perf_l10\recettes_2e3b575\`. Données synthétiques.

| Recette | `46ed504` (2e passe) | `2e3b575` (passe finale) |
|---|---|---|
| `recette_m06_l01.mjs` | 19/19 | **19/19** [T] |
| `recette_m06_l02.mjs` (UX-14 compris) | 102/102 | **102/102** [T] |
| `recette_m06_l03.mjs` | 45/45 | **45/45** [T] |
| `recette_m06_l03_session.mjs` | 16/16 | **16/16** [T] |
| `recette_m06_l03_ux28.mjs` | 8/8 | **8/8** [T] |
| `recette_m06_l05.mjs` (organisation B comprise) | 27/27 | **27/27** [T] |
| `recette_m06_l06.mjs` | 43/43 | **43/43** [T] |
| `recette_m06_l07.py` | 17/17 | **17/17** [T] |
| `recette_m06_l08.py` | 40/40 | **40/40** [T] |
| `recette_m06_l08_g.py` | 8/8 | **8/8** [T] |
| `recette_m06_l09.mjs` | 18/18 | **18/18** [T] |
| `recette_m06_l09_bis.mjs` (navigateur) | 18/18 | **18/18** [T] |
| `recette_m06_l09_bis.py` (HTTP) | 16/16 | **16/16** [T] |
| `recette_m06_l09_sec.mjs` | 10/11 (C7, §3 bis) | **11/11** [T] |
| `recette_transversale_m06_l08.py` | 17/17 | **17/17** [T] |
| `recette_transversale_m06_l09.py` | 9/9 (17/17 étapes) | 9/9 contrôles, **16/17 étapes** (§3 ter) ; après correction de la recette (`1a57652`) : **17/17 étapes, 9/9** [T] |
| `recette_transversale_m06_l09_sec.py` | 7/7 | **7/7** [T] |
| `recette_m06_l10.mjs` (E, F, H, J dont J2b) | 21/21 | **21/21** [T] |
| `recette_scene_m06.mjs` (prototypes) | 32/32 | **32/32** [T] |

Total sur `2e3b575` : **474 contrôles sur 474** réussis (19 recettes) ; en plus, 16 des 17 étapes de parcours de la
transversale L09 ont réussi : l'étape 03 a échoué à cause de la recette (§3 ter), et elle réussit après correction.

**3 bis. C7 sur `46ed504`.** La recette ouvrait l'onglet « Espaces » par un nouveau chargement de page ; le retour
arrière rechargeait donc un document, dont le focus reste au début depuis UX-111 (comportement voulu : lien
d'évitement atteignable). Dans l'application, changer d'onglet est une navigation interne : C7 l'exerce désormais
ainsi et exige toujours un focus conservé (`eb22d72`, aucune ligne applicative modifiée).

**3 ter. Étape 03 de la transversale L09 sur `2e3b575`.** L'organisation QA, réutilisée par quatre campagnes, compte
61 espaces ; la recette ne lisait que la première page (50). L'espace créé existait, à l'état « empty », en page 2
(vérifié par l'API). La recette parcourt désormais toutes les pages (`1a57652`, aucune ligne applicative modifiée).

## 4. Suites automatiques

| Suite | Commande | SHA | Résultat |
|---|---|---|---|
| CI complète (Linux 3.11, Windows 3.11/3.14, ui-a11y, entraînement, import worker) | `gh workflow run ci.yml --ref feature/m06-l10` | `3faa04a` | **6/6** (run 53175364630) [T] |
| CI complète | idem | `46ed504` | **6/6** (run 53186826929) [T] |
| CI complète | idem | `2e3b575` | **6/6** (run 53191598567) [T] |
| CI complète | idem | dernier SHA poussé | voir `RAPPORT_L10.md` §2 |
| M06 Python (unit, integration, e2e) | `pytest tests/**/test_m06_*` | `3faa04a` | 249 réussis [T] |
| M06 Python | idem | `1a57652` (code de `2e3b575`) | **249 réussis** (92 s) [T] |
| M02 sécurité (6 fichiers) | `pytest` ciblé | `3faa04a` | 36 réussis [T] |
| M03 (`tests/module03`) | `pytest tests/module03` | `3faa04a` | 1 005 réussis [T] |
| M04 | `pytest` ciblé | `3faa04a` | 551 réussis [T] |
| M05 | `pytest` ciblé | `3faa04a` | 521 réussis, **12 échecs locaux** : garde-fou RAM des runners L11-BIS / L11-TRANSFERT (« RAM libre 1,15 à 1,57 Gio < 2,0 Gio ») ; passés en CI [T] |
| Interface (`node:test`) | `node --test tests/web/*.test.mjs` | `46ed504` | **127/127** [T] |
| Lint bloquant | `flake8 … --select=E9,F63,F7,F82` | `46ed504` | **0** [T] |
| Suite Python complète locale | `pytest tests` | `3faa04a` | **non concluante** : un premier essai est invalide (environnement QA chargé dans le shell : « Invalid host header »), le second a été interrompu (20 % en 16 min, RAM ≈ 1,5 Go libre). Règle du propriétaire : suite complète par la CI, verte ci-dessus |

## 5. Critères du plan de validation (`PLAN_VALIDATION.md`)

| ID | État | Preuve |
|---|---|---|
| V-NR-01 | **vert** | CI 6/6 sur `3faa04a` et `46ed504` |
| V-NR-02 (recettes navigateur M05) | **réserve** | `browser_recette_m05_l10.mjs` / `recette_m05_l10.py` utilisent la graine 50599, **consommée et interdite** : non rejouées. Couverture de substitution : recettes M06 L05 (27/27), L10 F5, parcours personas appro, suites M05 Python |
| V-NR-03 (recettes M04 et M03) | **vert** après UX-113 | §6 |
| V-ROLE-01 | **vert** | recette L10 J4, personas lecteur (8 entreprises, 0 action d'écriture visible), L09-SEC, transversales |
| V-ISO-01 / 02 | **vert** | recette L10 J6 et E6, L05 organisation B, L02, L09-SEC |
| V-SEC-01 | **vert** | CSP et CSRF inchangés ; `vercel.json` inchangé ; M02 36/36 ; voir `MATRICE_DROITS_ET_ISOLATION.md` |
| V-DATA-01 à 03 | **vert** | `MATRICE_COHERENCE_DONNEES.md` ; L06 43/43 (unités, devises, réconciliation) ; L07, L08 |
| V-A11Y-01 | **vert** (automatique) | §6 bis : 0 constat, contrôles négatifs 13/13 ; aucune revendication WCAG |
| V-A11Y-02 | **partiel** | clavier seul et zoom : recettes et audit ; **lecteur d'écran non passé** (aucune installation sans autorisation) ; procédure dans `BILAN_ACCESSIBILITE_L10.md` |
| V-RESP-01 | **vert** (automatique) | audit 320 à 1920 px, simple / expert, clair / sombre : 0 débordement ; troncatures de libellés UX-109 (P3, ouvert) observées sur captures |
| V-PERF-01 | **non tenu** | page prête et JS initial tenus ; **tas +60,8 % à 50 navigations** (seuil ± 10 %), UX-101 ouvert ; `RESULTATS_PERFORMANCE_L10.md` |
| V-UX-01 | **non réalisée** | aucun participant réel ; protocole prêt (`PROTOCOLE_TEST_UTILISATEURS.md`) ; personas = simulations |
| V-VIS-01 | **observé, non validé** | 128 captures, avant / après ; validation du propriétaire facultative, non réalisée |

## 6. Recettes M03 et M04 existantes (V-NR-03)

Chaque recette exige des comptes **neufs** : un dossier QA neuf et marqué par exécution
(`%LOCALAPPDATA%\Horizon-QA\horizon-qa-m06-l10-nr03-*`), uvicorn 8062 et worker de file propres, arrêtés par PID.
Entraînements réels, l'un après l'autre. Aucune graine réservée (graines d'interface des scripts).

| Recette | Première exécution (`eb22d72`) | Analyse | Après correction (`2e3b575`, contenu identique non commité au moment de l'exécution) |
|---|---|---|---|
| `recette_m04_l10.py` (HTTP, 81 contrôles) | **81/81** | — | inchangée (aucun Python modifié) |
| `browser_recette_m04_l10.mjs` | 31/35 | **UX-113** : carte du CA « 66 € / non calculable » sans devise nommée (API juste : `{"EUR": 65,7, "inconnue": null}`) ; en-tête « Prévision » sans la précision « pas la médiane » (perdue en M06-L03). Deux assertions écrites pour l'interface M04 (fourchette sur les lignes d'historique, graphique total masqué) alignées sur la Synthèse M06 sans relâcher la règle | **35/35** |
| `http_recette.py run` (M03, HTTP) | **144/144** | — | **144/144** (second dossier neuf) |
| `browser_recette.mjs` (M03, navigateur) | 59/60 | mémoire bien réutilisée et dite colonne par colonne (« vous avez confirmé… ») ; l'assertion cherchait un autre mot. Contrôle durci (≥ 3 colonnes). Observation **UX-114** (P3, ouvert) : date ISO dans cette phrase, produite par le moteur en lecture seule | **60/60** (second dossier neuf) |

## 6 bis. Audit d'accessibilité et de réactivité

Commande : `python -X utf8 tests/e2e/run_ui_audit.py [--rapide] --out …` (serveur, worker et données propres à
l'audit, graine d'interface 6401), sans l'environnement QA chargé dans le shell.

| Audit | Navigateur | SHA | Configurations | Contrôles négatifs | Application | Constats |
|---|---|---|---|---|---|---|
| Complet | Microsoft Edge | `1a57652` (code de `2e3b575`) | 666 | **13/13** | **49/49** | **0** [T] |
| Rapide | Google Chrome (même moteur Blink : ce n'est pas un second moteur) | `1a57652` (code de `2e3b575`) | 242 | **13/13** | **49/49** | **0** [T] |

Firefox (Gecko) et Safari (WebKit) n'ont pas été testés : les piloter demanderait une dépendance ou une installation
non autorisée. Aucun lecteur d'écran n'a été utilisé. Détail : `BILAN_ACCESSIBILITE_L10.md`.

## 7. Commits documentaires postérieurs au candidat

Les documents de L10 (matrices, rapport, galerie) sont committés **après** la recette, séparément ; ils ne modifient
aucun fichier exécuté par l'application. Liste et SHA : `RAPPORT_L10.md` §1.

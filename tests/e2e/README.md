# Recettes de bout en bout (hors runtime de production)

Outils de recette du module 03, exécutés contre un serveur **isolé** (port dédié, `WORKSPACES_DIR` synthétique,
comptes synthétiques créés à la volée). Ils ne sont pas collectés par pytest et n'ajoutent aucune dépendance au
runtime : Python + httpx (déjà requis) pour la recette HTTP, Node ≥ 22 et Microsoft Edge (ou Chrome) déjà
installés pour la recette navigateur, pilotée par le protocole DevTools sans Playwright ni Selenium.

```
# 1. comptes synthétiques (WORKSPACES_DIR pointant vers un dossier QA neuf)
python -X utf8 tests/e2e/http_recette.py prepare
# 2. serveur isolé : uvicorn src.serve.api:app --port 8017 (HORIZON_ENV=development, HORIZON_COOKIE_SECURE=0)
# 3. recette HTTP (48 contrôles dont 11 L04, JSON sur la sortie standard)
python -X utf8 tests/e2e/http_recette.py run 8017      # WORKSPACES_DIR identique au serveur
# 4. recette navigateur (26 contrôles dont 6 L04, captures et textes dans <preuves>)
node tests/e2e/browser_recette.mjs 8017 <identifiants.json> <preuves> <dossier des fichiers CSV>
```

Le fichier d'identifiants est écrit dans le dossier temporaire (`HORIZON_RECETTE_CREDS` pour le déplacer), jamais
dans le dépôt. Les fichiers CSV de la recette navigateur (`ventes_jjmm_ambigu.csv`, `ventes_iso.csv`, `ventes_quarantaine.csv`,
produits par `make_files.py`) sont synthétiques. Chaque recette suppose des comptes **neufs** (`prepare` dans un
`WORKSPACES_DIR` vide) : la mémoire d'organisation d'une exécution précédente fausserait les contrôles « rien appris » ; voir `RAPPORT_L04.md`.

## Recette M05-L09 (stocks)

Serveur isolé lancé avec le contrôle de contexte d'entraînement **actif** ; la préparation en processus (import des
ventes, entraînement léger M04) le désactive pour elle seule (`HORIZON_ENV=development`,
`HORIZON_ENFORCE_TRAINING_CONTEXT=0`, D-M05-87). Graine 50597 (consommée).

```
python -X utf8 tests/e2e/http_recette.py prepare                       # comptes neufs
python -X utf8 tests/e2e/recette_m05_l09.py 8031 <qa>/recette_http.json  # scénarios A à O (53 contrôles)
node tests/e2e/browser_recette_m05_l09.mjs 8031 <creds.json> <qa>/preuves <qa>/recette_http.json   # Edge, 375/768/1366 px
```

Preuves archivées : `docs/module_05/benchmark/l09/recette/` (sans identifiants).

## Recette M05-L10 (suivi des décisions, promotions, fraîcheur, tâche de fond)

Graine 50599 (réservée à cette recette, **consommée** le 28/12/2026). Serveur isolé lancé avec
`HORIZON_ENV=development`, `HORIZON_COOKIE_SECURE=0`, `HORIZON_WARMUP=0` et `HORIZON_TODAY=2025-08-23` (lendemain du
dernier jour de ventes synthétiques : décision du jour). La préparation en processus utilise
`HORIZON_ENFORCE_TRAINING_CONTEXT=0` pour elle seule (comme L09).

```
python -X utf8 tests/e2e/http_recette.py prepare                          # comptes neufs, WORKSPACES_DIR vide
python -X utf8 tests/e2e/recette_m05_l10.py 8041 <qa>/recette_http.json   # 46 contrôles (§21)
node tests/e2e/browser_recette_m05_l10.mjs 8041 <creds.json> <qa>/preuves <qa>/recette_http.json   # 52 contrôles, Edge
```

Le scénario navigateur dépend de l'état laissé par la recette HTTP (jeu périmé après une correction antidatée) :
rejouer les deux sur un dossier neuf. Preuves archivées : `docs/module_05/benchmark/l10/recette/` (identifiants
masqués ; captures 320, 390 et 1 366 px, clair, sombre, simple et expert ; textes des pages 768 et 1 920 px).

## Recette M05-L10-BIS (stabilisation : mobile, débordements, annulation)

Mêmes commandes que la recette L10, sur un dossier neuf et le même serveur isolé (port 8041) : rejeu **technique**
des données de la graine 50599 déjà consommée, sans aucune mesure scientifique. Le scénario navigateur ajoute
`componentOverflow()` (aucun bouton, lien, tableau, graphique, paragraphe ou badge hors de sa carte, du tiroir ou de
la fenêtre, sauf zone à défilement horizontal) à 320, 375, 768 et 1 366 px, modes simple / expert, thèmes clair /
sombre, et des données extrêmes injectées côté navigateur (identifiants très longs, nombres × 1 234 567). Résultat
du 28/12/2026 : HTTP 46/46, navigateur 86/86. Preuves : `docs/module_05/benchmark/l10bis/recette/`.

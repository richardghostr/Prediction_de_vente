# Prototypes M06 : directions visuelles (L00) et pistes L01

Ces prototypes servent à **choisir une direction artistique**. Ce ne sont pas l'application Horizon.

- Les données sont **synthétiques** et identiques pour les trois directions (`shared/data.js`, graine fixe).
- Aucune donnée réelle n'est utilisée et aucun modèle Horizon n'est appelé.
- La « prévision » est une moyenne par jour de semaine, à titre d'illustration seulement. Les niveaux A/B/C reprennent les libellés de production. Leurs règles sont simplifiées.
- Aucun serveur, aucune connexion, aucune dépendance externe. Il suffit d'ouvrir les fichiers HTML dans un navigateur.

## Ouvrir sous Windows

1. Dans l'Explorateur, ouvrez le dossier `docs\module_06\prototypes` du dépôt (ou du worktree).
2. Double-cliquez sur `index.html`. La page de comparaison s'ouvre dans votre navigateur par défaut (Edge, Chrome ou Firefox).

Vous pouvez aussi l'ouvrir depuis PowerShell, à la racine du dépôt :

```powershell
start docs\module_06\prototypes\index.html
```

Pour ouvrir une direction en plein écran :

```powershell
start docs\module_06\prototypes\a-executive\index.html
start docs\module_06\prototypes\b-operational\index.html
start docs\module_06\prototypes\c-signature\index.html
start docs\module_06\prototypes\d-signature-pro\index.html
start docs\module_06\prototypes\s-scene-decision\index.html
```

Versions autonomes en un seul fichier (CSS et JavaScript intégrés, utiles pour un envoi par courriel ou une
ouverture hors du dépôt) : `horizon-signature-pro.html` (D) et `horizon-scene-decision.html` (scène S).
Elles se régénèrent depuis les sources avec `python docs/module_06/prototypes/build_standalone.py`.

```powershell
start docs\module_06\prototypes\horizon-scene-decision.html
```

Pour voir le rendu mobile, ouvrez les outils de développement (F12), puis le mode appareil (Ctrl+Maj+M). La page de comparaison affiche aussi chaque direction dans un cadre de 390 px de large.

## Contenu

| Dossier | Direction | Écran d'accueil |
|---|---|---|
| `a-executive/` | A. Executive Intelligence | `#accueil` |
| `b-operational/` | B. Operational Intelligence | `#file` (file de travail) |
| `c-signature/` | C. Horizon Signature | `#accueil` |
| `d-signature-pro/` | D. Signature Pro (L01) | `#accueil` ; états par `?state=` (voir le bandeau Démonstration) |
| `s-scene-decision/` | S. Scène de décision (L01, brief du 28/12) | `#/liste`, puis `#/produit/cafe` |
| `shared/` | données synthétiques, formats, agrégats par unité, graphiques SVG accessibles | — |

Écrans communs : tableau de bord, ventes (`#ventes`), prévisions (`#previsions`), priorités de stock (`#stocks`) et fiche produit (`#produit/N%7CBEU-250`).

Les écrans grisés (Données, Modèles) sont hors périmètre.

## Captures

Pour régénérer les captures (Edge headless, aucune dépendance npm) :

```powershell
node tests/e2e/capture_prototypes_m06.mjs docs/module_06/prototypes docs/module_06/captures/prototypes a,b,c
```

Résultats : `docs/module_06/captures/prototypes/`, avec `rapport_captures_prototypes.json`.

Recettes navigateur des pistes L01 (contrôles, débordements de 320 à 1 920 px, clavier, contrastes, captures) :

```powershell
node tests/e2e/recette_prototype_d.mjs docs/module_06/prototypes docs/module_06/captures/prototypes/d-signature-pro docs/module_06/captures/prototypes/d-signature-pro/rapport_recette_d.json
node tests/e2e/recette_scene_m06.mjs docs/module_06/prototypes <dossier de sortie> <rapport.json> [dossier des images de la séquence]
```

La scène S ne lit que des réponses figées (`s-scene-decision/scene-data.js`, données fictives produites une fois
hors navigateur) : le prototype ne calcule aucune projection. Dans le produit, le serveur fera tous les calculs.

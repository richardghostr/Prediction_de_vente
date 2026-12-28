# Prototypes M06-L00 : trois directions visuelles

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
```

Pour voir le rendu mobile, ouvrez les outils de développement (F12), puis le mode appareil (Ctrl+Maj+M). La page de comparaison affiche aussi chaque direction dans un cadre de 390 px de large.

## Contenu

| Dossier | Direction | Écran d'accueil |
|---|---|---|
| `a-executive/` | A. Executive Intelligence | `#accueil` |
| `b-operational/` | B. Operational Intelligence | `#file` (file de travail) |
| `c-signature/` | C. Horizon Signature | `#accueil` |
| `shared/` | données synthétiques, formats, agrégats par unité, graphiques SVG accessibles | — |

Écrans communs : tableau de bord, ventes (`#ventes`), prévisions (`#previsions`), priorités de stock (`#stocks`) et fiche produit (`#produit/N%7CBEU-250`).

Les écrans grisés (Données, Modèles) sont hors périmètre.

## Captures

Pour régénérer les captures (Edge headless, aucune dépendance npm) :

```powershell
node tests/e2e/capture_prototypes_m06.mjs docs/module_06/prototypes docs/module_06/captures/prototypes a,b,c
```

Résultats : `docs/module_06/captures/prototypes/`, avec `rapport_captures_prototypes.json`.

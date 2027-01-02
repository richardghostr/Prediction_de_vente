# Ouvrir la galerie de revue finale (M06-L10)

La galerie est un fichier HTML autonome : aucun serveur, aucun réseau, aucune installation.

1. Depuis un clone du dépôt, ouvrez `docs/module_06/revue_finale/index.html` dans Edge, Chrome ou Firefox
   (double-clic, ou glisser le fichier dans une fenêtre du navigateur).
2. Choisissez l'appareil (ordinateur 1366 × 900 ou mobile 390 × 844) et le thème (clair ou sombre) en haut de la page.
3. Cliquez sur une vignette pour l'ouvrir en grand. Échap ou « Fermer » pour revenir. Pour les vues qui existaient en
   M06-L00, les boutons « Avant (L00) » et « Après (L10) » basculent entre les deux captures.
4. « Trois parcours en captures » : Piloter, Approvisionner, Préparer. Ce sont des **séquences d'images fixes**, à
   faire défiler avec « Image suivante » : ce ne sont pas des vidéos, et aucun temps n'y est mesuré.

Contenu et provenance :

- `captures/NN-<appareil>-<thème>.webp` : 32 vues × 4 variantes, WebP qualité 72, prises par
  `tests/e2e/captures_m06_l10.mjs` sur le SHA indiqué dans `captures/captures.json` (serveur isolé, données
  synthétiques, Edge sans tête).
- « Avant » : `../captures/avant/*.png` (audit M06-L00).
- Police : Inter locale du dépôt (`src/web/assets/fonts`), repli système si le fichier est ouvert hors du dépôt.

Régénérer : lancer un serveur QA isolé (jamais le port 8000, jamais `workspaces/`), puis
`node tests/e2e/captures_m06_l10.mjs <port> <creds.json> docs/module_06/revue_finale/captures <sha>` et reconstruire
`index.html` à partir de `captures.json` (`python tests/e2e/build_gallery_m06_l10.py docs/module_06/revue_finale tests/e2e/gallery_m06_l10.template.html`). Aucune donnée personnelle, aucun jeton, aucun lien
d'invitation ne doit apparaître : les comptes sont synthétiques (`@example.invalid`).

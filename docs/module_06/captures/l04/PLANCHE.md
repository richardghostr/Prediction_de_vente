# Planche M06-L03 / L04

Instance QA isolée (port 8061, `HORIZON_TODAY=2025-08-23`), données synthétiques, Edge sans interface. Produite par
`node tests/e2e/planche_m06_l04.mjs` : 16 captures, aucune erreur JavaScript, aucun débordement horizontal de page.

| Capture | Ce qu'elle montre |
|---|---|
| [01 connexion 1366 clair](01-connexion-1366-light.png) · [sombre](01-connexion-1366-dark.png) · [390](01-connexion-390-light.png) | connexion, bascule de thème hors du formulaire |
| [02 connexion, erreur (390)](02-connexion-390-erreur.png) | message associé aux champs marqués invalides |
| [03 Synthèse 1366×768](03-synthese-1366x768.png) | premier écran : périmètre, fraîcheur, période, situation compacte, indicateurs, graphique et priorités |
| [04 Synthèse 1920×1080](04-synthese-1920x1080.png) | largeur exploitée (contenu jusqu'à 1 680 px) |
| [05 Synthèse 390](05-synthese-390-mobile.png) · [06 Synthèse 320](06-synthese-320-mobile.png) | mobile, pleine page |
| [07 sombre, mode expert](07-synthese-1366-sombre-expert.png) | provenance du modèle visible en mode expert seulement |
| [08 données obsolètes](08-synthese-donnees-obsoletes.png) | ventes vieilles de 391 jours : alerte en premier, « période passée », fiabilité repliée |
| [09 texte long Unicode 1366](09-texte-long-unicode-1366.png) · [10 à 320](10-texte-long-unicode-320.png) | nom d'espace et de produits extrêmes (balises affichées comme texte) |
| [11 prévisions, tableau](11-previsions-tableau-1366.png) | tableau légendé, tri annoncé |
| [12 Synthèse en tableau](12-synthese-graphique-en-tableau.png) | bascule graphique → tableau, mêmes valeurs, contexte conservé |
| [13 Fiabilité : graphique et alternative](13-fiabilite-graphique-et-alternative.png) | « Voir en tableau » sous le graphique |
| [14 focus clavier](14-focus-clavier-visible.png) | contour de focus visible (9 tabulations depuis le haut) |

Rapports d'audit : [avant](audit_avant.json) (125 écarts, mode rapide) · [après](audit_apres.json) (170 configurations,
0 écart) · [audit autonome, jeu CI](audit_autonome_local.json) (négatifs 12/12, application 13/13, 180 configurations).

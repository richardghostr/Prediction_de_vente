# M06 — Matrice de validation d'accessibilité (L04)

**Statut.** Objectif de conception : WCAG 2.2 niveau AA. **Aucune conformité n'est revendiquée** : la matrice dit, critère
par critère, ce qui a été contrôlé automatiquement, ce qui a été vérifié à la main, et ce qui ne l'a pas été.

- **Auto** : contrôle exécuté par `tests/e2e/a11y_m06_l04.mjs` (règles `a11y_rules.mjs`), dans la CI (job `ui-a11y`) et sur
  l'instance QA. Chaque règle est d'abord éprouvée sur une page de défauts volontaires (`fixtures/a11y_defauts.html`) :
  elle doit les détecter (12/12).
- **Manuel** : vérification visuelle ou au clavier réellement faite pendant L04 (captures `captures/l04/`).
- **Absent** : non vérifié. À ne pas présenter comme acquis.

Lecteur d'écran : **NVDA n'est pas installé sur le poste**, aucun essai réel n'a été fait. Les noms, rôles et états sont
lus dans l'arbre d'accessibilité calculé par le navigateur (Chrome / Edge, protocole CDP) ; cette inspection ne remplace
pas un essai avec un lecteur d'écran (procédure §5).

## 1. Périmètre mesuré

| Axe | Valeurs |
|---|---|
| Pages | connexion ; Synthèse ; Prévisions ; Événements ; Fiabilité / Modèles ; Données ; Compléter ; Stocks (aperçu, produits, suivi, fournisseurs, préparation, imports) ; Analyses des ventes (vue générale, détail magasin × produit, vues enregistrées ; M06-L06, aussi au zoom 200 et 400 %) ; espace sans données (Synthèse, Prévisions, Modèles, Données, Stocks) |
| Composants | palette (Ctrl+K), menu des espaces, fenêtre des membres, aide des raccourcis, fiche d'une série, tiroir de navigation, sélecteur de magasin, bascule graphique / tableau |
| Largeurs (px) | 320, 360, 375, 390, 412, 768, 1024, 1280, 1366, 1440, 1920 ; zoom 200 % (1 280 px à l'échelle 2) et 400 % (à l'échelle 4) |
| Thèmes et modes | clair simple, sombre expert (1 366 px) ; clair simple à toutes les largeurs ; connexion claire et sombre (320, 390, 1 366) |
| Données | espace QA complet (multi-unités, deux magasins, stocks, recommandations) ; en CI : jeu synthétique léger entraîné + espace vide |

## 2. Critères

| Critère WCAG 2.2 | Méthode | Résultat L04 |
|---|---|---|
| 1.1.1 Contenu non textuel | Auto : tout `.chart` a `role="img"`, un nom ≥ 12 caractères et un tableau équivalent dans son bloc | conforme sur le périmètre mesuré |
| 1.3.1 Information et relations | Auto : un seul `h1` visible, aucun niveau sauté, `main`, tableaux nommés (`caption`) avec en-têtes ; Manuel : relecture des tableaux équivalents | conforme sur le périmètre ; ordre de lecture non vérifié avec un lecteur d'écran |
| 1.4.1 Utilisation de la couleur | Manuel : variations (flèche + texte), états (icône + libellé), séries (légende + tableau) | vérifié visuellement |
| 1.4.3 Contraste (texte) | Auto : rendu réel, fond composé (transparences, dégradés au pire cas), texte HTML et SVG, deux thèmes ; 4,5:1 (3:1 grand texte) | 0 écart (3 avant) |
| 1.4.4 Redimensionnement du texte | Auto : zoom 200 % sans débordement ni troncature | 0 écart |
| 1.4.10 Redistribution | Auto : 320 px et zoom 400 % sans défilement horizontal de page (tableaux 2D : défilement local autorisé) | 0 écart (2 avant) |
| 1.4.11 Contraste non textuel | Palette des données validée (`validate_palette.js`) : bleu, orange, vert ≥ 3:1 sur les surfaces des deux thèmes ; focus ≥ 3:1 (4,37:1 clair, 9,56:1 sombre) | conforme ; le gris de comparaison est une couleur de contexte |
| 1.4.12 Espacement du texte | Auto (L05) : espacements du critère injectés (`SPACING_CSS` : interligne 1,5, paragraphes 2, lettres 0,12, mots 0,16 em) sur la situation, la file, la fiche, le suivi et les fournisseurs, à 1 366 et 390 px ; texte rogné ou débordant signalé (règle `espacement-texte`, éprouvée sur `#d-espacement`) | **auto, espace Approvisionner seulement** ; autres vues : absent |
| 1.4.13 Contenu au survol | Auto (L05) : infobulle de la projection de stock ouverte au clavier, annoncée, masquée par Échap sans perte de focus | **auto, projection de stock seulement** ; autres graphiques : absent |
| 2.1.1 Clavier | Auto : parcours Tab sur chaque page (jusqu'à 45 arrêts), dialogues ouverts au clavier | conforme sur le périmètre |
| 2.1.2 Pas de piège | Auto : Échap ferme chaque couche et rend le focus ; Tab bouclé dans les fenêtres | conforme |
| 2.1.4 Raccourcis à une touche | Auto : ignorés pendant une saisie et quand une couche est ouverte ; L05 : préférence « raccourcis à une touche » dans l'aide des raccourcis (persistante, `horizon.single_keys`), `j` actif puis sans effet une fois désactivé ; Ctrl K et Échap restent actifs | **auto** (UX-45 résolu, D-M06-55) |
| 2.2.2 / 2.3.3 Mouvement | Auto : `prefers-reduced-motion: reduce` émulé, aucune transition ni animation résiduelle ; aucun clignotement | conforme |
| 2.4.1 Contourner des blocs | lien « Aller au contenu » (L02) | présent |
| 2.4.2 Titre de page | Auto : `document.title` non vide | conforme |
| 2.4.3 Ordre du focus | Manuel : capture du parcours clavier (`14-focus-clavier-visible.png`) | vérifié sur la Synthèse seulement |
| 2.4.7 Focus visible | Auto : contour ou ombre à chaque arrêt de tabulation | conforme |
| 2.4.11 Focus non masqué | Auto : le centre de l'élément focalisé n'est pas couvert (en-têtes collants, barre supérieure) | conforme ; un masquage partiel n'est pas détecté |
| 2.5.8 Taille des cibles | Auto : 24 × 24 px, exceptions d'espacement et des liens dans une phrase ; 44 px pour les commandes principales sous 600 px | 0 écart (42 avant) |
| 3.1.1 Langue | Auto : `lang="fr"` | conforme |
| 3.3.1 / 3.3.2 Erreurs, étiquettes | Auto : champ sans nom = écart ; Manuel : connexion (champs obligatoires annoncés, erreur 401 associée par `aria-describedby`, `aria-invalid`) | conforme sur la connexion ; les autres formulaires ne sont contrôlés que pour leurs noms |
| 4.1.2 Nom, rôle, valeur | Auto : arbre d'accessibilité du navigateur, aucun bouton, lien, champ, onglet ni tableau sans nom | 0 écart |
| 4.1.3 Messages d'état | Auto : régions `status` / `alert` présentes ; Manuel : annonces de l'entraînement et du calcul des stocks relues dans le code (une région par tâche, texte remplacé, pas d'ajout) | non entendu avec un lecteur d'écran |

## 3. Clavier (vérifié automatiquement à chaque exécution)

Tab et Maj+Tab sur chaque page ; Ctrl+K (palette) ; menu des espaces ; fenêtre des membres ; aide « ? » ; fiche d'une série ;
tiroir de navigation sous 1 080 px ; Échap rend le focus au bouton d'origine ; raccourci « 2 » ignoré dans un champ de
recherche (le caractère est saisi, la rubrique ne change pas) ; bascule graphique ↔ tableau sans perte du contexte
(adresse inchangée) ; magasin hors des 2 000 premiers trouvé, choisi et conservé par lien (réponses serveur simulées).

## 4. Limites de l'automatisation

- Le contraste est mesuré sur le texte ; les icônes seules et les tracés ECharts ne le sont que par la palette.
- La troncature (`tronque`) est un avertissement : une ellipse volontaire avec nom complet accessible reste possible.
- Le parcours clavier s'arrête au premier tour complet ou à 45 arrêts ; les pages très longues ne sont pas parcourues en entier.
- Aucun jugement sur la pertinence d'un texte alternatif, la clarté d'un message ou la charge cognitive.

## 5. Procédure manuelle avec un lecteur d'écran (à faire ; non réalisée en L04)

Matériel : Windows, NVDA (version stable), Edge ou Firefox ; instance QA isolée, jeu synthétique ; 30 minutes.

1. **Connexion** : Tab jusqu'au formulaire ; NVDA annonce « Adresse e-mail, modifiable, obligatoire ». Valider vide puis avec
   un mauvais mot de passe : l'erreur est lue une fois, le champ est annoncé « invalide ».
2. **Synthèse** : touche `H` (titres) : un seul niveau 1, puis la situation et les indicateurs ; `D` (régions) : bandeau,
   navigation, principal. La situation « Aucune alerte connue au … » est lue avec sa date.
3. **Graphique** : `G` atteint l'image « Ventes observées et prévues… » ; Entrée sur « Tableau » : `T` atteint le tableau,
   légende lue, Ctrl+Alt+flèches lisent les en-têtes de colonne avec chaque valeur (unité comprise).
4. **Fenêtres** : Ctrl+K, puis Échap ; « ? », puis Échap ; NVDA annonce le titre de la fenêtre à l'ouverture et le bouton
   d'origine à la fermeture.
5. **Stocks** : lancer « Recalculer » ; l'état du calcul est annoncé une fois, puis le résultat, sans répétition.
6. **Fiabilité** : un entraînement en cours annonce sa progression sans interrompre la lecture à chaque étape.

Consigner pour chaque étape : attendu, entendu, écart, gravité. Toute annonce manquante devient un défaut `UX-…`.

## 6. Résultats L06 (31/12/2026)

Audit complet `a11y_m06_l04.mjs` étendu aux analyses des ventes : **24/24, 0 constat**
(`captures/l06/audit_l06_complet.json`). Deux écarts corrigés pendant le lot : débordement à 320 px (tableau de
réconciliation de 352 px, sélecteur de niveau), et cibles des liens « fiche stock » et « prévision » (60 × 14 px).
Recette L06 : mouvement réduit, thème sombre, mode expert, 390 px sans débordement. Graphiques des analyses : nom
accessible et tableau équivalent construits sur les mêmes valeurs. La période et la référence se distinguent par la
couleur **et** par le trait (plein, tirets), plus un point creux pour une valeur partielle ; un trou dans la courbe
signale une valeur inconnue, jamais 0. Barres divergentes étiquetées en valeur.
Toujours non réalisé : essai avec un lecteur d'écran réel (§5).

## 7. Résultats L07 (31/12/2026)

Audit `a11y_m06_l04.mjs` étendu à l'univers Prévoir (horizon non évalué `forecasts?h=28`, « Préparer les prévisions »
`models?tab=preparer`, fiche prévisionnelle `forecasts?serie=…`, Événements au zoom) : rapide et complet **24/24,
0 constat** (complet : 292 configurations, 370,9 s), négatif 13/13 (`captures/l07/audit_l07_rapide.json`,
`audit_l07_complet.json`). Graphique signature : nom accessible et tableau équivalent sur les mêmes valeurs (absence =
« non disponible ») ; observé et prévision distingués par la couleur **et** le trait ; zone non évaluée nommée dans le
tracé, l'info-bulle et le tableau ; horizons non évalués signalés par un texte, jamais par la couleur seule. Observé
sur captures : 320, 390, 768, 1 366, 1 920 px, clair et sombre. Toujours non réalisé : essai avec un lecteur d'écran
réel (§5).

## 8. Résultats L08 (01/01/2027)

Audit `a11y_m06_l04.mjs` étendu au centre de données (`data?tab=apercu`, `importer`, `qualite`, `historique`), à la
saisie d'inventaire groupée (`stocks?tab=preparation&form=stock_snapshot`) et, pour l'espace vide, à la première
utilisation et à l'assistant de dépôt. Rapide et complet : **24/24, 0 constat** (complet : 361 configurations,
`captures/l08/audit_l08_complet.json`) ; négatif 13/13. Un constat de contraste a été trouvé puis corrigé avant
livraison : la légende « Même période l'an dernier » désactivée était à 2,15:1 (UX-71, défaut L07 révélé par un espace
ayant une comparaison annuelle). Formulaires d'inventaire : groupes `fieldset`/`legend`, `label for`, aide reliée par
`aria-describedby`. Première utilisation : liste ordonnée, étape courante marquée `aria-current="step"`, état en texte
(jamais par la couleur seule). Comparaison de versions : résultat annoncé (`role="status"`). Observé sur captures :
320, 390, 1 366 et 1 920 px, clair et sombre. Toujours non réalisé : essai avec un lecteur d'écran réel (§5).

## 9. Résultats L09 (01/01/2027)

L'audit `a11y_m06_l04.mjs` est étendu aux pages suivantes :
- Mon compte (profil, préférences, mot de passe et session, droits) ;
- Administration (organisation, membres, espaces, calendriers et paramètres, activité).

Ces pages sont auditées aux 11 largeurs de 320 à 1 920 px, en clair et en sombre, en modes simple et expert. Les pages Membres, Préférences et Paramètres le sont aussi aux zooms 200 et 400 %.

Contrôles dédiés (`adminAudit`, 1 366 et 390 px) :
- fenêtre de rôle : nommée, focus à l'intérieur, récapitulatif « passera du rôle » ; Échap la ferme et rend le focus au bouton ;
- fenêtre de retrait : focus initial sur « Annuler » ;
- calendrier : une déclaration incomplète est refusée avant l'envoi, avec un message explicite ;
- mot de passe : une confirmation différente est refusée avant l'envoi ; `autocomplete` vaut `current-password` / `new-password` ;
- lecteur (thème sombre) : aucune entrée Administration ; une adresse d'administration forcée affiche un refus expliqué.

Le contrôle « membres », qui attendait l'ancienne fenêtre, vérifie désormais :
- que le lien « Membres et accès » ouvre la page ;
- que le focus est déplacé dans la page ;
- que le retour arrière ramène à l'origine.

**Complet : 33/33, 0 constat, 494 configurations** (`captures/l09/audit_l09_complet.json`) ; négatif 13/13.

Deux défauts préexistants ont été trouvés par ces contrôles puis corrigés :
- UX-74 : après un lien de navigation, le focus tombait sur `body` ;
- UX-75 : le défilement de la page précédente était conservé sur téléphone.

Tableaux d'administration : en-têtes de colonne et de ligne, légende masquée, affichage empilé sous 640 px avec le libellé de chaque valeur. Messages d'état en `role="status"` ou `role="alert"`. Les préférences sont groupées par `fieldset`/`legend`. Le réglage « animations » suit celui du système : il n'est pas simulé.

Lecteur d'écran réel : NVDA n'est **pas installé** sur le poste (vérifié dans `Program Files` et dans le registre des désinstallations). Il n'a pas été installé. Cet essai reste **non réalisé**.

## 10. Résultats L09-SEC (01/01/2027)

`a11y_m06_l04.mjs` appelle `secAudit` depuis `adminAudit`. Il crée 27 invitations synthétiques `a11y-sec-…` dans
l'organisation QA, les contrôle, puis révoque celles qui restent en attente (aucune suppression). Configurations :
1 366 px clair, 390 px clair, 390 px sombre.

- Bandeau de périmètre : sur Administration et Mon compte, le magasin et la date de ventes sont remplacés par le
  périmètre réel (organisation entière / compte personnel).
- Invitations : liste « En attente » titrée, compteur en `role="status"`, pagination par boutons nommés, focus
  conservé sur la page demandée ; historique en `<details>` ouvert au clavier (Entrée), filtre étiqueté.
- Confirmation de révocation : fenêtre nommée, destinataire, organisation et rôle cités, focus initial sur
  « Annuler », Échap ferme et rend le focus au bouton d'origine ; après une révocation réelle, message en
  `role="status"` et focus sur le titre « En attente ».
- Zoom 200 / 400 % de la page Membres : couvre désormais la section invitations. UX-81 (sélecteur d'espace des
  paramètres trop large à 390 px et à 400 %) trouvé puis corrigé.
- Dernier administrateur : explication textuelle dans la ligne, pas seulement un bouton désactivé.

**Rapide : 49/49, 0 constat** (`captures/l09_sec/audit_l09sec_rapide.json`) ; **négatif : 13/13**
(`audit_l09sec_negatif.json`, chaque défaut injecté est détecté) ; **complet : 49/49, 0 constat, 489 configurations**
(`audit_l09sec_complet.json`, 465 s).

Constat non bloquant UX-85 (adresses coupées à chaque caractère dans le tableau des membres, P3) : **résolu** à la
finalisation (coupure aux points naturels, empilement jusqu'à 960 px ; `ux85_membres.mjs` avant 54/58, après 58/58).
Audit après finalisation : **négatif 13/13, complet 49/49, 0 constat, 489 configurations**
(`captures/l09_sec_fin/a11y_fin_*.json`). Lecteur d'écran réel : toujours **non réalisé** (NVDA absent, non installé).

## 11. M06-L09-BIS — référentiel produits et analyses par classification (01/01/2027)

- Audit bloquant `run_ui_audit.py` étendu : liste, non classés, fiche, import, historique du référentiel ; analyses
  « Par classification » (niveau par défaut et famille) ; espace sans référentiel. Résultat final : **49/49, aucun
  constat, 598 configurations** ; audit négatif 13/13. Constats trouvés puis corrigés avant livraison : débordement à
  320 px (UX-90), cibles de moins de 24 px dans la fiche et la liste (révélées quand la fiche s'est enfin ouverte,
  UX-91).
- Recette navigateur `recette_m06_l09_bis.mjs` : 18/18 (largeurs 320 à 1 920 en clair-simple et sombre-expert,
  zoom 200 et 400 %, clavier sur la fiche, fiche sans calcul, lecteur, liens vers Prévoir et Approvisionner).
- Observé sur la planche `captures/l09_bis/` (20 captures).
- **Non vérifié** : lecteur d'écran réel. Aucune conformité WCAG n'est revendiquée.

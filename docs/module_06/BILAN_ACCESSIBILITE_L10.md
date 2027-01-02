# Bilan d'accessibilité M06-L10 — 01/01/2027

**Aucune revendication de conformité WCAG.** Ce bilan décrit des contrôles automatiques, des contrôles négatifs et
des observations sur captures. Aucun test avec un lecteur d'écran réel n'a été fait (aucun n'est installé sur le
poste ; rien n'a été installé sans autorisation).

Étiquettes : [T] testé automatiquement, [O] observé sur capture, [NV] non vérifié.

## 1. Audits automatiques (`tests/e2e/run_ui_audit.py`, moteur `a11y_m06_l04.mjs`, bloquant en CI : job `ui-a11y`)

| Audit | Navigateur | SHA | Résultat |
|---|---|---|---|
| Négatif (page de défauts volontaires : chaque règle doit sonner) | Edge (Blink) | avant `699742b` | **13/13** [T] |
| Complet (application) | Edge (Blink) | avant `699742b` | **49/49 contrôles, 0 constat, 666 configurations** [T] |
| Complet et négatif sur le SHA candidat | Edge | `2e3b575` | 666 configurations, négatif 13/13, application 49/49, 0 constat |
| Rapide, second navigateur | Chrome (même moteur Blink) | `2e3b575` | 242 configurations, 13/13, 49/49, 0 constat |

Règles vérifiées : titres, débordement horizontal, contraste (≥ 4,5:1 texte, ≥ 3:1 éléments graphiques), cibles
(≥ 24 px ; 44 px pour les actions principales sous 600 px), noms accessibles, graphiques nommés avec alternative en
tableau, tableaux nommés avec en-têtes, texte tronqué, focus visible, espacement du texte.

Couverture : largeurs 320, 360, 375, 390, 412, 414, 768, 1024, 1280, 1366, 1440, 1920 px ; zoom 200 % et 400 % (écran
de 1 280 px) ; clair et sombre ; simple et expert ; émulation tactile sous 800 px ; lecteur et administrateur ;
espace vide ; pages filtrées par classification (Prévisions, Produits à suivre, « non classé »).

**Second moteur** : Firefox et WebKit ne sont pas pilotables sur ce poste sans ajouter une dépendance (pas de
Playwright dans le projet) ; seul Chrome est installé, qui partage le moteur Blink d'Edge. Le second passage est donc
un **second navigateur, pas un second moteur**. La CI Linux rejoue l'audit sous Chromium. Réserve maintenue.

## 2. Clavier et états (recettes)

- Navigation au clavier, lien d'évitement, focus rendu au contenu principal après navigation, fenêtres nommées et
  Échap : recettes L03-L09 (rejouées sur le SHA candidat, voir la matrice) [T].
- Filtres de classification : `div role="group"` nommé, listes natives, ligne de périmètre en `role="status"` ;
  sans référentiel, une phrase explique l'absence de filtres (UX-108) [T].
- Import du référentiel : états d'attente en `role="status"`, zone de dépôt `aria-busy` / `aria-disabled` pendant
  l'envoi (UX-106) [T].
- Erreurs de lecture dans Vos données : désormais annoncées (`role="alert"`, UX-105) [T].
- **Régression trouvée par la recette globale (UX-111)** : depuis UX-74 (L09), le focus allait au contenu dès le
  chargement de la page, et la première tabulation sautait « Aller au contenu ». Corrigé : au chargement, le focus
  reste au début du document ; UX-74 ne s'applique qu'aux navigations internes (recette L02 102/102, L09-SEC C7) [T].
- Lectures en échec dans Historique et versions et Fiabilité des modèles : cartes `role="alert"`, jamais une liste
  vide (UX-112) [T].

## 3. Mouvement

Toutes les transitions et animations sont neutralisées par `prefers-reduced-motion: reduce` (`app.css`, `shell.css`) ;
les graphiques lisent la même préférence (`charts.js`). La zone de dépôt utilise désormais le jeton de durée commun [I].

## 4. Observations sur captures (galerie L10, 128 captures) [O]

- Symbole Horizon lisible à petite taille (barre latérale, connexion, mobile), clair et sombre ; icône d'onglet vectorielle.
- P3 : sur mobile (390 px), des listes déroulantes de filtres tronquent leur libellé (« Tous les fournisseu… ») ;
  la valeur complète reste annoncée par la liste native. Ouvert (UX-109).
- P3 : carte « Chiffre d'affaires » des Analyses : explication tronquée par des points de suspension. Ouvert (UX-109).

## 5. Lecteur d'écran : procédure manuelle (non exécutée)

À faire par une personne, avec NVDA (gratuit) + Edge, ou le Narrateur de Windows, **après autorisation** :
1. Connexion : les deux champs et l'erreur de connexion sont annoncés.
2. Barre latérale : les quatre univers et l'élément actif (`aria-current`) sont annoncés.
3. Synthèse : le graphique annonce son nom ; « Voir en tableau » donne les mêmes valeurs.
4. Prévisions filtrées : le groupe « Filtrer par classification » et la ligne de périmètre sont annoncés au changement.
5. Produits à suivre : J / K changent de référence et la nouvelle fiche est annoncée.
6. Import du référentiel : les étapes et les états d'attente sont annoncés sans pourcentage inventé.
7. Lecteur : aucune action d'écriture n'est proposée ; les phrases « Votre rôle permet la consultation » sont lues.

Statut : **non vérifié** [NV]. Réserve maintenue.

# M06-L02 — Coque Horizon Pilotage, navigation et contexte partagé

Date : 28/12/2026. Branche `feature/module-06-ux-ui`, PR #32 (brouillon). Base : `1777013` (L01 validé).
Autorisation : message du propriétaire du 28/12 (D-M06-01 Horizon Pilotage, D-M06-02 JS natif, L02 seul).

## 1. Livré

| Élément | Fichiers |
|---|---|
| Coque Pilotage : barre latérale sombre, symbole SVG, Inter locale (OFL), barre de contexte, thèmes clair et sombre, mouvement réduit | `src/web/assets/shell.css`, `index.html`, `favicon.svg`, `assets/fonts/`, `ui.brandMark`, `boot.js` |
| Navigation par univers (Piloter, Prévoir, Approvisionner, Données et modèles) + Administration selon les droits ; source unique du menu, de la palette, des raccourcis et du titre d'onglet | `js/nav.js` (module pur), `js/app.js` |
| Déplacements UX-09 : Événements à venir (Prévoir), Compléter un fichier (Données et modèles) ; anciennes ancres redirigées | `views/events.js`, `views/fill.js`, `data.js`, `forecasts.js` |
| Contexte partagé magasin (`?store=`), recherche au-delà de 6 magasins, récents par session et par espace, avertissement sur les pages globales | `app.js`, `nav.js`, `stocks.js`, `forecasts.js` |
| Isolation : remise à zéro au changement d'espace ou d'organisation, lectures annulées, réponses tardives ignorées, purge à la déconnexion | `api.js`, `app.js` |
| Résumé d'espace : `stores` (≤ 2 000) et `n_stores`, lecture seule | `src/serve/service.py` |
| Écran compact (≤ 1 080 px) : barre des univers, tiroir complet, sélecteur de magasin compact | `shell.css`, `app.js` |

Aucun moteur scientifique, aucune route de droits ni protection M02 modifiés. Aucune page métier supprimée ; les
pages gardent leurs composants jusqu'à leurs lots (L03 et suivants). Décisions D-M06-01 (adoptée), D-M06-20 (en
partie), D-M06-21 à 27 : `DECISIONS_ARCHITECTURE.md`.

## 2. Preuves

| Contrôle | Commande | Résultat |
|---|---|---|
| Lint bloquant | `python -m flake8 src tests --count --select=E9,F63,F7,F82` | 0 |
| Tests ciblés (M06, API web, interfaces M04 et M05, sécurité d'import) | `pytest tests/unit/test_m06_web_modules.py tests/unit/test_m06_bands.py tests/integration/test_web_api.py tests/module04/test_m04_{cloture_surveillance,l10_defects,metier_ui}.py tests/module05/test_m05_{l00_caracterisation,l10bis_ui,l10_display,l10_stock90,l10_ux}.py tests/integration/test_import_http_security.py` | **105 réussis** |
| Modules purs (Node) | `node --test tests/web/*.test.mjs` (dont `nav.test.mjs`, 12 cas) | 0 échec |
| Recette navigateur | `node tests/e2e/recette_m06_l02.mjs 8061 …` sur uvicorn isolé (port 8061, données synthétiques, `tests/e2e/setup_m06_l02.mjs`) | **102/102** (`captures/l02/recette_m06_l02.json`) |
| CI (6 contrôles, suite complète) | PR #32 | voir §6 |

Données de recette : deux organisations synthétiques (A : 7 espaces dont un réseau de 40 magasins sur 150 jours,
graine d'interface 6202 hors plages scientifiques ; B : 1 espace), un compte membre des deux (administrateur en A,
lecteur en B), un analyste. Aucune donnée personnelle, aucun accès à `workspaces/`. Port 8000 non touché.

Scénarios couverts : parcours clavier (lien d'évitement, focus, raccourcis 1-4 et `?`, Échap), historique
(retour, rechargement), anciens liens, paramètres invalides (clé, valeur longue, caractère de contrôle, URL mal
encodée, vue inconnue, magasin inconnu : retirés, signalés sans recopie), changement de rôle (session close puis
droits du lecteur), réponse tardive de l'espace précédent après réouverture rapide, changement d'organisation
(V-ISO-02), déconnexion (récents purgés, retour arrière sans données), largeurs 320 / 390 / 768 / 1 366 / 1 920 px en
clair et sombre, zoom 200 et 400 %, menus longs (10 espaces, 40 magasins).

V-ISO-02 (vérifié) : après passage de A (magasin M2 sélectionné) à B dans le même onglet, URL sans magasin,
organisation et rôle de B affichés, aucun texte de A dans la vue ni le périmètre, aucun tiroir ouvert, cache
d'API purgé ; le serveur refuse l'export au lecteur de B (403).

Captures examinées (`captures/l02/`, 22 fichiers) : défauts vus puis corrigés avant livraison : liens de la barre
latérale grisés (spécificité CSS), pied de barre trop haut masquant le périmètre, « / » orphelin et chevauchement
du nom d'espace à 320 px (niveau de détail déplacé dans le tiroir sous 420 px).

## 3. Défauts du plan → résultats

| Défaut | Résultat |
|---|---|
| UX-08 un seul nom | résolu |
| UX-09 déplacements | résolu (anciennes ancres redirigées) |
| UX-14 lien d'évitement, `kbd` | résolu |
| UX-17 nom complet, organisation | résolu |
| UX-19 raccourcis générés | résolu |
| UX-20 contexte partagé, remise à zéro | résolu pour la dimension magasin ; rayon et période non proposés (non pris en charge par le serveur, D-M06-23) |
| UX-25 message de bascule | résolu |
| UX-28 écouteurs `job` | résolu dans le code ; mesuré sans tâche en cours (écouteurs 5 → 5, tas 15,6 → 16,3 Mo sur 15 allers-retours) |
| UX-29 ECharts différé | non traité (son lot) |
| Trouvés en L02 | UX-30 et UX-31 résolus ; UX-32 ouvert (P3) |

Critère du plan « toutes les anciennes ancres redirigées ; test d'isolation V-ISO-02 vert » : satisfait.

## 4. Réserves

- UX-28 : l'état « entraînement en cours » n'a pas été observé (aucun entraînement lancé en recette).
- UX-32 (antérieur à L02) : après fermeture de session par un changement de rôle, une page lue moins d'une minute
  avant peut rester affichée depuis le cache jusqu'à la lecture suivante ; le serveur refuse toute lecture (401).
- Le menu horizontal des univers défile sous 400 px de large (zoom 400 %) : « Données » est partiellement masqué
  jusqu'au défilement.
- Contraste : mesuré sur les éléments de navigation seulement ; aucun audit d'accessibilité complet, aucune
  déclaration de conformité.
- Pages métier, graphiques et couleurs des séries inchangés (lots suivants). « Accueil », « Ventes », « Priorités »
  et « Fiche produit » de l'architecture cible restent à construire.
- Recette graphique manuelle par le propriétaire : non réalisée (facultative).

## 5. Ressources

Venv unique, aucune dépendance ajoutée (police de 48 Kio sous licence OFL). Aucun Docker. Instance QA arrêtée
après la recette ; dossier QA `horizon-qa-m06-l00-ow8qpoi1` réutilisé (marqué), non nettoyé.

## 6. CI

Renseignée dans la description de la PR #32 sur le SHA exact du dernier commit de ce lot.

L03 n'est pas commencé : attente de la validation du propriétaire.

# M06-L01 — Rapport : fiabilisation UX, prototype D et scène de décision S

| | |
|---|---|
| Date | 28/12/2026 |
| Base | `21587f4` (L00) sur `feature/module-06-ux-ui`, PR brouillon #32 vers `main` |
| Commits L01 | `160de68` corrections P1 · `ae33200` modules et tests · `eec3fc5` prototypes D et S · `a57609c` échappement · commit de documentation (ce rapport) |
| Périmètre | Corrections P1 en production (interface et une route de lecture), prototypes **isolés**, architecture cible. Aucun changement des modèles ni des règles M04/M05, aucun rejeu scientifique, aucune politique d'autorisation serveur modifiée. **L02 non commencé** |
| Verdict | L01 livré. Direction artistique **toujours en attente** (D-M06-01) : A, B, C non retenus ; D et la scène S sont soumis à l'examen visuel du propriétaire |

## 1. Défauts P1 corrigés (partie A)

| ID | Correction | Preuve avant / après |
|---|---|---|
| UX-01 fourchettes | `src/serve/bands.py` publie l'état (disponible / partielle / indisponible), le niveau nominal (80 %), la couverture observée, l'effectif, l'horizon et l'étalonnage ; l'interface n'affiche une bande que si elle existe, sinon un motif métier | `captures/l01/avant-ux01-fiche-serie.png` → `apres-ux01-fiche-serie.png` |
| UX-02 rôles et exports | `capabilities.js` (miroir testé de `ACTION_ROLES`) ; export masqué avec motif pour le lecteur ; téléchargement sans JSON brut ; message clair après retrait de rôle (la session est close par le serveur) | `avant-ux02-*` → `apres-ux02-*` (lecteur, révocation, reconnexion) |
| UX-03 unités | `format.js` partagé : singulier / pluriel, zéro ≠ absence, devise jamais supposée, quantité commandable jamais arrondie | `tests/web/format.test.mjs` |
| UX-04 axes | un graphique par unité ; regroupement par unité côté serveur (`by_unit`) ; aucun classement global entre unités | `avant-ux04-tableau-de-bord.png` → `apres-ux04-…` |
| UX-07 erreurs | `errors.js` : titre, explication, conséquence, action, réessai, détail expert nettoyé ; h1 dans la vue d'erreur | `avant-ux07-espace-en-echec.png` → `apres-ux07-…` |
| UX-27 (trouvé en L01) | message d'erreur échappé dans la fiche Stocks | `a57609c`, test de garde |
| Documentation | L10-10 rectifié dans `docs/module_05/TRANSMISSION_MODULE_06.md` (aucun résultat modifié) | diff du commit de documentation |

Registre complet : `REGISTRE_DEFAUTS_UX.md` (« Statut après L01 »).

## 2. Contrôles exécutés

Exécutés localement (Windows 11, Python 3.14 du venv unique, Node 24.11.1, Edge headless par CDP) :

| Contrôle | Résultat |
|---|---|
| Recette navigateur `tests/e2e/recette_m06_l01.mjs` (instance QA isolée, port 8061, arrêtée) | 4/19 avant correction, **19/19** après |
| `node --test tests/web/*.test.mjs` (via `tests/unit/test_m06_web_modules.py`) | **42/42** |
| `pytest tests/unit/test_m06_web_modules.py tests/unit/test_m06_bands.py tests/module04/test_m04_l10_defects.py` | **28 réussis** |
| Lot UI M04/M05 + `test_web_api` (avant `eec3fc5`) | 59 réussis |
| `flake8 src tests --select=E9,F63,F7,F82` | **0** |
| Recette prototype D `tests/e2e/recette_prototype_d.mjs` | **76/76** (dont 1 défaut réel corrigé, §3) |
| Recette scène S `tests/e2e/recette_scene_m06.mjs` | **32/32** |

Suite complète : confiée à la CI (règle d'économie de ressources du 24/12). Résultat de la CI du SHA final :
description de la PR #32.

## 3. Prototype D « Signature Pro » (partie B)

`prototypes/d-signature-pro/` : navigation latérale rétractable, contexte organisation et espace, recherche,
notifications, profil, thème, mode simple / expert, fil d'Ariane ; écrans accueil, analyse, prévisions et
fiabilité, stocks, fiche produit avec simulation ; neuf états de démonstration séparés de l'interface
(`?state=`). Les écrans non prototypés sont marqués et non cliquables.

Défaut trouvé par la recette et corrigé : l'attribut `data-h` (hauteur du graphique) était aussi le sélecteur
des boutons d'horizon ; un clic sur la légende fixait l'horizon à 300 jours.

Captures (29 fichiers) : `captures/prototypes/d-signature-pro/` (accueil 320 / 390 / 768 / 1366 / 1920 px,
clair et sombre ; analyse, prévisions, stocks, produit, simulation ; neuf états).
Limite visible : en capture pleine page, la barre latérale et le bandeau de démonstration (positions fixes)
s'arrêtent à la hauteur de la fenêtre ; ce n'est pas le cas à l'écran.

## 4. Scène de décision S (brief complémentaire du 28/12)

Le propriétaire n'a retenu ni A, ni B, ni C, ni leur mélange. Conformément au brief, D est conservé et une
**piste séparée** présente d'abord **une seule scène** sur les données fictives de la maquette fournie
(étudiée hors ligne ; aucune capture tierce dans le dépôt) : café en grains 250 g, Boutique République,
36 paquets, réception le 15, le 17 ou le 19 juin.

- Le commerçant ouvre sa journée sur la liste « À regarder aujourd'hui » (triée par date à risque, filtres
  rayon et motif conservés dans l'URL), ouvre le produit et lit **pourquoi maintenant** (réception non
  confirmée).
- 15 → 17 → 19 juin : le passé ne bouge pas ; le 17, le stock est juste suffisant (0 le 16 au soir, sans perte) ;
  le 19, 12 ventes potentielles perdues les 17 et 18. Une annotation datée relie l'effet à sa cause.
- « Revenir au 15 juin (prévu) » restaure l'état initial ; la recommandation du serveur reste fixe et
  distincte de la simulation ; aucune commande automatique.
- Zéro, inconnu, jour fermé, perte et fourchette indisponible restent visuellement et textuellement distincts.
- Fermeture : liste, filtres et focus retrouvés. Mobile : une action à la fois (liste → produit → détail).
- Mouvement : 120 ms (contrôles), 200 ms (détail), 300 ms (scénario), interruptible, sans clignotement de
  chiffres ; en mouvement réduit, aucun déplacement et les jours modifiés restent marqués.
- Le prototype **ne calcule rien** : il lit des réponses figées (`scene-data.js`, produites une fois par un
  script Python). Dans le produit, le serveur fera tous les calculs.

Captures : `captures/prototypes/s-scene-decision/scene-1366-clair.png`, `scene-390-clair.png` (plus sombre,
détail mobile et liste). Vidéo silencieuse : `scene-sequence-15-17-19.webp` (WebP animé, 9 s, 88 images
capturées par CDP pendant la recette et assemblées avec Pillow du venv ; aucun outil ajouté, ffmpeg absent).

## 5. Ouvrir les prototypes

Sous Windows, depuis la racine du worktree ou du dépôt :

```powershell
start docs\module_06\prototypes\index.html                      # comparaison A, B, C, D et S
start docs\module_06\prototypes\s-scene-decision\index.html     # scène S (liste, puis « Café en grains »)
start docs\module_06\prototypes\horizon-scene-decision.html     # scène S en un seul fichier
start docs\module_06\prototypes\horizon-signature-pro.html      # D en un seul fichier
```

Aucun serveur, aucune connexion. Mobile : F12 puis Ctrl+Maj+M (ou les cadres de 390 px de la page de
comparaison).

## 6. Architecture cible (partie C)

`ARCHITECTURE_FRONTEND_CIBLE.md` : analyse des 109 `innerHTML` (1 zone à risque réelle, corrigée ; les
autres échappent correctement) et des 135 écouteurs (1 motif de rétention borné, UX-28) ; cible composants
`mount / update / destroy`, `AbortSignal` par vue, chargement différé d'ECharts préparé (1 008 Kio, UX-29).
Contrôle de fuite mémoire : protocole rédigé, **non exécuté** (demande une instance applicative).

## 7. Limites

- Aucune étude utilisateur ; aucun temps d'usage mesuré ; aucune conformité WCAG revendiquée (contrastes du
  texte vérifiés automatiquement dans les prototypes seulement).
- Recette graphique manuelle : non réalisée (facultative).
- Les prototypes ne sont pas l'application ; leurs données sont synthétiques ou fictives.
- Suite complète locale non relancée (CI).

## 8. Recommandations pour L02 (après le choix du propriétaire)

1. Fixer la direction (D-M06-01) à partir de la scène S ou de D, puis décliner **une** vue de production
   (Stocks, fiche produit) avant les autres.
2. Introduire `render(el, c, { alive, signal })` et le démontage explicite (UX-28), puis le gabarit échappé
   vue par vue, en commençant par `stocks.js`.
3. Exposer côté serveur la simulation de date de réception (lecture seule, aucune commande) au format des
   réponses de `scene-data.js`.
4. Mesurer le chargement différé d'ECharts avant de l'adopter (UX-29).

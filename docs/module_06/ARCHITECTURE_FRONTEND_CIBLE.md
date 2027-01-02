# M06 — Architecture frontend cible (L01)

Rédigé le 28/12/2026 sur la branche `feature/module-06-ux-ui`. Cadre : décision D-M06-02 (migration
progressive en JS natif, modules ES, aucun build, aucune dépendance de production nouvelle, aucune réécriture
React/TypeScript). Ce document décrit une cible et un chemin. **Rien n'est imposé à L02** : chaque étape est
une proposition, appliquée vue par vue, avec retour arrière par vue.

Statut des affirmations : *mesuré* (commande rejouable), *lu dans le code* (fichier:ligne), *proposé*.

## 1. État actuel (lu dans le code)

- SPA sans build : `src/web/index.html`, `assets/js/app.js` (routeur `#/<espace>/<vue>`, état global
  `state`), 11 vues dans `assets/js/views/`, assistants `ui.js`, graphiques `charts.js` (ECharts 1 008 Kio,
  `assets/vendor/echarts.min.js`, chargé en `defer` sur toutes les pages, `index.html:11`).
- Contrat de vue : `render(el, c, alive)` ; `alive()` dit si la vue est encore affichée.
- Modules purs ajoutés en L01 (testés avec `node:test`, sans DOM) : `format.js`, `capabilities.js`,
  `errors.js`, `bands.js` (voir `RAPPORT_L01.md` §2).

## 2. Les 109 `innerHTML` : où est le vrai risque

Mesuré (hors `vendor/`) : **108 affectations** repérées par l'analyse syntaxique (la 109e occurrence
textuelle est une lecture, `fillfile.js:42`) : 13 gabarits statiques, 4 vidages, 91 gabarits avec interpolations.
Répartition : `stocks.js` 33, `data.js` 19, `series.js` 9, `app.js` 9, `models.js` 8, `dashboard.js` 8,
`forecasts.js` 6, `fillfile.js` 5, `ui.js` 4, `plan.js` 3, `security.js` 3, `charts.js` 1, `boot.js` 1.

**La plupart ne posent pas de problème.** Le code échappe systématiquement les chaînes venant du serveur ou
d'un import avec `ui.esc` (`ui.js:6`), y compris dans les assistants (`opt` dans `stocks.js:261,557`,
`issues` dans `stocks.js:722`, `cell` dans `forecasts.js:202`, menu des espaces `app.js:294`, `toast`
`ui.js:205`). Les 32 affectations dont une interpolation n'est pas visiblement échappée ont été relues une à
une : 31 interpolent des nombres formatés, des dates formatées, des constantes ou du HTML déjà échappé par un
assistant.

**Zone à risque confirmée (1), corrigée en L01** : `ui.empty({ text })` insère `text` comme HTML
(`ui.js:166`), et `stocks.js:324` lui passait `e.message` brut. Un message d'erreur peut reprendre un
identifiant d'URL. La CSP (`script-src 'self'`, pas de `unsafe-inline`) empêchait déjà l'exécution d'un
script ; le texte est désormais échappé (commit `a57609c`), et
`tests/unit/test_m06_web_modules.py::test_empty_state_never_receives_raw_error_message` interdit le retour
de ce motif.

**Fragilités de conception (non des failles), proposées pour L02+** :
- `empty({ text })` et `choice(…, title, text)` (`data.js:83`) acceptent du HTML par contrat implicite.
  Proposé : un paramètre `html` explicite pour le HTML de confiance, `text` toujours échappé.
- Les gabarits mélangent structure et données. Proposé : un petit assistant de gabarit étiqueté
  (`html\`…${x}…\``) qui échappe toute interpolation sauf les valeurs marquées `safe()`. Aucune dépendance ;
  adoption vue par vue, en commençant par `stocks.js` (33 affectations).

## 3. Les 135 écouteurs : fuites possibles

Mesuré (hors `vendor/`) : 135 `addEventListener`, dont 53 dans `data.js`.

- **Sans risque (majorité)** : écouteurs posés sur des nœuds de la vue. Quand la vue est remplacée par
  `innerHTML`, nœuds et écouteurs sont libérés ensemble.
- **Singletons sans risque** : `app.js:495, 513, 573, 594, 595`, `boot.js:129`, `ui.js:386`,
  `charts.js:52` sont posés une seule fois au chargement du module.
- **À surveiller (lu dans le code)** : `dashboard.js:264` et `models.js:76` ajoutent un écouteur `job` sur
  `document` à chaque affichage. Il n'est retiré qu'au **prochain** évènement `job` après le départ de la vue
  (`dashboard.js:263`, `models.js:73`). Sans tâche en cours, chaque visite laisse un écouteur qui retient
  l'élément détaché de la vue. Effet borné (une vue par visite, libérée au prochain évènement), donc faible.
  Proposé : nettoyage déterministe au démontage (§4).
- Minuteries : `dashboard.js:262`, `models.js:71` s'arrêtent seules quand l'élément disparaît ; `app.js:470`
  (`state.poll`) est arrêté au changement d'espace (`app.js:77, 466, 484, 499`). Graphiques : `charts.js`
  libère `ResizeObserver` et instance ECharts (`charts.js:30, 48`).

**Contrôle de fuite proposé (non exécuté en L01)** : recette CDP sur une instance QA isolée,
`HeapProfiler.collectGarbage` puis `Runtime.getHeapUsage` et
`DOMDebugger.getEventListeners(document)` après 1, 20 et 50 allers-retours Tableau de bord ↔ Modèles ↔
Stocks. Critère proposé : écouteurs de `document` constants après la 1re navigation ; tas stabilisé
(croissance entre 20 et 50 visites < 5 %). Non exécuté : il demande une instance applicative, hors budget de
cette passe ; le protocole est prêt à être ajouté à `PLAN_VALIDATION.md`.

## 4. Cible proposée

| Sujet | Cible | Première étape |
|---|---|---|
| Composants | fonctions `mount(el, props) → { update, destroy }` ; un composant ne touche que son `el` | `stocks.js` (file de priorités) |
| Montage / démontage | le routeur appelle `destroy()` de la vue sortante ; chaque vue reçoit un `AbortSignal` | `render(el, c, alive)` devient `render(el, c, { alive, signal })`, rétrocompatible |
| Écouteurs | `addEventListener(…, { signal })` pour tout écouteur hors de la vue ; délégation d'évènements dans la vue | `dashboard.js:264`, `models.js:76` |
| Requêtes obsolètes | `api.js` accepte `signal` ; le routeur annule à la sortie ; `alive()` reste la garde après chaque `await` | ajout d'un paramètre facultatif, sans changer les appels existants |
| État | état global limité à la session, l'espace et les préférences ; état de vue local ; filtres dans l'URL | déjà le cas pour les filtres Stocks ; à étendre aux Prévisions |
| Routage | table de routes unique (vue, titre h1, capacité requise) ; la capacité ne fait que masquer (le serveur décide) | `capabilities.js` (L01) |
| Erreurs | `errors.describeError` partout (titre, explication, conséquence, action, réessai, détail expert nettoyé) | fait en L01 pour les vues principales |
| Formatage | `format.js` seul autorisé pour quantités, unités, monnaies ; aucun `toFixed` en vue | test statique à ajouter vue par vue |
| Accessibilité | h1 par vue, focus restauré à la fermeture, `aria-live` pour les résultats, cible tactile ≥ 44 px | appliqué dans les prototypes D et S |
| Graphiques | chargement différé d'ECharts (§5) ; tableau équivalent pour chaque graphique | — |

## 5. Chargement différé d'ECharts (préparé, non imposé)

Mesuré : `echarts.min.js` = 1 008 Kio, chargé sur toutes les pages, y compris la connexion et les vues sans
graphique. `app.js:599` attend déjà `window.echarts` avant de dessiner. Proposition compatible CSP
(`script-src 'self'`, aucun `eval`) :

```js
// charts.js — un seul point d'entrée ; aucune vue ne lit window.echarts directement
let loading;
export function ensureEcharts() {
  if (window.echarts) return Promise.resolve(window.echarts);
  return (loading ??= new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = "/assets/vendor/echarts.min.js";   // même origine : autorisé par la CSP actuelle
    s.onload = () => resolve(window.echarts);
    s.onerror = () => { loading = null; reject(new Error("graphiques indisponibles")); };
    document.head.append(s);
  }));
}
```

Puis retirer la balise de `index.html` et afficher le tableau équivalent si le chargement échoue. Gain
attendu : 1 Mio de moins à l'écran de connexion. À mesurer avant adoption (temps jusqu'au premier
affichage, sur l'instance QA) ; non fait en L01.

## 6. Ce que les prototypes apportent à la cible

- Prototype S : état d'URL des filtres retrouvé à la fermeture, focus restauré, groupe radio au clavier,
  annotation datée, réponses du serveur lues sans calcul côté client (patron à garder : **le serveur calcule**).
- Prototype D : graphique SVG accessible (`d-charts.js`) avec nettoyage `host._dispose`. Défaut trouvé par
  sa recette : un attribut `data-h` servait à la fois de hauteur et de sélecteur d'horizon. Leçon : préfixer
  les attributs de données par composant (`data-chart-height`), règle proposée pour L02.

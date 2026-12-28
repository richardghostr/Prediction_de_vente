# M06 — Décisions d'architecture (D-M06-…)

États :
- **adoptée** : appliquée dès L00 ;
- **proposée** : à valider par le propriétaire ;
- **en attente** : décision du propriétaire requise.

| ID | Décision | État | Motif |
|---|---|---|---|
| D-M06-01 | Choix de la direction artistique : A, B, C, ou synthèse (recommandation : C + file de travail B + mode simple proche de A) | **en attente** (28/12) : A, B, C et leur mélange automatique **non retenus** ; D livrée pour examen ; scène S (brief du 28/12) livrée avant toute déclinaison. Choix après examen visuel | « Je veux pouvoir choisir visuellement la direction artistique » ; prototypes `prototypes/index.html` |
| D-M06-02 | Option technologique B : migration progressive en JS natif (modules ES, `@ts-check` par JSDoc), sans build ni dépendance de production. Un bundler n'est introduit que sur décision et pour un gain mesuré | **adoptée** (propriétaire, L01) | CSP intacte, compatibilité M02-M05, retour arrière par vue (`PLAN_IMPLEMENTATION.md` §1) |
| D-M06-03 | Pendant L00, l'interface de production n'est pas modifiée. Les prototypes sont autonomes, dans `docs/module_06/prototypes/`, hors de `src/web` et jamais servis par l'application | adoptée | consigne du propriétaire |
| D-M06-04 | Les prototypes utilisent un socle unique de données **synthétiques** déterministes. Aucun modèle Horizon, aucune donnée réelle, aucune promesse de prédiction. La « prévision » y est une moyenne par jour de semaine, présentée comme telle | adoptée | comparaison équitable des directions, honnêteté |
| D-M06-05 | Le contexte partagé (magasin, rayon, période) vit dans l'URL. Il est **remis à zéro à chaque changement d'espace ou d'organisation**, avec les caches API, tiroirs et sélections. Il n'est jamais persisté entre organisations | proposée | « aucun changement d'organisation ne doit conserver … les données, filtres sensibles ou résultats d'une autre organisation » |
| D-M06-06 | Une action interdite au rôle n'est pas affichée : l'interface dit ce que le rôle ne permet pas. Le serveur reste la seule autorité (403 inchangé) | proposée | UX-02 ; protections M02 |
| D-M06-07 | Règles dataviz : une unité par axe, jamais de somme entre unités ; fourchette seulement si publiée, sinon son motif ; réel en trait plein, prévision en tirets, simulation en pointillés ; tableau équivalent et nom accessible pour chaque graphique ; palette validée par script | adoptée (prototypes), proposée (production) | UX-01, UX-04, UX-12 ; méthode dataviz |
| D-M06-08 | Polices système uniquement (Segoe UI, Palatino Linotype, Bahnschrift, avec repli). Aucune police ni ressource externe. CSP inchangée | proposée | « aucune dépendance externe obligatoire » ; sécurité |
| D-M06-09 | Contradiction L10-10 : `TRANSMISSION_MODULE_06.md` sera corrigé en L01 (renvoi à `RAPPORT_L10_BIS.md`). Le débordement mesuré en L00 est suivi sous UX-11 | proposée | `AUDIT_UX_UI.md` §7 |
| D-M06-10 | Aucune conformité WCAG n'est revendiquée. Objectifs mesurables automatisés + tests manuels consignés (NVDA, clavier, zoom 400 %) | adoptée | consigne du propriétaire |
| D-M06-11 | Simple et expert gardent la même structure de page et les mêmes noms de pages. L'expert ajoute colonnes et codes | proposée | UX-08, UX-25 |
| D-M06-12 | Les personas sont des hypothèses. L'architecture de l'information ne devient définitive qu'après une validation avec utilisateurs ; sinon, elle est signalée comme « non validée par des utilisateurs » | adoptée | « ne revendique aucune étude utilisateur réalisée sans participants » |
| D-M06-13 | Les indicateurs non calculables (chiffre d'affaires sans prix, an dernier sans 364 jours, marge, rentabilité, valeur du stock sans coût) ne sont pas affichés « — ». Ils sont remplacés par l'information qui manque | proposée | UX-05 ; « ne fabrique aucune marge » |
| D-M06-14 | Outils d'audit L00 versionnés : `tests/e2e/audit_ux_m06_l00.mjs` et `tests/e2e/capture_prototypes_m06.mjs` (Edge par CDP, sans dépendance npm). Ils ne sont pas lancés par la CI | adoptée | reproductibilité sans coût CI |
| D-M06-15 | Les capacités d'interface sont un miroir de `ACTION_ROLES` (`capabilities.js`), vérifié par test de parité. Masquer un bouton n'est jamais une protection ; le serveur décide | adoptée (L01) | UX-02 |
| D-M06-16 | Quantités, unités et monnaies passent par `format.js` seul. Une quantité commandable n'est jamais arrondie ; une devise n'est jamais supposée ; zéro et absence restent distincts | adoptée (L01) | UX-03 |
| D-M06-17 | Une fourchette n'est tracée que si le serveur la publie (`bands.py`) ; sinon, motif métier. Niveau nominal et couverture observée toujours distingués | adoptée (L01) | UX-01 |
| D-M06-18 | Prototypes : données synthétiques ou fictives seulement, fichiers locaux, aucune capture tierce au dépôt ; un prototype ne calcule pas ce que le serveur calculera (la scène S lit des réponses figées) | adoptée (L01) | brief du 28/12 |
| D-M06-19 | Mouvement : retour de contrôle 100-150 ms, détail 180-240 ms, changement de scénario 250-350 ms ; interruptible ; sans mouvement, effet équivalent (jours modifiés marqués) ; aucun chiffre animé | proposée (scène S) | brief du 28/12 |
| D-M06-20 | Composants à démontage explicite et `AbortSignal` par vue ; chargement différé d'ECharts préparé, non imposé | proposée | `ARCHITECTURE_FRONTEND_CIBLE.md` |

# Module 03 — Registre final des risques (clôture L10)

Échelle : probabilité et impact Faible / Moyen / Élevé, pour l'usage visé à la clôture (**développement local,
mono-machine, données synthétiques ou de l'utilisateur sur son poste**). Une exposition publique change
l'évaluation : voir la colonne « Exposition ».

| # | Risque | Prob. | Impact | Mesure en place | Reste à faire | Exposition |
|---|---|---|---|---|---|---|
| R1 | Saturation mémoire sur un très gros fichier (table normalisée en mémoire, XLSX lu en mémoire) — ING-16, SEC-06 | Moyenne | Élevé (worker tué, import refusé) | plafonds de lignes, cellules, octets ; worker isolé, plafond 2 Gio (Job Object / RLIMIT) ; une seule tâche lourde ; refus propre mesuré à 1,1 M | streaming XLSX, normalisation par partitions, mesure cgroup sous Docker | **bloquant** |
| R2 | CSP et en-têtes non vérifiés derrière le proxy et le domaine cibles — SEC-07 | — (local) | Élevé en ligne | CSP enforce localement, aucune directive assouplie, recettes navigateur sans violation CSP | revue complète derrière le proxy HTTPS réel | **bloquant** |
| R3 | ~~Image Docker en root~~ (constat obsolète : `USER 1000:1000`) ; Docker rejoué le 19/12 sous Linux CI uniquement | Faible (local natif) | Moyen en ligne | recette Docker Linux CI 31 PASS (UID 1000, écritures limitées, cgroup, recette HTTP 144/144, restauration, persistance) — voir `docs/RAPPORT_CONSOLIDATION_MODULES_01_02_03.md` §4 | Docker Desktop Windows et environnement cible non qualifiés | à qualifier sur l'hôte cible |
| R4 | Incidents GitGuardian historiques (4) non classifiés — qualifiés le 19/12 comme fixtures de test synthétiques (rapport de consolidation §7) | Faible | Élevé si un secret réel est concerné | aucun secret ajouté par M03 (diff contrôlé) ; incidents laissés tels quels | classification par l'utilisateur dans le tableau de bord GitGuardian | **bloquant** |
| R5 | Coût du contrôle préalable du parcours guidé (double normalisation) — D77 | Certaine | Faible (≈ +50 % de durée à 500 k lignes) | coût mesuré et documenté ; aucun effet mémoire (étapes jamais simultanées) | réutiliser le résultat du contrôle si l'identité des entrées est prouvée | acceptable |
| R6 | Anciennes routes `upload`/`assemble`/`import` appelées par un client externe inconnu | Faible | Moyen | façades dépréciées (`Deprecation`, `Link`), mêmes garanties (parité testée), journal `horizon.deprecated` | retrait après une période sans appel (aucune télémétrie de production) | à revoir |
| R7 | Utilisateurs d'espaces antérieurs surpris par la demande d'autorisation | Moyenne | Faible | message explicite, note « historique », aucun réglage perdu, documentation utilisateur | — | — |
| R8 | Retour arrière vers l'ancien `main` | Faible | Moyen | sauvegarde à froid vérifiée avant intégration ; retour arrière rejoué sur données synthétiques : l'ancien code refuse la file migrée (schéma 6) et réinitialise les réglages de modèle, la restauration rend un état identique | retour arrière uniquement par restauration (procédure documentée) ; données postérieures archivées, jamais supprimées | — |
| R9 | Accessibilité : contrôle de l'arbre d'accessibilité seulement, pas de lecteur d'écran réel | Moyenne | Moyen | parcours clavier complet, noms, libellés, contraste calculé, focus piégé dans les fenêtres, 3 largeurs | test avec NVDA / VoiceOver, audit humain | à faire avant public |
| R10 | Mesures de performance d'une seule machine Windows chargée (±20 % entre exécutions) | Certaine | Faible | médianes de 3 pour CSV ; SHA figé ; une tâche lourde à la fois | Linux natif, machine dédiée | — |
| R11 | Normalisation des en-têtes en trois fonctions distinctes — ING-24 partiel | Faible | Faible | comportements couverts par les tests de correspondance | unification lors d'une refonte de `ingest.py` | — |
| R12 | Avertissement LightGBM `eval_set` déprécié | Certaine à terme | Moyen (casse à une montée de version) | versions figées par `requirements.lock` | migration dans le module 04 | — |
| R13 | Durabilité disque après coupure de courant | Faible | Élevé | écritures atomiques (`os.replace`), fsync des sauvegardes | non testé | à évaluer |

Aucun de ces risques n'empêche l'intégration dans `main` pour le développement local ; R1 à R4 interdisent
l'exposition publique (au 19/12 : R1 et R2 restent bloquants ; R3 exige la qualification de l'hôte cible ; R4 exige
le classement des incidents par le propriétaire).

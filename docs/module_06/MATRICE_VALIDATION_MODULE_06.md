# M06 — Matrice de validation du module (clôture L11, 02/01/2027)

Critères de `PLAN_VALIDATION.md` §1 et §3, état au SHA applicatif final **`45c9356`** (branche `feature/m06-l10`,
PR #35). Étiquettes de preuve : [T] testé (commande exécutée), [O] observé (captures examinées), [M] mesuré,
[D] documenté seulement, [NV] non vérifié. Les commandes et journaux sont cités dans `RAPPORT_L11.md` §2 et §12.

## 1. Critères du plan

| ID | État | Preuve au SHA final (ou dernier SHA mesuré) |
|---|---|---|
| V-NR-01 | **vert** | CI 6/6 sur `45c9356` (run 53247373119) [T] ; local : `tests/module03` 1 005 réussis, `tests/module04` 551, `tests/module05` 533 au second passage (premier passage : 2 échecs intermittents du lanceur L11-BIS sous charge, réussis seuls et au second passage), tests M06 258, JS 137/137 [T] |
| V-NR-02 | **vert** | `recette_m05_l10.py` 46/46 et `browser_recette_m05_l10.mjs` 86/86 avec la graine de recette M06 60601 (rejeu fonctionnel, son usage réservé ; 50599 jamais rejouée) [T] ; recette L05 77/77 [T] |
| V-NR-03 | **vert** | M04 : 81/81 et 35/35 ; M03 : 144/144 et 60/60 (comptes neufs, dossiers QA marqués, port 8062) [T] |
| V-ROLE-01 | **vert** | recettes L09, L09-SEC, transversales (474/474 au total sur `7888ae2`) ; isolation L11 928/928 [T] |
| V-ISO-01 / 02 | **vert** | isolation L11 928/928 (A ↔ B, quatre rôles, plateforme sans appartenance) ; L02, L05 organisation B, L10 J6 [T] |
| V-SEC-01 | **vert** | CSP, CSRF, limites et quotas inchangés ; `vercel.json` inchangé ; `AUDIT_SECURITE_ET_COMPATIBILITE.md` [T] |
| V-DATA-01 à 03 | **vert** | scénario chiffré 60605 importé par les vraies chaînes d'import, contrôle du CA 27/27 (recalcul indépendant des fichiers) ; L06 43/43 ; niveaux A/B/C et « Horizon ne passe aucune commande » : L05, L10 [T] |
| V-A11Y-01 | **vert** (automatique) | audit complet 49/49, 0 constat, 648 configurations, contrôles négatifs 13/13 sur `45c9356` ; job CI `ui-a11y` vert [T] ; aucune revendication WCAG |
| V-A11Y-02 | **partiel** | clavier seul, zoom, mouvement réduit : recettes et audit [T] ; **aucun lecteur d'écran réel** (NVDA non installé sans autorisation) |
| V-RESP-01 | **vert** (automatique) | 0 débordement de 320 à 1 920 px, simple / expert, clair / sombre [T] ; galerie L11 examinée [O] |
| V-PERF-01 | **partiel** | a (page prête ≤ 400 ms) et b (JS ≤ 150 Ko) **tenus** sur `1e26e41` [M] ; c (tas ± 10 %) **non tenu**, UX-101 accepté sous réserve ; `BILAN_PERFORMANCES_MODULE_06.md` |
| V-UX-01 | **non réalisée** | aucun participant réel ; protocole prêt (`PROTOCOLE_TEST_UTILISATEURS.md`) ; scénario dirigeant = simulation |
| V-VIS-01 | **observé, non validé** | galerie `revue_l11/` ; validation du propriétaire facultative |

## 2. Critères de clôture (§3)

| Critère | État |
|---|---|
| Aucun P0 ni P1 ouvert | **atteint** : 0 P0 observé ; P1 de L11 (UX-129, UX-133) résolus et testés (`MATRICE_CLOTURE_UX.md`) |
| V-NR, V-ROLE, V-ISO, V-SEC, V-DATA verts | **atteint** |
| Objectifs A11Y et RESP | **atteints pour l'automatique** ; V-A11Y-02 partiel (lecteur d'écran) |
| V-PERF tenu | **non atteint** pour V-PERF-01c (UX-101, réserve non bloquante acceptée par la mission L11 §4) |
| Écarts inscrits au registre | **atteint** : UX-01 à UX-139, 135 résolus, 1 partiellement résolu, 2 acceptés sous réserve, 1 reporté |

## 3. Limites de la validation

- **Aucun test avec de vrais utilisateurs** (V-UX-01) ; les personas et le scénario dirigeant sont des simulations.
- **Aucun lecteur d'écran réel** ; l'arbre d'accessibilité n'est pas un essai de lecteur d'écran.
- **Un seul moteur de navigateur** (Edge, Chromium) ; Firefox et Safari non vérifiés.
- **Validation sur données synthétiques** uniquement (graines de recette M06, jeux QA) ; aucune donnée réelle.
- **Performances** mesurées sur un poste de développement, sans réseau réel ; non vérifiées au-delà de 50 000
  références ni avec plusieurs utilisateurs simultanés (SEC-06 ouvert) ; UX-59 à 10 000 références reporté à M03.
- **Réserves scientifiques conservées** : M04 L11 NO GO (ML-45, ML-46) ; M05 transfert non démontré ; aucune
  recommandation globale, aucune validation commerciale, aucun ordre automatique.
- **Exposition publique** : non couverte ; SEC-06 et SEC-07 ouverts.

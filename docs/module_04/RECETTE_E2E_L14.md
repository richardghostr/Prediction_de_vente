# Module 04 — Recette métier de bout en bout (L14)

Date : 26/12/2026. SHA : `9c9adae`. Journal QA : 293. Le premier passage (journal 292) a donné un KO, venu de
la recette elle-même et corrigé (§4).

## 1. Dispositif

- **Lanceur** : `scratchpad/l10/recette.ps1`, hors dépôt. Le service tourne en isolation complète :
  - API `uvicorn` et worker persistant (`queue_worker`) sur `127.0.0.1:8019` ;
  - dossier temporaire marqué `.horizon-owner.json` ;
  - `WORKSPACES_DIR` et base de sécurité temporaires ;
  - `HORIZON_ENV=development`, `HORIZON_WARMUP=0`, 1 worker, 1 thread numérique.
- **Arrêt** : par PID, avec les processus enfants. Aucun processus Horizon ni Edge ne reste actif après la
  recette (vérifié avec `Get-Process`).
- **Port 8000** : l'instance du propriétaire n'a pas été touchée.
- **Données** : synthétiques uniquement (`long_frame`, `intermittent_frame`, graines fixes).
- **Comptes** : organisation A (propriétaire `a`, lecteur `v`) et organisation B (propriétaire `b`), créés par
  `tests/e2e/http_recette.py prepare`.
- **Scripts** :
  - `tests/e2e/recette_m04_l10.py`, parcours HTTP. Il garde les contrôles L10 et ajoute la section 6
    (L14) ;
  - `tests/e2e/browser_recette_m04_l10.mjs`, Edge headless (CDP), ordinateur 1 366 × 900 et mobile
    390 × 844.

## 2. Parcours

| Section | Organisation | Contenu |
|---|---|---|
| 1. Historique long | A | import guidé → publication sans autorisation → refus d'entraînement (409) → autorisation → entraînement réel → fiche explicative → prévisions 7/14/28/56/90 j → export CSV → simulation de plan → import incrémental → modèle désaligné → réentraînement → retour arrière et retour |
| 2. Isolation, rôles, sécurité | A, B, lecteur | 404 pour l'autre organisation sur 6 routes, **dont `tracking`** ; lecteur 200 en lecture, 403 à l'entraînement ; identifiant de run hors motif refusé (422) ; fiche en lecture seule (405) |
| 3. Historique trop court et court | A | 77 jours : refus motivé ; 160 jours : avertissements, abstentions |
| 4. Intermittent, devises mêlées | A | chiffre d'affaires jamais additionné entre devises, motif publié |
| 5. Unités mêlées | A | publication bloquée |
| **6. Suivi (L14)** | **B** | import (jan. 2023 – mars 2024) → entraînement → prévision montrée (tableau de bord) → émission journalisée → ventes d'avril ajoutées **sans réentraînement** → suivi : semaine du 31/03 comparée à la prévision **émise**, trois semaines **rejouées** et marquées ; sources publiées ; modèle signalé désaligné, aucun réentraînement automatique ; suivi invisible pour A (404) |

Navigateur, en plus des contrôles L10 :
- page Fiabilité de l'espace de suivi (organisation B) : semaines « émise » et « rejouée » distinguées, note
  des sources ;
- ni « précision » ni score de confiance, aucune valeur NaN ou undefined ;
- accessibilité de base ;
- mobile 390 px sans défilement horizontal.

## 3. Résultats (passage 293)

| Volet | Contrôles | OK | KO |
|---|---|---|---|
| HTTP | 81 | 81 | 0 |
| Navigateur | 35 | 35 | 0 |

- Erreurs JavaScript : 0. Erreurs console (hors réseau) : 0.
- Erreurs réseau : 4, toutes attendues : trois `401` sur `/api/auth/me` avant connexion, et un `404` du
  contrôle d'isolation entre organisations.
- Entraînements réels : 21,4 s, 24,4 s, 12,2 s, 15,3 s et 21,4 s (suivi). Durée du volet HTTP : 142 s.
- Mémoire : pic de 218 Mio pour l'API, 95 Mio pour le worker.
- Preuves : 21 fichiers (captures PNG et texte de page) dans le dossier QA temporaire, non versionné.

Observation : le statut de suivi affiché est « Dégradée ». Les ventes d'avril sont tirées avec une autre
graine (22) que l'historique (21), donc avec d'autres niveaux par série : le changement est réel dans ces
données. L'erreur des 4 semaines (de 4 à 14 %) dépasse la pire semaine du test, et la règle le signale sans
réentraîner. Le comportement est conforme au contrat.

## 4. Écart corrigé pendant la recette

Le premier passage (292) a échoué sur un seul contrôle navigateur : « semaines émise et rejouée
distinguées ». La page était correcte : la capture texte montre « émise » sur la semaine du 1er avril et
« rejouée » sur les trois autres. La cause était l'expression `\bémise\b` de la recette : en JavaScript sans
le drapeau `u`, `\b` ne reconnaît pas « é » comme une lettre. Elle a été remplacée par
`(^|\s)émise(\s|$)`, validée sur la capture du passage 292, puis la recette a été rejouée en entier (293).
Aucune assertion n'a été affaiblie.

Lecture de la capture mobile (`10-suivi-02-mobile.png`), faite à l'œil :
- la carte de suivi, le graphique, la note des sources et la colonne « Prévision » (émise / rejouée)
  s'affichent correctement ;
- le tableau défile dans son cadre : la colonne « Écart » est hors champ sans défilement de la page, ce qui
  est conforme au contrôle ;
- le titre « Comprendre ces prévisions » se coupe sur plusieurs lignes à côté de ses badges. C'est un défaut
  cosmétique, non corrigé.

## 5. Non réalisé

- **Recette graphique manuelle** : non réalisée (facultative).
- **Correction de ventes antérieures à l'origine par l'interface** : cas couvert par les tests unitaires et
  d'intégration ML-50 (`test_m04_l13_monitoring.py`), pas par cette recette.

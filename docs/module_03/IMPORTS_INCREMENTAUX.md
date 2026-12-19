# Imports incrémentaux (M03-L07)

Une entreprise alimente Horizon pendant des années : elle ajoute ses ventes récentes, corrige son
historique, redépose ses fichiers. Chaque dépôt est **comparé** aux ventes publiées avant toute publication ;
rien n'est remplacé sans accord explicite. Décisions : D55 à D62 (`DECISIONS_ARCHITECTURE.md`).

## 1. Chaîne de traitement

```text
dépôt → profilage → correspondance des colonnes → qualité (décisions) → assemblage → normalisation
      → [verrou de publication de l'espace]
          version active + réglages + jeton du plan  →  delta (série × jour)  →  décision du mode
          → application (ajout / correction / remplacement) → contrôle « rien hors portée »
          → report des réglages (settings_guard) → configuration (config_migrations)
          → version immuable + empreintes série × mois → manifeste d'import (lignée) → activation
      → entraînement (version épinglée, D51) → affichage (statut du modèle : aligné / antérieur)
```

Tout ce qui dépend de l'état actif (version de départ, réglages, delta, jeton) est lu **sous le verrou**
de publication de l'espace (`ImportTransaction`). Aucun verrou global.

## 2. Le delta (`src/ingestion/delta.py`)

- Clé : magasin × produit × jour, identifiants en **texte exact** (`00123` ≠ `123`, Unicode conservé).
- Valeurs comparées : quantité, retours, statut du jour (0 écrit ≠ inconnu ≠ imputé), promotion, stock,
  prix **observé** seulement (un prix reporté n'est pas un fait).
- Classes par jour × série : `added`, `identical`, `changed`, `parent_only` ; résumé par mois
  (`new`, `identical`, `corrected`, `overlapping`) avec quantités avant/après, par magasin × mois, séries
  nouvelles/absentes, références nouvelles, attributs modifiés, colonnes ajoutées/retirées.
- Proposition : `unchanged`, `append`, `decision` (ventes existantes différentes) ou `identify` (aucune
  série commune sur une période recouverte : nouvelles références ou codes renommés).
- Empreintes SHA-256 **série × mois** écrites avec chaque version
  (`metadata/series_month_fingerprints.json.gz`) : jamais d'agrégat global seul.

Exemple (réponse 409 `import_mode_required`, scénario H étape 3, abrégé) :

```json
{"code": "import_mode_required",
 "message": "Ce fichier contient des ventes déjà importées qui diffèrent (oct. 2024 à déc. 2024) : dites-nous s'il corrige ces ventes ou s'il remplace tout votre historique.",
 "delta": {"schema": "horizon.import-delta/1.0",
           "counts": {"added": 0, "identical": 0, "changed": 368, "parent_only": 1096, "completed": 0},
           "proposal": "decision",
           "deposit_period": ["2024-10-01", "2024-12-31"], "active_period": ["2024-01-01", "2024-12-31"],
           "months": [{"month": "2024-10", "status": "corrected", "changed": 124,
                       "quantity_before": 496.0, "quantity_after": 744.0}, "…"],
           "series": {"in_deposit": 4, "new": 0, "absent_from_deposit": 0},
           "changes_by_store_month": [{"store_id": "M1", "month": "2024-10", "days": 62, "products": 2,
                                       "quantity_before": "…", "quantity_after": "…"}, "…"],
           "attributes_changed": {"quantity": 368}},
 "plan": "<jeton de 40 caractères>",
 "proposed_scope": {"start": "2024-10-01", "end": "2024-12-31", "stores": ["M1", "M2"],
                    "series_scope": "series"},
 "allowed_modes": ["correction", "replace"]}
```

## 3. Les trois modes

| Mode | Quand | Effet | Confirmation |
|---|---|---|---|
| **Ajout** (`append`) | proposé automatiquement si le dépôt n'apporte que des jours/séries nouveaux | ventes actuelles intactes ; nouvelles lignes ajoutées ; séries absentes du dépôt : jours nouveaux « inconnus » (D61) ; version liée à son parent | non (aucune vente existante modifiée) ; refus `append_conflict` si une vente existante diffère |
| **Correction** (`correction`) | choisi par l'utilisateur | remplace la portée (période, magasins ; `series_scope` = séries du fichier, ou magasins entiers) ; le reste est inchangé (contrôle `outside_scope_modified`) ; un magasin absent du fichier n'est jamais touché | oui (`confirm` + jeton du plan par HTTP) ; dépôt hors portée → `deposit_outside_scope` |
| **Remplacement** (`replace`) | choisi par l'utilisateur ; seul possible si la politique des jours absents change | le fichier devient l'historique ; l'ancienne version reste restaurable | oui |

Aperçu montré **avant** publication (interface, étape « Vos réponses ») : périodes du fichier et de
l'historique, magasins concernés, tableau mois par mois (ventes actuelles / du fichier / ce qui change),
séries nouvelles et absentes, réglages conservés, modèles encore disponibles. Aucun choix présélectionné ;
bouton actif seulement après la case « J'ai relu ce qui va changer ». Aucun identifiant technique ni
empreinte affichés.

Après publication : nombre de jours ajoutés/remplacés/retirés, rappel que le reste et les réglages sont
conservés, et, si un modèle existe, qu'il a été préparé sur des ventes antérieures (statut `different`).

## 4. Plan d'import (D58)

Jeton = SHA-256 de : organisation, espace, version et événement actifs, révision des réglages, faits du
dépôt, correspondance, décisions de qualité, choix d'import. Renvoyé avec chaque demande de décision ;
exigé par HTTP pour `correction`/`replace` (`plan_required` sinon) ; recalculé sous le verrou : tout écart
(autre organisation, réglage modifié, autre version active, jeton forgé) → 409 `plan_stale`, l'interface
relit l'aperçu.

## 5. Lignée

Manifeste d'import (`imports/<id>/manifest.json`, schéma inchangé, champs ajoutés) : `base_version`,
`base_event`, `mode`, `mode_requested`, `outcome`, `deposit_facts_sha256`, `delta`, `applied`, `plan`,
conventions, comptes `series_month_fingerprints` (identiques / modifiées / nouvelles / retirées, liste
bornée à 200). La lignée d'événements (imports, retours arrière, réimports sans effet dans `audit.jsonl`)
est distincte de l'identité de contenu (D55) : réutiliser une version ne modifie jamais son manifeste.

## 6. Réglages et configuration (ING-06)

- `settings.yaml` (schéma 1.1) : exclusions, périodes non fiables, réglages de modèle personnalisés.
  Lecture stricte : illisible → 409 `settings_unreadable` (rien n'est publié).
- `pipeline.yaml` révision 3 : réglages personnalisés de `models`/`selection` capturés (toute valeur qui
  n'a jamais été un défaut) et réappliqués ; migration minimale et idempotente ; configuration absente,
  illisible, invalide ou de révision inconnue → 409 `config_*`.
- Identifiants changés : report seulement si la correspondance est démontrée (code identique, libellé
  ↔ code de l'assemblage, lien confirmé `identity_links`). Magasin unique → magasin unique : **proposé**,
  pas appliqué. Sinon 409 `reimport_risk` avec `problems[].from` / `proposal` ; l'utilisateur confirme
  la correspondance ou garde les réglages en attente (`keep_absent_settings`). Jamais de suppression
  silencieuse.

## 7. API

`POST /api/spaces/{id}/import` accepte, en plus des champs existants : `mode` (`auto` par défaut,
`append`, `correction`, `replace`), `confirm`, `plan`, `correction` {start, end, stores, series_scope},
`identity_links` {stores, products}, `keep_absent_settings`, `holidays` facultatif (repris de l'espace).
Réponses : 200 publié (`outcome`, `mode`, `delta`, `applied`, `fingerprints` en comptes, `model_status`)
ou sans effet (`unchanged` / `already_imported`, aucune version) ; 409 décision (`import_mode_required`,
`import_confirmation_required`, `policy_changed`, `series_unrelated`, `append_conflict`,
`deposit_outside_scope`), `plan_stale`, `reimport_risk`, `settings_unreadable`, `config_*` ; 422
`plan_required`. Lecteur : 403 ; autre organisation : 403/404.

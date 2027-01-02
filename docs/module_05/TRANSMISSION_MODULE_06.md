# Transmission du module 05 au module 06 (28/12/2026)

**M06 n'est pas commencé et n'est pas autorisé.** Ce document dit seulement ce que M05 transmet. Il ne décide
rien pour M06.

## 1. Ce qu'est M06 selon le plan directeur (vérifié, rien de supposé)

- `README_REFONTE.md` §13 (séquence conservée) : 1 Entraînement, 2 Sécurité, 3 Ingestion, 4 Data Science,
  5 Inventory Intelligence, **6 UX/UI**, 7 MLOps et industrialisation.
- `README_REFONTE.md` §8 (« P1 — Produit et UX/UI ») et §10 F (« UX : parcours complets, accessibilité, tests E2E
  et performances »). Le texte du plan cite quatre univers : Business Intelligence, Demand Intelligence, Inventory
  Intelligence, Data & AI Studio. Il demande aussi :
  - un design system cohérent ;
  - l'accessibilité au clavier et le contraste ;
  - des états de chargement, vide et erreur ;
  - des formats locaux, et aucun graphique ni bouton fictif ;
  - la préservation des parcours et des contrats API, ou une migration explicite ;
  - des frameworks (React, Vite, etc.) traités comme des options à justifier, sans obligation de réécriture.
- `docs/PASSATION_HORIZON_MODULE_03.md` §7 : la refonte graphique du parcours d'import en 10 étapes (M03-L09) est
  attribuée à M06.
- §10 : « Ne pas changer de module tant que son périmètre de finalisation n'est pas validé ». M05 est clos sous
  conditions (`RAPPORT_CLOTURE_MODULE_05.md`). M06 ne peut démarrer que sur décision du propriétaire.

## 2. Contrats que M06 doit préserver

| Contrat | Document | Invariants à ne pas casser |
|---|---|---|
| API Stocks | `CONTRAT_API_INVENTAIRE.md`, `CONTRAT_RECOMMANDATIONS.md` | le client n'envoie jamais un niveau, une qualification ni une quantité ; tout est recalculé par le serveur ; 409 explicites (`consultation_historique`, `aucune_vente`) |
| Niveaux A / B / C | `CONTRAT_RECOMMANDATIONS.md` | A = **éligibilité technique**, pas une qualification commerciale ; une quantité n'est affichée et exportée qu'en A ; B est conditionnelle ; C n'a aucune quantité ; jamais « commandez » |
| Qualification | `src/inventory/recommend.py` (`QUALIFICATION`, `QUALIFICATION_SIMPLE`, `avertissement`) | textes produits par le serveur, actualisés à la clôture (D-M05-116) ; l'interface les affiche sans les réécrire |
| Fraîcheur | `CONTRAT_SUIVI_DECISIONS.md` | trois états (décision du jour, consultation historique, jeu périmé), affichés et exportés |
| Exports | `src/inventory/views.py::export` | protection contre les formules ; mention « pas un bon de commande » |
| Mode simple | `tests/module05/test_m05_l10_ux.py` (`INTERNAL`) | aucun code interne (L.., STK-.., H_F0, noms de tables) |
| Suivi | `CONTRAT_SUIVI_DECISIONS.md` | « aucune alerte ne signifie pas une bonne performance » ; effectifs publiés |

## 3. Dette UX transmise (constatée, non corrigée en M05)

- ~~**L10-10**~~ : **résolu en L10-BIS** (`RAPPORT_L10_BIS.md` §6 : règle CSS de repli des boutons de carte, de
  fiche et de dialogue, `src/web/assets/app.css` « L10-BIS (L10-10) » ; contrôle `componentOverflow()`, recette
  navigateur 86/86). Correctif revérifié dans le code courant en M06-L01 ; la mention initiale « constatée, non
  corrigée » était antérieure à L10-BIS (rectification documentaire du 28/12/2026, aucun résultat modifié).
- **R-L10-9** : la règle Z1 reste visible dans l'onglet Prévisions (M04).
- **Ancien `stock_90`** : il reste en mode expert sous un libellé explicite (STK-02, 03 et 08 sont confinés). Son
  retrait ou sa migration revient à M06, avec une décision explicite.
- **Limites des propositions** : elles sont dans un bloc repliable (« Limites de ces propositions ») du bandeau des
  recommandations. M06 peut les rendre plus visibles. Il ne doit pas les retirer.
- La recette graphique **manuelle** n'a pas été réalisée, car elle était facultative. Des contrôles visuels
  automatisés et des captures existent (`docs/module_05/benchmark/l10*`).
- **Performance** (STK-23) : un calcul de recommandations prend environ 59 s pour 1 000 références. Il tourne en
  tâche de fond, annulable, et l'interface doit garder ces états.

## 4. Ce que M06 ne doit pas faire

- Présenter une politique non confirmée comme validée.
- Afficher une probabilité ou un score inventé, ou déduire le profil d'un espace.
- Transformer un B ou un C en commande, ou remplacer une inconnue par zéro.
- Lancer un ordre automatique.
- Modifier un verdict scientifique M04 ou M05.

Ces règles sont couvertes par des tests M05 qui doivent rester verts.

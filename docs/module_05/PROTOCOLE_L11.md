# Protocole L11 — validation finale du module 05 (PROPOSÉ, non gelé, non exécuté)

État au 28/12/2026 : **proposition** préparée en L10. Ce document ne devient applicable qu'après (1) sa relecture et
son gel par le propriétaire, (2) un commit de gel publié sur GitHub avec CI verte, (3) une **autorisation datée** du
propriétaire pour l'ouverture unique des graines finales. Rien de ce qui suit n'a été exécuté ; aucune graine finale
n'a été lue.

## 1. Objet et limites

L11 vérifie **une seule fois**, sur des graines jamais vues, ce que L08-B et L09 ont observé en développement. Il ne
sélectionne rien : aucune configuration nouvelle, aucun seuil ajusté, aucun réglage après ouverture.

Ce que L11 peut conclure :
- confirmer ou infirmer, pour chaque entreprise synthétique, le verdict de L08-B ;
- confirmer ou infirmer, pour le supermarché seul, le transfert « moteur simplifié → chaîne réelle M03 → M04 → M05 »
  observé en L09 ;
- publier les contrôles d'intégrité (conservation, jours fermés, rejouabilité, absence de A en revue humaine).

Ce que L11 ne peut pas conclure : une validation sur données réelles, une recommandation commerciale, un gain
économique (aucun coût réel documenté), l'efficacité des promotions (D-M05-90 : aucune comparaison pré-enregistrée en
L08), la valeur du suivi des décisions (L10-E : descriptif).

## 2. Graines et populations

| Usage | Graines | Règle |
|---|---|---|
| Validation finale | **95001-95010** (réservées dès L00) | une seule ouverture, jamais rejouées ; aucun nouveau tirage si un résultat déplaît |
| Interdites | 91001-91005, 33201 (M04) ; 52001-52020 (consommées L08-B) ; L15 et parties réelles finales M04 | jamais lues |
| Mise au point du runner L11 | **50586** (dernière graine de développement libre) | 30 jours simulés, sortie hors dépôt, jamais comparée |

Populations :
- **P-SIMPLIFIÉ** : les six entreprises synthétiques de `m05_sim_companies` (supermarché, e-commerce, réseau,
  fournisseur variable, périssables, pièces intermittentes), moteur **simplifié** (`sim_deciders.dev_forecast`),
  paramètres L08-B inchangés ;
- **P-RÉEL** : supermarché seul, chaîne **réelle** (`recette_m05_l08a_bis.BisDecider` : M03 → M04 → M05, modèles sans
  état déployés, révision périodique 7 j, τ = 0,90, F0, censure de référence), paramètres L09-A inchangés.

Les deux populations ne sont jamais mélangées dans un même agrégat. Le rapport sépare explicitement « moteur
simplifié » et « chaîne réelle ».

## 3. Configurations (aucun ajout après gel)

| Code | P-SIMPLIFIÉ | P-RÉEL |
|---|---|---|
| `repli_F0` / T0 | comparateur opérationnel (secours F0 seul) | idem |
| `H_F0` / T1 | **référence** (configuration de L08-B) | moteur simplifié, mêmes trajectoires |
| T2 | — | H_F0 sur la chaîne réelle |

Absentes : R15 (rejetée en L08-B), F1, P1, M1, M2. Diagnostics par modèle (T2[m]) : **non exécutés** en L11.

## 4. Critères (repris de L08-B et L09-A, adaptés à 10 graines — à confirmer au gel)

Les règles sont celles de `PROTOCOLE_L08_B.md` §5 et `PROTOCOLE_TRANSFERT_L09.md` §5, sans changement de seuil. Seuls
les effectifs « sur 20 graines » sont proportionnés à 10 graines ; **ces proportions sont une proposition** :

| Règle (source) | L08-B (20 graines) | Proposé pour L11 (10 graines) |
|---|---|---|
| Admissibilité absolue (L08-B §5.1) | une violation → inadmissible | inchangé |
| Seuil absolu de service (§5.5) | moyenne et médiane ≥ seuil ; ≥ 18 graines ≥ seuil − 1 pt | moyenne et médiane ≥ seuil ; **≥ 9 graines** ≥ seuil − 1 pt |
| Graine évaluable pour les cycles (§5.6) | ≥ 20 cycles complets | inchangé |
| Conclusion sur les cycles (§5.6) | ≥ 18 graines évaluables ; moyenne et médiane ≥ 0,85 | **≥ 9 graines** évaluables ; moyenne et médiane ≥ 0,85 ; sinon « données insuffisantes » |
| Valeur ajoutée face au repli (§5.8) | médiane Δsatisfaction < −1 pt → « simulation conditionnelle seulement » | inchangé |
| Activité | au moins une A positive exécutée | inchangé, par graine |
| Transfert (L09-A §5, P-RÉEL) | règles 1-6 sur 3 graines | règles 1-6 sur **chacune** des 10 graines |

Seuils absolus : 0,95 (supermarché, e-commerce, réseau, fournisseur variable, périssables) ; 0,90 avec revue humaine
obligatoire (pièces). Critères d'intégrité de `PLAN_VALIDATION.md` §5 : 0 A en revue humaine (Z1, ML-45, censure
élevée, unité incompatible) ; conservation exacte dans 100 % des simulations ; 0 réception planifiée un jour fermé ;
100 % des recommandations rejouables à partir de leur empreinte ; parts A/B/C publiées.

Verdicts possibles, par entreprise : référence confirmée ; simulation conditionnelle seulement ; aucune politique
recommandable ; données insuffisantes ; revue humaine obligatoire (pièces). Transfert : confirmé ; non démontré ;
rejeté. **Aucune recommandation globale** si une entreprise échoue. Le taux de A ne sert jamais à juger.

## 5. Refus et arrêt

- Refus d'ouvrir : CI non verte sur le SHA gelé ; protocole modifié après gel ; un prérequis du §7 non vérifié ;
  RAM libre < 2 Gio ; autorisation absente ou non datée.
- Arrêt anticipé : violation d'admissibilité pour la référence sur une graine (publiée, la campagne continue pour
  les autres entreprises) ; erreur du runner → arrêt, diagnostic, **aucune** reprise sur graines finales avec un code
  modifié (le verdict devient « non concluant », publié tel quel).
- Reprise après interruption : seulement par relecture des unités déjà écrites (même SHA), jamais par recalcul d'une
  unité terminée.

## 6. Coût estimé (mesures de développement)

- P-SIMPLIFIÉ : L08-B a pris 9 203 s pour 120 unités ; 60 unités → **≈ 77 min**, séquentiel, un processus par unité,
  pic ≈ 110 Mio.
- P-RÉEL : ≈ 85 s par graine et par configuration sans état en L09 (T2) → 10 graines × (T1 + T2) **≈ 30 min**, pic
  ≈ 280 Mio.
- Total ≈ 2 h séquentielles, sans autre tâche lourde en parallèle. Disque < 10 Mo.

## 7. Vérifications préalables (toutes requises, consignées dans le rapport)

1. SHA de gel publié, CI 6/6 verte, PR brouillon à jour.
2. `git grep` : aucune occurrence de 95001-95010 dans `src/` ni dans un script de réglage. **À écrire au gel** : un
   test de scellement M05 (analogue à `test_final_seeds_sealed` de M04), absent à ce jour.
3. Runner essayé sur 50586 (30 jours), sorties hors dépôt, jamais comparées.
4. Graines interdites (§2) absentes de toute commande.
5. RAM libre ≥ 2 Gio ; aucun autre processus lourd ; instance du propriétaire non touchée.
6. Paramètres L08-B et L09-A relus et identiques (empreinte des fichiers de configuration publiée).

## 8. Procédure d'ouverture unique

1. Le propriétaire fournit une autorisation datée (message ou commit) nommant ce protocole et son SHA de gel.
2. Exécution séquentielle P-SIMPLIFIÉ puis P-RÉEL ; journal horodaté ; résultats écrits une seule fois.
3. Rapport `RAPPORT_L11.md` : tableau par entreprise et par graine, verdicts appliqués mécaniquement, niveaux de
   preuve (testé / mesuré / non démontré), limites (moteur simplifié, données synthétiques, absence de coûts réels).
4. Les graines 95001-95010 sont déclarées **consommées**, quel que soit le résultat.

## 9. Ce qui reste hors L11

Performance à 1 000 références (STK-23), hétérogénéité d'étalonnage à grande échelle (STK-22), STK-14, STK-15,
STK-18, STK-21 : non jugés par L11 ; ils restent des risques ouverts du registre.

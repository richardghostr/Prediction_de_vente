# M05-L02 — Rapport : disponibilité, position et projection des stocks

- **Autorisation** : propriétaire, 27/12/2026. Il valide L01 au SHA `80bfd28` et autorise L02 seulement.
- **Branche** : `feature/module-05-inventory-optimization`, PR brouillon #31.
- **Départ** : `80bfd28`. Commit du lot : voir la PR #31 (dernier commit).

## 1. Livré

- `src/inventory/position.py`. C'est un moteur sans FastAPI et sans nouvelle dépendance. Il calcule, par organisation,
  magasin, produit et jour, tel que connu au début du jour de décision `t` :
  - le physique et le vendable de départ ;
  - les réceptions confirmées et prévues ;
  - la consommation ;
  - le besoin, la quantité servie et le manque ;
  - l'attente ;
  - le physique et le vendable de fin ;
  - la rupture totale, partielle ou temporaire.

  Par série, il publie aussi :
  - la position de stock, distincte du disponible immédiat, avec sa borne haute ;
  - les restes en retard, sur un jour interdit ou incertains ;
  - le premier jour à risque ;
  - le statut : `chiffrée`, `conditionnelle` ou `non_chiffrable` ;
  - les motifs et les hypothèses.

  Le résultat porte un épinglage (`pins`) : versions de prévision, lots d'inventaire connus à `t`, lignes écartées
  et empreinte.
- `docs/module_05/CONTRAT_PROJECTION.md` : formules, conventions, catégories de réceptions, calendriers, inconnu,
  motifs transmis à L03 et limites.
- Décisions D-M05-18 à 25, et mise à jour du registre STK.
- `tests/module05/test_m05_l02_projection.py` : 22 tests calculés à la main. Chaque docstring donne le calcul.

Aucune route, aucune interface, aucun stock de sécurité, aucun quantile, aucune quantité à commander, aucune politique.
Le code existant (M01 à M04, `src/inventory` de L01) n'est pas modifié.

## 2. Cas obligatoires

| Cas | Test | Ce qui est vérifié |
|---|---|---|
| 1 stock suffisant | `test_01` | conservation, aucun manque |
| 2 rupture totale et partielle | `test_02` | ventes perdues : manque perdu ; commandes en attente : besoin 3, 3, 4 et attente 0, 1, 4 ; jamais une vente |
| 3 réception avant la consommation, réception tardive | `test_03`, `test_03b` | les deux ordres, le mode `conditionnel` (`shortfall_max`), la rupture temporaire |
| 4 réceptions partielles multiples | `test_04` | reste = commandé − reçu, jamais de double compte avec le relevé |
| 5 commande annulée, en retard, reste inconnu | `test_05` | aucune date inventée ; borne haute seulement |
| 6 physique et disponible du même produit | `test_06` | même marchandise, jamais additionnés ; même instant exigé |
| 7 réservation déjà déduite | `test_07` | déduite une seule fois |
| 8 disponible négatif, physique invalide | `test_08` | signe et avertissement conservés ; physique < 0 rejeté → non chiffrable |
| 9 jour fermé, livraison interdite, calendrier inconnu | `test_09`, `test_09b` | consommation à 0 un jour fermé ; livraison non planifiée sauf `jour_ouvert_suivant` ; réception constatée hors calendrier conservée et signalée |
| 10 correction rétroactive, prévision connue plus tard | `test_10`, `test_10b` | invisibles à `t` ; relevé futur ≠ stock courant |
| 11 stock ou consommation inconnus | `test_11`, `test_11b` | non chiffrable sans hypothèse, conditionnelle avec `declared_stock` ; jamais 0 ; ordre intrajournalier obligatoire |
| 12 unités incompatibles | `test_12` | non chiffrable |
| 13 plusieurs produits, magasins, organisations | `test_13` | séries et organisations séparées |
| 14 longue fermeture puis réouverture | `test_14` | stock à la réouverture 24, servi 10, fin 14 |
| 15 espace qui n'a que des ventes | `test_15` | non chiffrable ; aucun dossier créé |

Tests supplémentaires :
- relevé ancien : âge, seuil fourni, jours comblés ;
- rupture constatée en fin de journée, jamais datée dans la journée ;
- conservation et reproductibilité sur des séries aléatoires (graine de développement 50503) : `conservation_errors`
  vaut 0 et l'empreinte est identique.

## 3. Exécutions

Toutes les exécutions ont lieu dans le worktree QA, avec le venv unique (Python 3.14), sur le code du lot (SHA de
départ `80bfd28` plus les fichiers du lot) :

```
python -X utf8 -m pytest -o addopts="" -q tests/module05/test_m05_l02_projection.py        → 22 passed
python -X utf8 -m pytest -o addopts="" -q tests/module05 tests/module04/test_m04_l00_defects.py \
       tests/module04/test_m04_l02_protocol.py                                             → 120 passed
python -m flake8 --max-line-length 120 src/inventory tests/module05                        → 0
python -m flake8 src tests --count --select=E9,F63,F7,F82                                  → 0
```

La première exécution a donné 19 réussis et 3 échecs. Ils venaient des tests, pas du moteur :
- un calcul manuel erroné en mode attente (besoin du jour 2) ;
- deux appels dont l'horizon était déduit du nombre de lignes de consommation.

Les attendus ont été recalculés. Aucune assertion n'a été affaiblie.

La suite complète est laissée à la CI : 6 tâches sur la PR #31.

Ressources :
- une dizaine de minutes de calcul local ;
- aucun Docker, aucune installation ;
- aucune donnée privée, aucun jeu final (M04 ou M05) ;
- aucun processus laissé actif.

La recette graphique est **non réalisée** : elle est sans objet, faute d'interface.

## 4. Défauts : résolus et réserves

| Défaut | État après L02 |
|---|---|
| STK-01 | projection livrée. **Encore ouvert** : aucune politique ni quantité à commander (L03 à L05), import par l'interface (L09) |
| STK-07 | traité **pour la projection** : ruptures totales, partielles et temporaires ; ordre jamais inventé ; une fin de journée à 0 n'est jamais datée. **Encore ouvert** : la censure du moteur M04 reste lue en fin de journée ; seuils de censure en L03 |
| STK-02, 03, 04, 08 | inchangés, ouverts (L03, L04) |
| STK-05, 06, 09, 10 | confinés (L01), non résolus |
| STK-11, 12 | inchangés |

**Aucun défaut n'est déclaré entièrement résolu par L02.** La projection est un calcul théorique sur une
consommation fournie. Elle **ne valide aucune politique** et ne mesure aucun niveau de service.

**Limites publiées** (`CONTRAT_PROJECTION.md` §10) :
- réservations supposées constantes ;
- consommation centrale, sans incertitude ;
- moment des relevés `physique` et `disponible` supposé ;
- une seule règle de report.

Les réserves des modules précédents restent ouvertes : SEC-06, SEC-07, ML-45, ML-46, REEL-BIAIS, REEL-Z1.

## 5. Verdict

**GO technique pour L03**, sous réserve de la CI verte sur le SHA final.

L03 n'est **pas commencé**. Il devra qualifier :
- les niveaux A/B/C, à partir des motifs publiés ici ;
- les seuils de fraîcheur et de censure ;
- la demande sur la durée de protection (D-M05-04).

Rien n'est fusionné ni déployé.

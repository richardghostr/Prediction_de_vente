# Bilan des modules 01 à 06

Date : 02/01/2027. Référence auditée : `main` `fc2ec51`. Audit en lecture seule : aucun fichier applicatif modifié.

## Comment lire ce dossier

| Étiquette | Sens |
|---|---|
| **Documenté** | écrit dans un rapport du dépôt, non revérifié ici |
| **Implémenté** | lu dans le code au SHA audité |
| **Testé** | couvert par un test ou une recette exécutés (référence citée) |
| **Observé** | reproduit pendant cet audit, sur données synthétiques, hors du dépôt |

Les sigles : CI = vérifications automatiques de GitHub ; PR = demande de fusion ; ML = apprentissage automatique ;
P0 à P3 = gravité, de critique à mineure.

| Document | Contenu |
|---|---|
| Ce document | État de chaque module, problèmes communs, sécurité et exploitation |
| [ARCHITECTURE_ACTUELLE.md](ARCHITECTURE_ACTUELLE.md) | Architecture réelle, état et flux |
| [MATRICE_FONCTIONNALITES.md](MATRICE_FONCTIONNALITES.md) | Prévu, disponible, testé, manquant |
| [REGISTRE_RISQUES_TRANSVERSAL.md](REGISTRE_RISQUES_TRANSVERSAL.md) | Registre unique `TRV-xx` |
| [BILAN_SCIENTIFIQUE.md](BILAN_SCIENTIFIQUE.md) | Modules 04 et 05 |
| [BILAN_PERFORMANCES.md](BILAN_PERFORMANCES.md) | Mesures et limites matérielles |
| [PREPARATION_MODULE_07.md](PREPARATION_MODULE_07.md) | Plan M07, sans implémentation |
| [FEUILLE_DE_ROUTE_PRIORISEE.md](FEUILLE_DE_ROUTE_PRIORISEE.md) | Ordre proposé |

## 1. Conclusion

- Horizon est une application **complète en développement local** : toute la chaîne, de l'import à la décision de
  stock, existe et fonctionne sur données synthétiques.
- Elle n'est **pas prête pour la production**. SEC-06 (charge réelle) et SEC-07 (HTTPS, domaine) restent ouverts, et
  rien n'assure encore l'exploitation : ni surveillance, ni sauvegarde planifiée, ni retour arrière de modèle.
- La valeur scientifique n'est **pas démontrée sur des entreprises réelles** : M04 « NO GO », M05 « transfert non démontré ».
- Un pilote accompagné est envisageable **après** les corrections de l'échéance A et les conditions de la feuille de route.
- L'audit a trouvé **quatre défauts absents des registres consultés** (§3). Les deux plus importants touchent les
  recommandations de stock.

## 2. État par module

### M01 — Entraînement et file de tâches

| Axe | Constat |
|---|---|
| Rôle | File SQLite persistante, worker séparé, verrous, annulation, publication du modèle (`src/workspace/queue.py`, `queue_worker.py`, `jobs.py`) |
| Force | Un échec d'entraînement laisse le modèle précédent en service dans les prévisions |
| Dette | Pas de pointeur de modèle actif : chaque module déduit « le bon run » à sa façon (TRV-02) |
| Preuves | Bonnes : tests de concurrence, recettes Windows et Linux, `windows-training` en CI |
| Manque | Limite par organisation sur les entraînements ; supervision du worker |
| Dépend de | M03 (version des données) ; utilisé par M04, M05 |

### M02 — Sécurité et organisations

| Axe | Constat |
|---|---|
| Rôle | Comptes, sessions, rôles, isolation par organisation (`src/security/`) |
| Force | 133 routes examinées par lecture : aucune route d'API sans authentification trouvée. Isolation 928/928 en M06-L11 |
| Dette | Cycle de vie des espaces incomplet (TRV-03) ; cycles d'import avec `serve` et `workspace` |
| Preuves | Bonnes en local ; **aucune** derrière un vrai proxy ou sous charge réelle |
| Manque | Réinitialisation du mot de passe en ligne, rétention du journal d'audit, double authentification (non prévue) |
| Statut | Clôture conditionnelle ; SEC-06, SEC-07, PASSWORD-RESET, GG-04 ouverts |

### M03 — Import et qualité des données

| Axe | Constat |
|---|---|
| Rôle | Lecture, correspondance des colonnes, qualité, assemblage, versions immuables, imports incrémentaux |
| Force | Aucune décision destructrice automatique ; lignée complète ; publication atomique |
| Dette | `ingest.py:normalize` fait 652 lignes ; `ingest.py:ingest` 317. Ce sont les fonctions les plus risquées à modifier |
| Preuves | Les plus solides du projet : 1 005 tests locaux (M06-L11), registre ING tracé, contrôle de mutation |
| Manque | ING-16 et ING-24 partiels (mémoire) ; aucune purge réelle des versions |
| Dépend de | M02 (autorisation) ; tout le reste dépend de lui |

### M04 — Prévision

| Axe | Constat |
|---|---|
| Rôle | Cible, sélection, intervalles, repli, calendrier d'activité, suivi, journal des prévisions émises |
| Force | Protocole honnête : critères gelés avant mesure, abstention déclarée, échecs publiés |
| Dette | Trois modèles évalués puis rejetés restent dans `src` (`models/intermittent.py`), sans usage en production |
| Preuves | Rigoureuses sur données synthétiques ; faibles sur données réelles (deux jeux publics, en développement) |
| Manque | Validation réelle (L15 non exécutée), retour arrière de modèle |
| Statut | Clôturé en local, **validation scientifique NO GO** (7 critères sur 9) |

### M05 — Stocks

| Axe | Constat |
|---|---|
| Rôle | Projection, protection, niveaux A/B/C, politiques, contraintes, recommandations, journal des décisions |
| Force | Dit « je ne sais pas » plutôt que d'inventer une quantité ; aucune commande n'est passée automatiquement |
| Dette | Le calcul de production hérite d'une classe du simulateur ; `constraints.py:propose` (249 lignes), `recommend.py:compute` (247) |
| Défauts nouveaux | TRV-01 (calendrier ignoré par la fraîcheur) et TRV-02 (choix du run) |
| Preuves | Campagnes nombreuses, **aucune concluante** pour une politique générale |
| Statut | Clôture conditionnelle ; PR #31 fusionnée dans `main` (`e77fe93`, 28/12/2026) |

### M06 — Interface

| Axe | Constat |
|---|---|
| Rôle | Interface complète en JavaScript natif, analyses des ventes, référentiel produits, administration |
| Force | Aucune étape de construction ; 82 Kio de JavaScript au départ ; accessibilité contrôlée en CI |
| Dette | `views/data.js` (1 457 lignes), `app.js` (905) ; croissance mémoire du navigateur (UX-101) |
| Preuves | 474/474 contrôles de recette, 648 configurations d'accessibilité, tout en automatique |
| Manque | **Aucun utilisateur réel**, aucun lecteur d'écran, un seul moteur de navigateur |
| Statut | Clôturé sous conditions et intégré dans `main` (`fc2ec51`, 02/01/2027, CI 6/6, run 53259429650) |

## 3. Problèmes transversaux trouvés par cet audit

Méthode : quatre sondes temporaires sur données synthétiques, dans un dossier isolé, avec le code de `fc2ec51`. Elles
affichent un comportement ; ce ne sont pas des tests du dépôt. Elles devront être réécrites en tests de
non-régression avant toute correction.

| Id | Constat observé | Conséquence |
|---|---|---|
| **TRV-01** | Une fermeture ajoutée au calendrier d'activité ne périme pas les recommandations. Un recalcul demandé ensuite rend **le même identifiant et l'ancien fichier**, alors que la projection recalculée est différente | L'utilisateur croit avoir mis à jour ses recommandations ; il relit les anciennes |
| **TRV-02** | Après un entraînement interrompu ayant laissé un run validé mais non publié, les stocks choisissent ce run ; les prévisions gardent le dernier modèle publié | Deux écrans peuvent s'appuyer sur deux modèles différents |
| **TRV-03** | La suppression d'un espace laisse son rattachement à l'organisation | Un nom réutilisé par une autre organisation est refusé, et un dossier vide apparaît chez la première avec le nom saisi |
| **TRV-04** | La sauvegarde en ligne (`src/workspace/backup.py`) omet les vues enregistrées | Perte discrète à la restauration. La sauvegarde à froid, celle utilisée en pratique, les inclut |

Précisions :

- **TRV-01** : sur l'exemple, les quatre références étaient de niveau C, donc sans quantité proposée. L'effet sur une
  quantité A est **déduit du mécanisme, non observé**. Le code contient deux causes : `staleness()` ne regarde pas
  `settings.yaml`, et l'empreinte du jeu (`set_id`) ne l'inclut pas. Le même mécanisme vaut par lecture pour les
  exclusions et la règle Z1, non essayées.
  `docs/module_05/RAPPORT_PERFORMANCE_STK23.md` §6 annonce un recalcul après un changement de calendrier : le calcul
  a bien lieu, mais son résultat n'est pas publié.
- **TRV-02** : situation fabriquée pour la sonde. Sa fréquence réelle est inconnue.
- **TRV-03** : seul le nom est exposé, aucune donnée de vente.

## 4. La chaîne complète

| Maillon | État | Rupture ou réserve |
|---|---|---|
| Import → qualité | solide, testé | lecture XLSX en mémoire (ING-16) |
| Qualité → publication | solide, testé | aucune purge des anciennes versions |
| Publication → entraînement | solide : run lié à `dataset_version_id` | le SHA du code n'est pas enregistré dans le run (TRV-08) |
| Entraînement → prévision | correct | « modèle actif » déduit, jamais enregistré |
| Prévision → stock | **fragile** | TRV-01, TRV-02 ; modèles à état reconstitués seulement si la cadence est déclarée (STK-19) |
| Stock → décision | correct | lecture humaine obligatoire ; le secours couvre une grande part des cas |
| Décision → suivi | correct | journaux volumineux, sans purge |
| Suivi → analyses | correct | les analyses lisent la version publiée, sans les exclusions de M04 : deux totaux peuvent différer, volontairement |

Il existe aussi **deux calendriers** : celui de l'activité (M04) et celui de l'inventaire (M05). Rien n'avertit
quand ils se contredisent (TRV-21).

## 5. Qualité du code

| Mesure (lecture automatique) | Valeur |
|---|---|
| Python dans `src` | ≈ 50 700 lignes |
| JavaScript | ≈ 12 000 lignes |
| Fonctions de plus de 120 lignes | 21 |
| Paires de paquets qui s'importent mutuellement | 12, surtout autour de `workspace` |
| `except Exception` | 97, dont 11 qui ignorent l'erreur |
| `TODO` ou `FIXME` | 0 |

- **Duplication utile à supprimer** : le choix du run actif est écrit à trois endroits (`recommend._active_run`,
  `service.get_run`, `dataset_ops.model_status`). C'est la cause de TRV-02.
- **Ne pas lancer de refonte générale.** Les grandes fonctions sont bien testées. Les découper n'a de sens que
  lorsqu'un lot doit les modifier.
- **Documentation** : 1 734 fichiers suivis sur 2 461 sont dans `docs/`. La preuve est riche, mais l'état courant
  était contredit à plusieurs endroits (§7).

## 6. Sécurité et exploitation

| Sujet | État vérifié | Écart |
|---|---|---|
| Mots de passe, sessions | Argon2id ; sessions de 12 h au plus, 30 min d'inactivité ; CSRF ; CSP stricte | pas de réinitialisation en ligne |
| Limitation des essais | par compte et par adresse, en base partagée | derrière un proxy, toutes les adresses seraient celle du proxy : réglage à définir (SEC-07) |
| Isolation | 928/928 contrôles (M06-L11) | TRV-03 |
| SEC-06 | ouvert | ni charge réelle ni flux de bout en bout mesurés |
| SEC-07 | ouvert | ni HTTPS, ni domaine, ni proxy cible |
| Migrations | identité v1 → v2 faite et vérifiée le 02/01/2027, comptes identiques | pas d'outil général ; retour arrière = restauration |
| Sauvegardes | à froid, vérifiée : 1 332 fichiers, 3,10 Go | manuelle, même machine, non chiffrée |
| Restauration | testée sur copies synthétiques et en recette Docker (CI) | jamais essayée sur une autre machine |
| Journal d'audit | écrit dans la même transaction pour les actions sensibles corrigées en L09-SEC | ni rétention, ni signature |
| Données personnelles | adresses de comptes, actions, adresses réseau | durées de conservation non définies |
| CI | 6 contrôles verts sur `fc2ec51` | pas d'audit de dépendances ; actions non figées par empreinte ; image Docker construite à la demande seulement |
| GitHub | dépôt public | protections de `main` et alertes à activer : politique dans [PREPARATION_MODULE_07.md](PREPARATION_MODULE_07.md) §6 |

Non vérifié : vulnérabilités connues des dépendances (l'outil n'est pas installé et aucune installation n'était
autorisée) ; comportement réel derrière un proxy.

## 7. Incohérences documentaires traitées

| Document | Problème | Correction |
|---|---|---|
| `CLAUDE.md` | M06 « En cours », M05 sans mention de la fusion, ML-07 listé ouvert | statuts mis à jour |
| `README_REFONTE.md` | « Le module 06 n'est pas commencé » | addendum daté |
| `docs/CI_CD.md` | job `ui-a11y` absent, état du 19/12 | état du 02/01/2027 ajouté |
| `docs/architecture.md` | antérieur à la sécurité et à la file | bandeau de renvoi |
| Clôtures M04, M05 et M06, index M06, migration v2, transmission M07 | PR « non fusionnée », migration « non autorisée » | note datée en tête, texte d'origine conservé |
| `BILAN_PERFORMANCES_MODULE_06.md` | « SHA final `8d9d308` » alors que le SHA final est `45c9356` | note datée |

Les rapports de lot gardent leur texte : ils décrivent l'état à leur date. Aucun verdict scientifique n'a changé.

Point laissé au propriétaire : **GAIN-NA** est encore listé ouvert, alors que `docs/module_04/RAPPORT_L01.md`
constate un comportement correct et testé. Il peut être clos par décision.

## 8. Limites de cet audit

- Aucun test complet, banc de performance ni campagne scientifique relancé : les chiffres viennent des rapports cités.
- Les données réelles de l'installation n'ont pas été lues.
- La revue de sécurité est une lecture du code et de quatre parcours, pas un test d'intrusion.

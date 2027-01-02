# Étude UX-59 — première ouverture des analyses à grand volume (M06-L10-BIS, lot H)

Date : 01/01/2027. Résultats bruts : `RESULTATS_UX59_L10_BIS.json`. Banc : `tests/performance/perf_m06_l10_bis_ux59.py`
(jeu synthétique de `perf_m06_l06.py`, graine 20261229, aucune graine scientifique ; un processus neuf par palier ;
trois répétitions ; médianes).

## 1. Où part le temps (mesuré)

| Palier | Lignes | Décompression | Lecture CSV typée | Préparation | Total première ouverture | Analyse ensuite | Pic mémoire |
|---|---|---|---|---|---|---|---|
| 1 000 réf. (400 j) | 400 000 | 20 ms | 830 ms | 189 ms | 1 045 ms | 41 ms | 256 Mio |
| 5 000 réf. (180 j) | 900 000 | 42 ms | 1 661 ms | 459 ms | 2 167 ms | 106 ms | 488 Mio |
| 10 000 réf. (180 j) | 1 800 000 | — | — | — | **non mesuré** | — | — |

Le palier 10 000 a été refusé deux fois par le garde-fou mémoire du banc (1,12 puis 1,25 Gio libres, seuil 1,4 Gio),
même après arrêt de mon serveur QA ; le garde-fou n'a pas été contourné. La référence à 10 000 reste celle de L10
(3 454 ms de préparation des ventes, `RAPPORT_L10.md`). Le coût étant linéaire en lignes entre 1 000 et 5 000,
l'ordre de grandeur attendu à 10 000 est de 4 s ; c'est une **extrapolation**, pas une mesure.

Répartition : lecture CSV ≈ 77-80 %, préparation ≈ 18-21 %, décompression ≈ 2 %. La préparation est déjà vectorisée
(L07) ; son profil montre `factorize`, `isin` et `fillna` sur des colonnes texte, sans boucle Python dominante.

## 2. Pistes examinées

| Piste | Résultat | Décision |
|---|---|---|
| Colonnes texte lues en catégories (moteur C de pandas) | 801 → 764 ms à 1 000 réf. (−5 %), tables et données préparées **identiques** (contrôle exact) | **non retenue** : gain dans le bruit, code plus fragile |
| Lecteur `pyarrow` (multi-fils) | bibliothèque absente du venv | **écartée** : aucune installation autorisée |
| Préchauffage au démarrage ou après publication | déplacerait le coût vers le démarrage ou la publication, et ferait tourner le cache (2 entrées) entre espaces | **écarté** (déjà écarté en L07 ; interdit par la mission : « ne pas déplacer artificiellement le coût ») |
| Cache dérivé persistant par version (tableaux binaires, p. ex. `.npz`) | supprimerait la relecture du CSV après un redémarrage ou une éviction ; première ouverture d'une version nouvelle inchangée | **lot séparé proposé** (§4) : nouvel artefact dans l'espace, hors versions M03 |

## 3. Comportement actuel par situation (lecture du code `src/analytics/sales.py`, non mesuré séparément)

- **Démarrage** : rien n'est préparé (`HORIZON_WARMUP` ne concerne pas les analyses) ; la première ouverture paie la
  lecture complète.
- **Cache chaud** : même espace, même version, même empreinte de manifeste → aucune relecture ; seules l'analyse et les
  filtres sont payés (41-106 ms aux paliers mesurés).
- **Après publication** : nouvelle version ⇒ nouvelle clé ⇒ relecture complète (une fois).
- **Changement d'espace** : cache de 2 préparations (clé = chemin résolu de l'espace, version, empreinte) ; un
  troisième espace évince le plus ancien. La clé contient le chemin de l'espace : deux organisations ne partagent
  jamais une entrée ; l'autorisation est vérifiée par la route avant toute lecture du cache.

## 4. Proposition de lot séparé (non implémentée)

Cache dérivé persistant des tableaux préparés, par (espace, version, empreinte du manifeste) :

- écrit dans l'espace (jamais dans `datasets/<version>/`, immuable), après la première préparation, de façon atomique ;
- relu seulement si l'empreinte du manifeste et la version du format du cache correspondent, sinon ignoré et reconstruit ;
- exclu ou inclus explicitement des sauvegardes et de la rétention M03 (décision à prendre : c'est une vue, reconstructible) ;
- contrôle d'équivalence exacte entre préparation depuis le CSV et relecture du cache (test génératif) ;
- mesures : redémarrage à chaud, éviction, publication, pic mémoire, taille disque à 10 000 et 50 000 références.

Ce lot touche le stockage de l'espace (artefact nouveau, sauvegarde, nettoyage) : il relève d'une décision du
propriétaire et d'une coordination avec les règles M03, d'où sa séparation de L10-BIS.

## 5. Statut

UX-59 reste **ouvert, réserve** : aucune optimisation retenue dans L10-BIS ; décomposition mesurée à 1 000 et 5 000
références ; 10 000 non remesuré (mémoire libre insuffisante) ; lot séparé proposé.

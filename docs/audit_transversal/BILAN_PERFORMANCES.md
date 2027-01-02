# Bilan des performances

Date : 02/01/2027. Aucun banc relancé. **[M]** mesuré, **[E]** estimé, **[NV]** non vérifié.
Machine des mesures : Windows 11, 16 Go de mémoire, 12 cœurs logiques, réseau local. Ces temps ne
décrivent pas un hébergement.

## 1. Mesures par étape

| Étape | Volume | Temps | Mémoire | Statut | Source |
|---|---|---|---|---|---|
| Import CSV | 100 000 lignes | 6,5 s | 203 Mio | M | `module_03/PERFORMANCE_ET_MEMOIRE.md` |
| Import CSV | 500 000 lignes | 22,3 s | 482 Mio | M | même source |
| Import CSV | 1 000 000 lignes (limite) | 43,9 s | 847 Mio, 1 142 combinés | M | même source |
| Import XLSX | 100 000 lignes | 25,0 s | 228 Mio | M | même source |
| Entraînement et test, synthétique | 40 séries environ, historique long | 135,5 s | 362 Mio | M | `module_04/RAPPORT_L11.md` |
| Entraînement dans l'application | 1 000 références, 150 jours | 181 s | — | M | `module_06/RAPPORT_L08.md` |
| Moteur M04 sur un jeu réel | 60 séries | 54 s | **5,3 Gio** | M | `module_04/RAPPORT_CONSOLIDATION_METIER.md` |
| Prévision à 90 jours | 40 séries | 4,6 s | — | M | `module_04/REVUE_PERFORMANCE_L14.md` |
| Recommandations, premier calcul | 1 000 références | 58,8 s | 1 101 Mio | M | `module_05/RAPPORT_PERFORMANCE_STK23.md` |
| Recommandations, second calcul | 1 000 références | 39,6 s | 852 Mio | M | même source |
| Recommandations, premier calcul | 2 500 références | ≈ 150 s | — | E | même source |
| Analyses, première ouverture | 1 000 références, 400 jours | 1,0 s | 256 Mio | M | `module_06/ETUDE_UX59_L10_BIS.md` |
| Analyses, première ouverture | 5 000 références, 180 jours | 2,2 s | 488 Mio | M | même source |
| Analyses, première ouverture | 10 000 références | 3,5 s en L10, 4,8 s en L09 | — | M, non remesuré en L10-BIS | même source, `RESULTATS_PERF_L09_BIS.md` §4 |
| Page prête à chaud, pire page | supermarché | 161 ms (p95) | — | M | `module_06/BILAN_PERFORMANCES_MODULE_06.md` |
| Recherche dans le référentiel | 50 000 références | 183 à 191 ms (p95) | — | M | `module_06/RESULTATS_PERFORMANCE_L10.md` |
| Lectures pendant un import de 200 000 lignes | 6 clients, 180 requêtes | 75 ms (p95) | — | M | `RAPPORT_CONSOLIDATION_MODULES_01_02_03.md` |
| Code initial du navigateur | — | 82 Kio | — | M | bilan M06 |
| Plusieurs dizaines d'utilisateurs | — | — | — | **NV** (SEC-06) | — |

p95 = 95 mesures sur 100 sont plus rapides. Les pics de mémoire d'entraînement additionnent ceux de chaque
processus : c'est une borne prudente.

## 2. Ce qui limite vraiment

1. **La mémoire de la machine.** Il restait 1,4 Gio libre pendant cet audit. Le protocole sur données réelles exige
   6 Gio libres : sur ce poste, il faut fermer les autres applications.
2. **Le calcul des recommandations.** La part dominante n'est plus la reconstitution des prévisions mais la chaîne
   de décision (≈ 26 s), laissée intacte pour ne pas changer un résultat.
3. **Un seul calcul lourd à la fois.** Sur un seul hôte, c'est une protection et non un défaut.
4. **L'interface n'est pas un point de blocage** aux volumes mesurés.

Objectifs non atteints : recommandations sous 20 s et 500 Mio à 1 000 références ; croissance de la mémoire du
navigateur sous 10 % (+62 à +71 % après 50 et 100 navigations ; +4,6 à +6,1 % en navigation longue).

## 3. Croissance du stockage

| Poste | Croissance | Statut |
|---|---|---|
| Versions de données | 14,9 Mio pour 100 000 lignes et 3 versions | M |
| Journal des prévisions | 250 à 550 Mo par an pour 1 000 séries | E, à partir de 54 octets par ligne mesurés |
| Journal des décisions | ≈ 1,1 Go par an pour 1 000 références | E, cadence d'usage à confirmer |
| Cache des recommandations | 63 Mo à 1 000 références, remplacé à chaque fois | M |
| Sauvegarde complète du propriétaire | 3,10 Go par exemplaire | M |
| Runs, journal d'audit, sessions expirées | croissance continue, non chiffrée | NV |

Pour 1 000 références, compter environ **1,4 à 1,7 Go par an et par espace** pour les deux journaux, sans les modèles
ni les versions [E]. L'archivage existe en commande, en simulation par défaut ; rien ne le planifie.

## 4. Recommandation sur UX-59

**Lot M03 séparé, non urgent, après les corrections de l'échéance A.**

- Il ne touche que la première ouverture : après un redémarrage, une publication, ou l'ouverture d'un troisième
  espace. Ensuite, une analyse prend 41 à 106 ms aux volumes mesurés.
- 77 à 80 % du temps est la relecture du CSV. Un cache binaire dérivé peut la supprimer, mais pas la première
  préparation d'une nouvelle version.
- Il crée un nouveau fichier par espace. Il faut d'abord décider s'il entre dans la sauvegarde et la purge : ce
  sujet est traité par M07-L02.
- **Le faire avant un pilote seulement si** ce pilote dépasse 5 000 références, ou si des utilisateurs s'en plaignent.

## 5. À mesurer plus tard

| Mesure | Quand |
|---|---|
| Charge de plusieurs utilisateurs, avec un import en parallèle | préproduction (SEC-06) |
| Recommandations à 2 500 références | machine avec assez de mémoire libre |
| Temps et mémoire d'entraînement sur les données du pilote | avant la première séance |
| Taille réelle des journaux après un mois | pendant le pilote |

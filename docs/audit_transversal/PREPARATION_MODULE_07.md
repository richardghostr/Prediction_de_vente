# Préparation du module 07 (exploitation des modèles et industrialisation)

Date : 02/01/2027. **Rien n'est implémenté.** Ce plan s'appuie sur `README_REFONTE.md` §9 et
`docs/module_06/TRANSMISSION_MODULE_07.md`. Il attend la décision du propriétaire.

## 1. Ce qui existe déjà et ne doit pas être reconstruit

| Besoin | Existant à réutiliser | Ce qui manque |
|---|---|---|
| Registre de modèles | `runs/<run>/run.json` : version des données, empreintes, versions des bibliothèques, protocole | pointeur actif, statut, empreinte du modèle, SHA du code |
| Publication atomique | `publish.py`, verrou par espace, pointeur des versions de données | le même principe pour les modèles |
| File et worker | `queue.py`, `queue_worker.py` | limite par organisation |
| Journal des prévisions émises | `evaluation/journal.py` et sa commande d'archivage | planification |
| Suivi de la qualité | `evaluation/tracking.py` : biais, seuil lié au bruit | historique des états et avertissement d'une personne |
| Sauvegarde | `scripts/maintenance/cold_backup.py` : copie, vérification, restauration | planification, copie externe, chiffrement |
| Santé | `/health/live`, `/health/ready`, `horizon-status.bat` | mesures dans le temps |
| Recette de conteneur | `docker-qa.yml`, sur GitHub, sans Docker local | image publiée et identifiée |
| CI | six contrôles Linux et Windows | audit de dépendances, actions figées |

## 2. Choix technologiques

Règle : aucune dépendance sans besoin démontré.

| Technologie | Décision proposée | Raison ou seuil de déclenchement |
|---|---|---|
| Serveur MLflow ou équivalent | **non** | les runs contiennent déjà l'essentiel ; ce serait un service de plus sur une machine à 16 Go |
| PostgreSQL | **plus tard** | si deux hôtes doivent écrire, ou si des attentes de verrou SQLite sont mesurées |
| Stockage objet | **plus tard** | si deux hôtes lisent les mêmes modèles, ou pour la copie externe des sauvegardes |
| Prometheus et Grafana | **non en local** | un journal structuré et une page d'état suffisent ; à revoir en préproduction |
| Redis ou file externe | **non** | la file SQLite couvre un seul hôte |
| Orchestrateur de tâches | **non** | le planificateur du système suffit pour quelques tâches |
| Docker en production | **oui** | image construite par GitHub Actions ; Docker local n'est pas nécessaire |
| Kubernetes | **non** | aucun besoin : un hôte, une API, un worker |
| Assistant IA | **non** | facultatif dans le plan directeur ; aucun besoin utilisateur établi |

## 3. Lots proposés

Taille : S = une PR courte ; M = une PR avec recette ; L = plusieurs PR. Les prix d'hébergement ne sont pas chiffrés :
aucun tarif n'a été relevé.

| Lot | Contenu | Dépend de | Critères d'acceptation | Taille et coût |
|---|---|---|---|---|
| **L00** Cadrage | décisions du §5, état de référence, critères gelés | échéance A terminée | décisions datées ; aucun code | S ; aucun achat |
| **L01** Modèle actif et retour arrière | pointeur unique, statuts (validé, publié, retiré), empreinte vérifiée avant chargement, SHA du code et heure UTC dans le run | L00 | un seul lecteur du pointeur ; retour arrière en une action, journalisé ; fichier altéré refusé ; anciens runs lisibles ; prévisions et stocks toujours d'accord | M ; aucun achat |
| **L02** Sauvegarde et conservation | sauvegarde planifiée, copie externe chiffrée, essai de restauration, purge décidée des versions, runs et journaux | L01, choix du support | restauration réussie hors du dossier d'origine, durée mesurée ; purge en simulation d'abord ; rien de référencé n'est supprimé | M ; prix du support externe |
| **L03** Surveillance | journal structuré, page d'état pour l'administrateur, alertes : worker arrêté, échec, disque, sauvegarde ancienne, dérive | L01 | chaque alerte provoquée par un test ; aucune donnée de vente dans les journaux ; surcoût mesuré | M ; aucun achat en local |
| **L04** Réentraînement contrôlé | proposition motivée, comparaison du nouveau modèle à l'actif sur la même période, accord humain | L01, L03 | jamais de remplacement automatique ; refus si moins bon selon une règle gelée ; cadence déclarée transmise aux stocks (STK-19) | M ; un entraînement par essai |
| **L05** Chaîne de livraison | audit de dépendances, versions avec empreintes, actions et image figées, droits minimaux, image publiée par SHA | L00, peut avancer en parallèle | chaque image est liée à un SHA ; faille grave = contrôle rouge ou exception datée | M ; minutes GitHub |
| **L06** API versionnée | préfixe `/api/v1`, documentation pour les comptes autorisés, règle de compatibilité | L01 **et un client externe réel** | ancienne route maintenue ; test de contrat | M ; conditionnel |
| **L07** Préproduction | un serveur, Docker Compose, HTTPS, proxy déclaré, secrets hors du dépôt, mesure de charge | L02, L03, L05, accord écrit | SEC-06 et SEC-07 évalués sur preuves ; restauration et retour à l'image précédente réussis | L ; hébergement et domaine |
| **L08** Incidents et clôture | fiches d'incident, exercice, bilan | L01 à L05 ; L07 si autorisé | trois exercices : modèle défectueux, disque plein, restauration | S ; aucun achat |

Hors du module : PostgreSQL et stockage objet. Une note d'évaluation suffit tant que les seuils du §2 ne sont pas
atteints. Les connecteurs ERP attendent un client identifié.

### Ordre

```mermaid
flowchart LR
  A["Corrections A"] --> L00 --> L01 --> L02 --> L08
  L01 --> L03 --> L04 --> L08
  L00 --> L05 --> L08
  L02 --> L07
  L03 --> L07
  L05 --> L07
  L07 -.->|si autorisé| L08
  L01 -.->|client externe| L06
```

**Arrêt possible sans L07** : Horizon reste local, mais devient exploitable. L07 engage de l'argent et une
exposition ; il demande une décision distincte.

## 4. Contraintes de la machine

- Windows, 16 Go, souvent moins de 2 Go libres, pas de Docker local. Donc : jeux réduits en local, suite complète et
  image sur GitHub.
- Un seul travail lourd à la fois. La comparaison de modèles de L04 doit être séquentielle.
- Python 3.14 en local, 3.11 dans l'image et la CI Linux. Un modèle enregistré avec l'un n'est **pas** garanti
  lisible par l'autre. L01 doit refuser clairement une version incompatible, au lieu d'un simple avertissement.

## 5. Décisions attendues du propriétaire

1. Support et chiffrement de la sauvegarde externe ; accord pour une tâche planifiée, car `CLAUDE.md` l'exclut
   aujourd'hui dans ses règles de maintenance.
2. Durées de conservation : versions, runs, journaux, audit, comptes.
3. Qui reçoit les alertes, et comment.
4. Autorisation et budget de préproduction, si L07 est souhaité.
5. Dépôt public ou privé. Public, le code et tous les rapports sont lisibles par chacun.

## 6. Politique de protection de `main`, pour un développeur seul

**Proposée, non appliquée.** Aucun réglage GitHub n'a été modifié.

| Réglage | Valeur | Raison |
|---|---|---|
| Règle active ciblant `main` | oui | aucune protection n'est active aujourd'hui |
| PR obligatoire | oui, **0 approbation** | GitHub ne permet pas d'approuver sa propre PR : exiger une approbation bloquerait tout |
| Contrôles obligatoires | `test`, `ui-a11y`, `windows-training`, `windows-qa-script`, `windows-import-worker-versions (3.11)` et `(3.14)` | les six contrôles actuels |
| Branche à jour avant fusion | oui | un seul développeur : peu de gêne |
| Conversations résolues | oui | garde une trace |
| Poussée forcée et suppression | interdites | protège l'historique |
| Contournement | administrateur, par PR seulement | dépannage possible, mais visible |
| Historique linéaire | **non** | le projet fusionne par commit de fusion |
| Alertes de dépendances, détection de secrets et blocage à la poussée | activés | à activer dans les réglages du dépôt |
| Comptes en écriture | liste revue, droits réduits au besoin | moindre privilège |

Attention : si un contrôle obligatoire est renommé dans la CI, les PR restent bloquées. Mettre la règle à jour dans
la même opération. GitGuardian peut être ajouté aux contrôles obligatoires si sa présence est constante.

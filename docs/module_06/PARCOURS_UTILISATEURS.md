# M06-L00 — Personas et parcours utilisateurs

**Statut.** Les personas sont des **hypothèses de travail**. Elles sont déduites du produit (`README_REFONTE.md`, rôles M02, contrats M04-M05) et non d'une étude : **aucun participant n'a été interrogé ni observé**.

Les parcours décrivent l'interface de `main` `e77fe93`.
- Le nombre d'actions (clics, saisies, touches) est **compté sur le code et les captures** pour le chemin le plus court connu.
- Le temps indiqué est le **temps technique mesuré** (page prête, appel API) sur l'instance QA à 8 séries.
- **Aucun temps d'utilisation humaine n'est estimé.**

## 1. Personas (hypothèses)

| ID | Persona | Rôle Horizon | Question principale | Fréquence supposée | Besoin d'interface |
|---|---|---|---|---|---|
| A | Gérant de petit commerce | administrateur de son organisation | « Qu'est-ce que je commande cette semaine ? » | hebdomadaire | phrases, peu de chiffres, mobile |
| B | Directeur commercial | lecteur ou analyste | « Mes ventes tiennent-elles ? Que prévoit-on ? » | hebdomadaire | synthèse, comparaison, export pour réunion |
| C | Acheteur | analyste | « Quelles commandes passer, en quelle quantité ? » | quotidienne | file de priorités, quantité, motif, simulation |
| D | Gestionnaire de stocks | analyste | « Quel stock est faux, en rupture, en excès ? » | quotidienne | relevés, écarts, suivi des décisions |
| E | Analyste | analyste | « D'où viennent ces chiffres ? Sont-ils fiables ? » | quotidienne | filtres, tableaux, exports, versions de données |
| F | Data scientist | analyste (mode expert) | « Quel modèle, quelle erreur, pourquoi ? » | ponctuelle | fiabilité, comparaison, explication, entraînement |
| G | Administrateur | administrateur | « Qui a accès ? Quel espace ? » | ponctuelle | membres, espaces, paramètres |
| H | Lecteur | lecteur | « Je consulte, sans rien casser » | ponctuelle | lecture seule claire, aucune action proposée qui sera refusée |

## 2. Parcours de bout en bout

Colonnes :
- « Actions » : chemin le plus court, compté ;
- « Impasses » : observées ou démontrées par le code ;
- « Technique » : mesuré (voir `AUDIT_UX_UI.md` §6).

| # | Parcours | Persona | Pages / étapes actuelles | Actions | Erreurs, impasses | Technique | Simplification proposée (lot) |
|---|---|---|---|---|---|---|---|
| P-01 | Se connecter et comprendre la situation du jour | A, B | Connexion → Tableau de bord | 3 | 2 indicateurs vides, deux chiffres de fiabilité (UX-05, UX-06) | ≈ 322 ms | phrase-titre « ce qui compte aujourd'hui » + 3 faits (L03) |
| P-02 | Créer un espace | A, G | barre latérale → Nouvel espace (modale) → nom → créer | 4 | — | — | conservé ; assistant de premier usage (L08) |
| P-03 | Importer un premier fichier | A, E | Données → dépôt → questions 1-3 → récapitulatif → publier | 8 à 12 selon les questions | parcours long, mais chaque décision est explicite (M03) | — | conservé tel quel côté règles ; présentation par étapes (L08) |
| P-04 | Corriger une décision de qualité | E | Données → qualité → série → décision → republier | 6 | densité de l'écran Données | 85 ms (API la plus lente) | lien direct depuis l'alerte (L08) |
| P-05 | Lancer un entraînement | E, F | Données (autorisation de préparation) → Modèles → entraîner | 5 | autorisation rangée dans Données, entraînement dans Modèles ; un espace en échec affiche l'exception anglaise (UX-07) | — | « Préparer les prévisions » au même endroit (L07) |
| P-06 | Lire la prévision d'un produit | B, C | Prévisions → recherche → ligne → tiroir de la série | 4 | fourchette fictive dans le tiroir (UX-01) ; unité « u. » (UX-03) | ≈ 319 ms | fiche produit unique ventes + prévision + stock (L03, L05) |
| P-07 | Comparer deux périodes de ventes | B | aucun écran dédié ; tableau de bord partiel | — (impossible) | an dernier « — » ; pas de sélection de période | — | Analyses > Ventes avec comparaison (L06) |
| P-08 | Filtrer par magasin et rayon | B, E | filtre propre à chaque vue, perdu au changement de vue | 2 par vue | contexte non partagé (UX-20) | — | contexte partagé dans l'URL, remis à zéro au changement d'espace (L02) |
| P-09 | Exporter pour une réunion | B (lecteur) | Tableau de bord → Exporter CSV | 1 | **403 JSON brut pour le lecteur** (UX-02) | — | bouton masqué pour le lecteur + mention (L01) |
| P-10 | Vérifier la fiabilité | B, F | Fiabilité (simple) / Modèles (expert) | 1 | nom changeant (UX-08) ; granularité implicite (UX-06) | ≈ 321 ms | « Fiabilité des modèles » unique (L02, L07) |
| P-11 | Traiter les priorités de stock du jour | C | Stocks → Aperçu → liste → fiche → retour, pour chaque produit | 3 par produit | listes de liens, pas de file (UX-10, UX-23) ; 15 cibles < 24 px | ≈ 321 ms | file de travail + détail côte à côte, j / k (L05) |
| P-12 | Simuler une commande | C | fiche stock → formulaire → Simuler | 4 | lecteur : message clair « réservé aux analystes » (correct) | — | curseur ou pas à pas, résultat immédiat (L05) |
| P-13 | Déclarer une décision et suivre son effet | C, D | Stocks → Suivi → formulaire | 5 | onglet distinct de la fiche | 445 ms (API la plus lente mesurée) | décision déclarée depuis la fiche (L05) |
| P-14 | Saisir des relevés d'inventaire | D | Stocks → Imports → formulaire ou fichier | 4 | imports de stock séparés des imports de ventes | — | Données > Imports unifié (L08) |
| P-15 | Comprendre un niveau C | C, D | fiche stock → motif | 2 | motif présent (M05) ; vocabulaire technique en expert | — | motif + action suivante (L05) |
| P-16 | Déclarer une promotion à venir | B, C | Données → promotions et prix | 3 | rangé dans Données (UX-09) | — | Prévisions > Événements à venir (L02) |
| P-17 | Compléter un fichier pour l'avenir | E | Prévisions → Compléter votre fichier | 3 | rangé dans Prévisions (UX-09) | — | Données > Compléter (L02) |
| P-18 | Inviter un membre | G | barre latérale → Membres → Inviter | 4 | — | — | Administration > Membres (L09) |
| P-19 | Changer d'espace ou d'organisation | E, G | bouton d'espace → choix | 2 | noms tronqués (UX-17) ; filtres non partagés, donc aucune fuite observée, mais rien n'est spécifié pour le futur contexte partagé | — | sélecteur avec organisation + remise à zéro du contexte (L02, D-M06-05) |
| P-20 | Utiliser l'application sur mobile | A, C | toutes les vues à 375 px | — | titres tronqués, débordements (UX-11, UX-16) | — | navigation mobile dédiée (onglets ou tiroir) (L04) |

## 3. Constats transverses

- **Trois parcours sont impossibles ou en impasse** : P-07 (comparaison), P-09 (export lecteur) et la partie « an dernier » de P-01.
- Les parcours d'achat (P-11 à P-15) sont **complets mais éclatés** sur six onglets. Ils gagneraient le plus à la refonte : file de travail, fiche unique, décision au même endroit.
- Les parcours de données (P-03 à P-05) reposent sur des **règles M03 qu'il ne faut pas simplifier** (décisions proposées puis décidées). La refonte ne change que leur présentation.
- Avant d'adopter l'architecture cible, il faudrait une **validation par de vrais utilisateurs**, d'au moins une personne par persona prioritaire (A, C, E). Elle est prévue au plan de validation, sans être revendiquée ici.

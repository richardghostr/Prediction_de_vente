# M06-L00 — Architecture de l'information cible (proposition)

**Statut** : proposition soumise à la validation du propriétaire. Rien n'est implémenté en L00.

## 1. Principe

Les fonctions sont aujourd'hui rangées selon l'ordre de construction des modules : Données (M03), Modèles (M04), Stocks (M05).

La cible les range selon **les questions des utilisateurs**, en quatre univers :

| Univers | Question | Personas |
|---|---|---|
| **Piloter** (BI) | Que s'est-il passé ? Où en sommes-nous ? | A, B, E |
| **Prévoir** (Demand) | Que va-t-il se passer ? Avec quelle fiabilité ? | B, C, E, F |
| **Approvisionner** (Inventory) | Que dois-je décider maintenant ? | A, C, D |
| **Données et modèles** (Data & AI Studio) | D'où viennent les chiffres ? Comment les améliorer ? | E, F, G |

## 2. Arborescence cible

```text
Accueil                          — « ce qui compte aujourd'hui » (phrase + 3 faits + décisions en attente)
Piloter
  Ventes                         — par produit, rayon, magasin ; comparaison de périodes ; export de la sélection
  Analyses                       — (L06) vues enregistrées, comparaison à l'an dernier si 364 j d'historique
Prévoir
  Prévisions                     — courbes par unité, fourchette si publiée, tableau par produit
  Événements à venir             — promotions et prix annoncés (déplacé depuis Données)
  Fiabilité des modèles          — un seul nom (ex. « Modèles » / « Fiabilité »)
Approvisionner
  Priorités                      — file de travail (rupture, avant livraison, bientôt, inconnu, excès)
  Fiche produit                  — ventes + prévision + stock + décision + simulation (une seule fiche, adressable)
  Suivi des décisions            — décisions déclarées et leur effet
  Fournisseurs                   — délais, conditionnements, contraintes
Données et modèles
  Imports                        — ventes ET stocks au même endroit ; compléter un fichier (déplacé depuis Prévisions)
  Qualité et versions            — décisions de qualité, versions, retour arrière
  Préparation et entraînement    — autorisation de préparation + entraînement réunis
Administration                   — membres, espaces (administrateur seulement)
Paramètres                       — profil, thème, mode simple/expert, calendrier d'activité
```

Correspondance avec l'existant (aucune route serveur ne change ; seules les ancres de l'interface changent, avec redirection des anciennes) :

| Aujourd'hui | Cible |
|---|---|
| `#/<esp>/dashboard` | Accueil |
| `#/<esp>/forecasts` | Prévoir > Prévisions |
| tiroir `?serie=` | Fiche produit (onglet Prévision) |
| `#/<esp>/data` (import, qualité, versions) | Données et modèles > Imports, Qualité et versions |
| `plan.js` (dans Données) | Prévoir > Événements à venir |
| `fillfile.js` (dans Prévisions) | Données et modèles > Imports > Compléter |
| `consent.js` + entraînement dans Modèles | Données et modèles > Préparation et entraînement |
| `#/<esp>/models` | Prévoir > Fiabilité des modèles |
| `#/<esp>/stocks` (6 onglets) | Approvisionner > Priorités, Suivi, Fournisseurs ; « préparation » et « imports » vont dans Données et modèles |
| tiroir `stocks?p=` | Fiche produit (onglet Stock) |
| Membres (barre latérale) | Administration |

## 3. Mécanismes transverses

| Mécanisme | Proposition | Garde-fou |
|---|---|---|
| **Contexte partagé** | magasin × rayon × période dans l'URL (`?m=&r=&p=`), lu par toutes les vues | remis à zéro à **chaque** changement d'espace ou d'organisation. Jamais conservé dans le stockage local entre organisations (D-M06-05) |
| **Recherche globale / palette** | Ctrl+K et `/` conservés ; résultats groupés (produits, vues, espaces, actions) | ne propose que les actions autorisées par le rôle |
| **Fil d'Ariane** | sur les fiches et sous-pages | — |
| **Liens directs** | chaque vue, fiche et filtre a une adresse | anciennes ancres redirigées pendant au moins une version |
| **Simple / expert** | même structure de page ; l'expert **ajoute** des colonnes et des codes, sans renommer les pages | message lors de la bascule |
| **Rôle** | les actions interdites ne sont **pas affichées** (lecteur) ; une mention indique ce que le rôle ne permet pas | le serveur reste la seule autorité (403 inchangé) |
| **Changement d'espace / organisation** | sélecteur avec nom complet et organisation | vider les caches API (`Map` d'`api.js`), le contexte, les tiroirs ouverts et les sélections |
| **Mobile** | barre d'onglets (4 entrées : Accueil, Ventes ou Prévoir, Priorités, Plus) ou tiroir, selon la direction choisie | aucune fonction réservée à l'ordinateur sans le dire |

## 4. Navigation selon les prototypes

| Direction | Navigation principale | Mobile |
|---|---|---|
| A, Executive | barre horizontale (Accueil, Ventes, Prévisions, Stocks, …) | barre d'onglets en bas |
| B, Operational | rail d'icônes + barre de commande (recherche, contexte) | barre d'onglets en bas, liste puis détail |
| C, Signature | barre latérale groupée par univers + contexte en phrase (« Je regarde … ») | tiroir |

Le choix de direction fixe la navigation. L'arborescence (§2) est commune aux trois.

## 5. Implémentation L02 (28/12/2026)

Arborescence servie (`src/web/assets/js/nav.js`, source unique du menu, de la palette, des raccourcis et du titre
d'onglet) :

| Univers | Rubrique | Ancre |
|---|---|---|
| Piloter | Synthèse | `dashboard` |
| Prévoir | Prévisions · Événements à venir · Fiabilité des modèles | `forecasts` · `events` · `models` |
| Approvisionner | Situation des stocks · Produits à suivre · Suivi des décisions · Fournisseurs | `stocks?tab=apercu` · `produits` · `suivi` · `fournisseurs` |
| Données et modèles | Ventes : import et qualité · Compléter un fichier · Stocks : préparation · Stocks : imports et saisie | `data` · `fill` · `stocks?tab=preparation` · `stocks?tab=imports` |
| Administration | Membres (administrateurs) | fenêtre existante |

Écarts assumés avec §2 et §3 : « Accueil » reste la Synthèse existante (refonte au lot du tableau de bord) ;
« Ventes » et « Analyses » (Piloter), « Priorités » et « Fiche produit » (Approvisionner), la réunion des imports
et la fusion préparation / entraînement relèvent des lots métier ; le contexte partagé est `?store=` seul (D-M06-23),
pas `?m=&r=&p=`. Paramètres : thème et niveau de détail dans la barre du haut (ou le tiroir sous 420 px).

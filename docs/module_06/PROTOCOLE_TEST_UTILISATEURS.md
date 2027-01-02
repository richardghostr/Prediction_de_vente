# M06-L10 — Protocole de test avec des utilisateurs (préparé, non exécuté)

Ce protocole est écrit **avant** toute séance (V-UX-01). Aucun participant n'a été contacté. Aucun résultat humain
n'existe : tant que des séances réelles n'ont pas eu lieu, V-UX-01 reste « non réalisée ». Les parcours joués
automatiquement en L10-D (personas) ne remplacent pas ces séances et ne sont jamais présentés comme tels.

## 1. Objectif

Vérifier que des personnes du métier, sans aide, comprennent la situation du jour, lisent une prévision et
traitent des priorités de stock, et repérer ce qui les arrête. Ce n'est ni une mesure de précision des
prévisions, ni une validation commerciale, ni un test d'accessibilité avec technologie d'assistance.

## 2. Participants

- 3 à 5 personnes, au moins une par profil A (gérant), C (acheteur) et E (analyste) de `PARCOURS_UTILISATEURS.md`
  ; si possible une personne B (direction) et une personne H (lecteur).
- Critères : travaille ou a travaillé dans le commerce de détail ou l'approvisionnement ; n'a jamais utilisé
  Horizon ; aucun membre de l'équipe de développement.
- Consentement écrit avant la séance (finalité, durée, enregistrement d'écran **seulement** si accepté, droit de
  s'arrêter). Aucune donnée personnelle dans le dépôt : participants désignés U1…U5, fiches rangées hors Git.

## 3. Environnement

- Instance isolée sur un poste de test (jamais l'installation du propriétaire), espaces **synthétiques** préparés
  par les scripts de recette (`setup_m06_l09_bis.py`, espaces de recette L06-L10). Aucune donnée réelle.
- Compte créé pour la séance avec le rôle du profil (administrateur, analyste ou lecteur), supprimé après.
- Navigateur au choix du participant ; ordinateur, et téléphone pour un parcours au moins (P-20).

## 4. Déroulé (45 minutes)

1. Accueil, consentement, rappel : « on teste l'outil, pas vous » (5 min).
2. Tâches, dans cet ordre, sans aide ; penser à voix haute (30 min).
3. Questionnaire et entretien court (10 min).

## 5. Tâches (fiches par persona)

| Tâche | Parcours | Profils | Consigne lue au participant | Réussite (définie avant la séance) |
|---|---|---|---|---|
| T1 | P-01 | tous | « Vous arrivez le matin. Dites-moi comment se présente la semaine. » | cite la période, la tendance et une priorité affichées, sans erreur d'unité |
| T2 | P-06 | A, B, E | « Combien pensez-vous vendre du produit X la semaine prochaine, et avec quelle confiance ? » | lit la valeur de la fiche et dit si une fourchette existe ; ne confond pas prévision et commande |
| T3 | P-08 | B, E | « Regardez seulement la famille Y dans le magasin Z. » | filtre appliqué (magasin + famille), perçoit le nombre de séries retenues |
| T4 | P-11 | A, C | « Traitez les trois premières priorités de stock. » | ouvre chaque fiche, comprend le motif et qu'Horizon ne passe aucune commande |
| T5 | P-15 | C | « Pourquoi ce produit n'a-t-il pas de quantité proposée ? » | explique le niveau C avec le motif affiché |
| T6 | P-09 | B (lecteur) | « Préparez un fichier pour une réunion. » | comprend que l'export est réservé ; aucune erreur brute |
| T7 | P-03 | E | « Ajoutez ce référentiel produits. » (fichier synthétique fourni) | aperçu lu, publication confirmée, version visible |
| T8 | P-20 | A | Sur téléphone : T1 | même résultat qu'à l'ordinateur |

## 6. Grille d'observation (une ligne par tâche)

| Mesure | Définition |
|---|---|
| Réussite | oui / partielle / non, selon le critère du §5 |
| Temps | de la fin de la consigne à la réponse (chronomètre humain) |
| Pages | nombre de pages distinctes visitées |
| Retours arrière | nombre |
| Erreurs | action qui n'aide pas la tâche (clic, filtre, page) |
| Impasse | le participant abandonne ou demande de l'aide |
| Citations | mots du participant, verbatim, anonymisés |
| Gravité | P0 bloque, P1 induit en erreur, P2 ralentit, P3 gêne |

Questionnaire : SUS (10 items, échelle 1-5) et trois questions ouvertes : ce qui était clair, ce qui a surpris, ce
qui manque.

## 7. Analyse et publication

- Un défaut observé chez au moins deux participants, ou une erreur d'interprétation d'un chiffre chez un seul,
  entre au registre (`REGISTRE_DEFAUTS_UX.md`) avec la tâche et la gravité.
- Résultats publiés comme **observés sur N personnes**, jamais extrapolés ; un SUS n'est publié qu'avec son
  effectif.
- Le protocole n'est pas modifié après la première séance ; un écart est consigné comme tel.

## 8. État

Préparé le 01/01/2027. **Non exécuté** : aucune personne contactée (consigne du propriétaire). Résultats humains :
non vérifiés.

Relu en M06-L10-BIS (01/01/2027) : inchangé, toujours **non exécuté**. Un environnement de séance plus réaliste est
disponible : scénario commercial synthétique (`tests/e2e/scenario_commercial_m06.py`, `DEMONSTRATION_AUTONOME.md`).

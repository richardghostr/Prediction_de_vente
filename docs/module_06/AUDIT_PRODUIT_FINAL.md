# Audit produit final M06-L10 — 01/01/2027

SHA candidat : `46ed504` (premier candidat `3faa04a`, remplacé après la recette globale qui a révélé UX-110 à
UX-112 ; branche `feature/m06-l10`, PR brouillon #35 → `feature/module-06-ux-ui`). Tests passés ne
valent pas jugement : chaque page a été relue sur capture réelle (galerie `revue_finale/`, 128 captures).

## 1. Matrice des fonctionnalités (L10-A)

Colonnes : **prévue** (plan M06 ou mission) · **implémentée** · **accessible** (atteignable depuis la navigation, pour le
bon rôle) · **testée** (test automatique) · **démontrée** (recette ou parcours sur données synthétiques) · **mesurée**
(performance) · état final. « NV » = non vérifié ; « indisponible » = absente, déclarée comme telle dans l'interface.

| Univers | Fonctionnalité | Prévue | Impl. | Accessible | Testée | Démontrée | Mesurée | État |
|---|---|---|---|---|---|---|---|---|
| Accès | Connexion, session, expiration, thème | oui | oui | oui | oui | L03 session, L10 J3 | — | conforme |
| Accès | Mot de passe oublié en libre-service | non (PASSWORD-RESET) | non | — | — | — | — | **indisponible**, dit à l'écran |
| Piloter | Synthèse (prévisions, priorités, stocks, qualité) | oui | oui | oui | oui | L01-L03, personas DG | page prête | conforme |
| Piloter | Analyses des ventes (périodes, magasin, produit) | oui | oui | oui | oui | L06 | UX-59 décomposé | conforme, UX-59 en réserve |
| Piloter | Analyses par classification | oui | oui | oui | oui | L09-BIS, capture 10 | oui | conforme |
| Piloter | Vues d'analyse personnelles | oui | oui | oui (tous rôles) | oui | L06 | — | conforme ; partage **indisponible** |
| Prévoir | Prévisions, horizons, export | oui | oui | oui | oui | L07 | page prête | conforme |
| Prévoir | Filtres par classification (L10-F) | oui | oui | oui | oui | L10 F1-F5, personas analyste | 50 000 réf. | conforme |
| Prévoir | Fiche prévisionnelle, fourchette publiée ou motif | oui | oui | oui | oui | L07, personas magasin | — | conforme |
| Prévoir | Événements à venir | oui | oui | oui | oui | L07 | page prête | conforme |
| Prévoir | Fiabilité, explication | oui | oui | oui | oui | L07 | page prête | conforme |
| Prévoir | Préparer les prévisions (autorisation, file) | oui | oui | analyste / admin | oui | L03 UX-28, L07 | — | conforme |
| Approvisionner | Situation des stocks, niveaux A/B/C | oui | oui | oui | oui | L05 | page prête | conforme |
| Approvisionner | Produits à suivre (file, filtres, J/K) | oui | oui | oui | oui | L05, L10 F5, personas appro | page prête (UX-104 corrigé) | conforme |
| Approvisionner | Filtres par classification de la file | oui | oui | oui | oui | L10 F5 | 50 000 réf. | conforme |
| Approvisionner | Situation des stocks filtrée par classification | oui (si agrégats le permettent) | **non** | — | — | — | — | **non livré** : agrégats calculés par le moteur M05 (hors périmètre) |
| Approvisionner | Fiche, projection, simulateur, décision, suivi | oui | oui | oui (décision : analyste / admin) | oui | L05 | — | conforme |
| Approvisionner | Fournisseurs | oui | oui | oui | oui | L05 | — | conforme |
| Données | Centre de données, import guidé, qualité, historique | oui | oui | oui | oui | L08, personas données | — | conforme |
| Données | Référentiel produits (liste, fiche, import, versions) | oui | oui | oui | oui | L09-BIS | UX-92 | conforme |
| Données | Import du référentiel à 50 000 références (états honnêtes) | oui | oui | analyste / admin | oui | L10 H1-H2 | repris L09-BIS | conforme (UX-106 corrigé) |
| Données | Compléter un fichier | oui | oui | oui | oui | L08 | — | conforme |
| Compte | Profil, préférences, mot de passe, droits par rôle | oui | oui | oui | oui | L09 | — | conforme ; modification du nom **indisponible** |
| Administration | Organisation, membres, invitations, révocation, espaces, calendriers, activité | oui | oui | admin | oui | L09, L09-SEC, personas admin | page prête | conforme |
| Administration | Sessions par appareil, renommage d'espace | non | non | — | — | — | — | **indisponibles** (`DECISION_CAPACITES_ABSENTES_L09.md`) |
| Transverse | Simple / expert, clair / sombre, mobile, raccourcis | oui | oui | oui | oui | audits a11y | — | conforme |
| Transverse | Lecteur d'écran réel | oui (V-A11Y-02) | — | — | — | — | — | **non vérifié** (procédure prête) |

## 2. Revue des pages (L10-B)

Questions posées à chaque page (liste reconstituée pour L10 ; l'énoncé d'origine n'était plus disponible au moment de la
rédaction) :
1. À quoi sert la page, en une phrase ? 2. Pour quel rôle ? 3. Quelle décision aide-t-elle à prendre ?
4. Période, périmètre et date de référence sont-ils visibles ? 5. Un inconnu est-il distingué d'un zéro ?
6. Les unités sont-elles séparées ? 7. L'action suivante est-elle claire ? 8. Les droits sont-ils respectés à l'écran ?
9. États vides, erreurs et attentes sont-ils rédigés ? 10. Mobile et zoom ? 11. Clavier et lecteurs d'écran ?
12. Temps d'affichage ?

| Page | Constats | Suite |
|---|---|---|
| Connexion | claire ; oubli du mot de passe expliqué sans fausse promesse | — |
| Synthèse | contexte complet ; unités séparées ; priorités sourcées | — |
| Prévisions | sous filtre, l'erreur mesurée reste celle de toutes les séries (dit) ; précision 79,8 / 79,75 | UX-109 (P3) |
| Prévisions vides (lecteur) | proposait « Importer les données » | **UX-107 corrigé** |
| Prévisions sans référentiel | barre de filtres disparue sans explication | **UX-108 corrigé** |
| Fiabilité (lecteur) | proposait « Importer » et « Préparer les prévisions » | **UX-107 corrigé** |
| Analyses | carte « Chiffre d'affaires » : explication tronquée | UX-109 (P3) |
| Analyses sans classification (lecteur) | proposait « Importer le référentiel produits » | **UX-107 corrigé** |
| Produits à suivre | 479 ms à 50 000 références | **UX-104 corrigé** ; listes tronquées à 390 px (UX-109) |
| Fiche de stock | niveau A explicitement « pas une garantie » ; recommandation périmée signalée | — |
| Vos données › Historique / Calendrier | erreur de lecture en gris, non annoncée | **UX-105 corrigé** |
| Vos données › Historique (imports, lots) | lecture en échec présentée comme « Aucune session » / « Aucun lot » | **UX-112 corrigé** |
| Fiabilité des modèles | lecture des performances en échec présentée comme « Pas encore de prévisions » | **UX-112 corrigé** |
| Analyses › synthèse | mention « sans cause établie » perdue en L07 (contrat §13) | **UX-110 corrigé** |
| Toutes les pages, clavier | la première tabulation sautait « Aller au contenu » (régression de UX-74) | **UX-111 corrigé** |
| Import du référentiel | « Envoi : 100 % » pendant la lecture serveur ; double envoi possible | **UX-106 corrigé** |
| Membres | dernier administrateur protégé et expliqué ; aucune adresse réelle | — |
| Toutes les vues | vue chargée tard écrivant sur la page affichée (P1) | **UX-99 corrigé** |

Aucun défaut n'a été fermé en retirant une fonctionnalité.

## 3. Esthétique (L10-C)

Identité conservée (symbole, Inter locale, barre latérale sombre, vert pétrole, couleurs sémantiques, thèmes). Aucun
décor ajouté. Doublons CSS fusionnés (six sélecteurs), durée de la zone de dépôt ramenée au jeton de mouvement ;
`prefers-reduced-motion` respecté. Détail : `DESIGN_SYSTEM.md` §8.

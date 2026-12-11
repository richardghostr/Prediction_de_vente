# Utiliser l'application avec les données d'une entreprise

Le principe : **chaque entreprise est son propre jeu d'entraînement.** Aucun modèle n'est
transféré d'une entreprise à l'autre. Un modèle appris sur d'autres produits ne connaît ni les
articles, ni les niveaux de vente, ni les prix de l'entreprise : ses prévisions auraient l'air
plausibles mais ne vaudraient rien. Ce qui est livré, c'est le **pipeline**, rejoué sur l'historique
de chaque entreprise :

```
dépôt du fichier → correspondance des colonnes → normalisation → audit qualité → quarantaine
(validée par l'utilisateur) → découpage chronologique automatique → 6 modèles comparés →
sélection → test unique → modèle de production → prévisions sur SES produits
```

## Pas à pas (application)

```bash
uvicorn src.serve.api:app --port 8000      # puis http://localhost:8000
```

1. Sélecteur d'espace (en haut de la barre latérale) → **Nouvel espace entreprise** → nom.
2. **Données** → assistant en 4 étapes :
   1. déposez le CSV (glisser-déposer, progression affichée) ;
   2. vérifiez la correspondance des colonnes (pré-remplie, aperçu surligné) ;
   3. choisissez le sens des jours absents et le calendrier des fériés ;
   4. relisez le résultat (séries suspectes, inactives, périodes non enregistrées).
3. **Données** → santé : confirmez ou corrigez la quarantaine, écartez ou non les périodes non
   enregistrées.
4. **Lancer l'entraînement** : la tâche tourne en arrière-plan. Les étapes s'affichent en direct
   dans **Modèles** et dans la barre latérale, et une notification signale la fin.
5. **Modèles** : comparaison des méthodes, justification du choix, erreur mesurée au test.
6. **Tableau de bord** et **Prévisions** :
   1. lisez la semaine à venir (fourchette 80 %, alertes, variations) ;
   2. ouvrez une série pour planifier prix et promotions et simuler un scénario ;
   3. exportez le CSV.

Pour intégrer de nouvelles ventes, réimportez l'historique complet puis relancez l'entraînement.

## Format attendu

Un CSV **quotidien** (séparateur détecté automatiquement). Les noms de colonnes sont libres : la
correspondance est proposée, puis confirmée par l'utilisateur.

| Champ | Obligatoire | Remarques |
|---|---|---|
| Date | oui | `AAAA-MM-JJ` ou `JJ/MM/AAAA` |
| Produit (article, famille, SKU…) | oui | |
| Quantité vendue | oui | décimales acceptées (`2,5` ou `2.5`) ; retours négatifs acceptés |
| Magasin | non | absent : un magasin unique est supposé |
| Prix unitaire | non | sert à la prévision et au calcul du chiffre d'affaires |
| Promotion | non | 0/1, oui/non, vrai/faux, ou une intensité (nombre d'articles en promo…) |
| Stock de fin de journée | non | **recommandé** : voir « Ruptures » |

## Ce que fait l'import, et pourquoi

| Situation | Traitement | Raison |
|---|---|---|
| Plusieurs lignes pour un même jour et un même produit (tickets) | quantités additionnées, prix moyen pondéré par les quantités | une prévision par produit et par jour |
| Total du jour négatif (retours > ventes) | quantité inconnue | la demande du jour est inconnaissable |
| Jour absent du fichier | **au choix de l'utilisateur** : « aucune vente » (export des seules ventes, cas le plus courant) ou « inconnu » | se tromper de sens fausse tout : des zéros ignorés gonflent la prévision |
| Prix nul ou négatif | prix inconnu | |
| Données hebdomadaires ou mensuelles | refusées | le pipeline est quotidien |
| Historique < 20 semaines | refusé | impossible d'entraîner, valider et tester honnêtement |

Chaque traitement est **compté** et affiché après l'import. Le fichier déposé est conservé tel quel
dans `workspaces/<espace>/upload/`.

### Ruptures de stock

Un jour où le rayon est vide (stock de fin de journée ≤ 0), la vente observée n'est qu'une **borne
basse** de la demande. Si on l'utilisait telle quelle, le modèle apprendrait à sous-prévoir, et la
sous-prévision provoquerait de nouvelles ruptures. Ces jours sont donc **exclus de l'apprentissage et
des métriques**. Sans colonne de stock, ce n'est pas possible : c'est une source de biais connue.

## Découpage automatique selon l'historique

Le test est toujours constitué des **dernières** semaines, la validation des semaines qui précèdent,
l'entraînement de tout le reste. Il n'y a jamais de mélange temporel.

| Historique | Profil | Validation | Test | Ajustements |
|---|---|---|---|---|
| ≥ 2 ans | long | 91 jours | 91 jours | aucun |
| 1 à 2 ans | moyen | 56 jours | 56 jours | aucun |
| 20 semaines à 1 an | court | 28 jours | 28 jours | variables d'historique raccourcies (lags 7 et 14, fenêtre 7) |

Avec moins d'un an d'historique, aucune saisonnalité annuelle ne peut être apprise (Noël, été…).
Le rapport le rend visible : erreur par mois, biais.

## Combien de données faut-il ?

- **Durée** : 2 à 3 ans, pour voir plusieurs fois chaque saison et chaque fête. Un an suffit pour le
  rythme de la semaine et l'effet des promotions.
- **Nombre de produits** : les modèles qui apprennent sur tous les produits à la fois (LightGBM,
  XGBoost) gagnent à partir de quelques dizaines de séries. Avec peu de séries, l'ETS ou les
  références simples l'emportent souvent, et la sélection automatique le fait seule.
- **Stock, prix, promotions** : le stock évite le biais des ruptures ; le prix et les promotions
  permettent de simuler un plan commercial.

## Où sont les données

```
workspaces/<espace>/
  workspace.json   upload/   data/original/   data/sources/   quality.json
  pipeline.yaml    runs/     reports/         jobs/
```

`workspaces/` n'est **jamais versionné** (données clients). En Docker, il est monté depuis l'hôte.
L'emplacement peut être changé par la variable `WORKSPACES_DIR`.

## Limites actuelles (version locale)

- **Pas de comptes utilisateurs ni de droits** : tout utilisateur de l'application voit tous les
  espaces. C'est indispensable avant une mise en ligne.
- **L'API `/predict` ne sert que l'espace Démo** ; les espaces entreprise passent par `/api/spaces/<espace>/...`.
- **Fourchette 80 % empirique** (erreurs observées au test) : indicative au-delà de l'horizon évalué,
  et non recalibrée dans le temps. Pas encore de suivi « prévu / réel » après coup.
- **Calendrier** : fériés français, ou aucun. Les autres pays (par exemple l'Équateur pour Favorita)
  et les événements propres au client (soldes, fête locale) ne sont pas encore pris en charge.
- **Le classement des modèles peut dépendre des dates exactes du test.** Exemple : décaler le test
  d'un jour sur les données de démonstration fait passer l'ETS de 13,6 % à 16,2 % de WAPE. Un seul
  trimestre de test reste une mesure fragile ; plusieurs périodes de test seraient plus robustes.

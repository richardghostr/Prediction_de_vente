# Schéma d'identité v2 — migration, reprise et restauration (M06-L09-SEC, 01/01/2027)

> **Mise à jour du 02/01/2027.** Le propriétaire a ensuite autorisé l'intégration. Son installation a été migrée de v1 à v2 le
> 02/01/2027, après une sauvegarde à froid vérifiée : une table vide ajoutée, nombre de comptes, d'organisations, de rôles
> et d'invitations identique, intégrité « ok ». Le texte ci-dessous garde son état du 01/01/2027.

Accepté par le propriétaire pour le développement et les tests synthétiques (01/01/2027). **Aucune migration de
l'installation personnelle n'a été faite ni n'est autorisée.**

## 1. Contenu

v2 ajoute une seule table, `invitation_revocations(token_hash PK → invitations, revoked_at, revoked_by → users)`,
et passe `PRAGMA user_version` de 1 à 2. Aucune table, colonne, contrainte ni ligne existante n'est modifiée.

## 2. Vérification du point de départ

Sonde ponctuelle (01/01/2027) : une base créée par le code d'identité au SHA `7ed6d66` (v1) et une base créée par
le code actuel dont on retire `invitation_revocations` ont **le même schéma** (`sqlite_master` identique, 25 objets :
tables, index, index automatiques) et les versions 1 et 2. Les tests partent donc d'une v1 exacte.

## 3. Mécanisme

`initialize_database()` (premier accès de chaque processus) : `PRAGMA journal_mode=WAL`, `synchronous=FULL`, refus si
la version de la base est **supérieure** à celle de l'application, puis une transaction `BEGIN IMMEDIATE` qui crée
les objets manquants (`CREATE … IF NOT EXISTS`) et écrit la version, validée en une fois. SQLite rend la création de
tables transactionnelle : une interruption avant la validation laisse la base en v1 intacte.

## 4. Vérifications (tests `tests/unit/test_m06_l09_sec_schema_v2.py`, copies synthétiques dans un dossier temporaire)

| Cas | Résultat vérifié |
|---|---|
| Installation neuve | version 2, toutes les tables, `integrity_check` = ok, `foreign_key_check` vide |
| Migration v1 → v2 d'une base peuplée (plateforme, 2 organisations, membres, invitations en attente / acceptée / expirée, session, rattachement, audit) | empreinte du contenu des 10 tables v1 **identique** ; invitation en attente acceptable, autre révocable, expirée refusée |
| Redémarrage après migration (×3) | version et contenu inchangés (révocations comprises) |
| Nouvelle tentative (version revenue à 1, table présente) | migration rejouée sans perte ; la révocation reste effective |
| Interruption pendant la migration (échec simulé à l'écriture de la version) | exception remontée, **base restée v1**, aucune table partielle, contenu et intégrité intacts ; le démarrage suivant migre normalement |
| Intégrité | `integrity_check` = ok et aucune violation de clé étrangère après chaque étape |
| Restauration d'une sauvegarde v1 (copie par l'API de sauvegarde SQLite, processus arrêté) | base restaurée migrée au démarrage, intègre ; conséquences ci-dessous constatées |
| Application antérieure (v1) face à une base v2 | refus explicite « schema is newer », base inchangée |

Non testé : coupure électrique réelle pendant la validation (couvert par la journalisation WAL et `synchronous=FULL`
de SQLite, non reproduit ici).

## 5. Conséquences d'une restauration ancienne

Restaurer une sauvegarde (v1 ou v2) ramène **toute** la base d'identité à l'instant de la sauvegarde :

- les **révocations** postérieures sont perdues : un lien d'invitation révoqué depuis redevient utilisable s'il n'a
  pas expiré (constaté par le test) ; à faire après restauration : revoir la liste « En attente » et révoquer de
  nouveau, ou attendre l'échéance (72 h) ;
- les **changements de rôle et retraits d'accès** postérieurs sont perdus : une personne retirée depuis retrouve son
  accès (constaté pour un rôle) ; à faire : rejouer ces décisions à partir du journal d'activité exporté ou noté ;
- les **comptes créés** par acceptation depuis la sauvegarde disparaissent (les personnes devront être réinvitées) ;
- les **mots de passe changés** depuis reviennent à leur valeur antérieure, et les **sessions** sont celles de la
  sauvegarde : une session fermée depuis (déconnexion, changement de mot de passe, retrait) redevient valable jusqu'à
  son échéance ; à faire : après restauration, fermer toutes les sessions (procédure à écrire avant toute
  production) ;
- le **journal d'audit** postérieur est perdu avec le reste : conserver une copie de la base courante avant toute
  restauration (procédure `PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md` de M05 : sauvegarde à froid, processus
  arrêtés) ;
- les **rattachements d'espaces** postérieurs sont perdus : un espace créé depuis reste sur disque sans organisation
  (invisible) et doit être rattaché par l'administrateur de plateforme.

Revenir à une **application** v1 exige de restaurer une base v1 (une v2 est refusée) : c'est le retour arrière
documenté, avec les pertes ci-dessus.

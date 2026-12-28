# M05-L11 — Rapport de clôture de la validation finale (28/12/2026)

**Verdict : NON CONCLUANTE — INCIDENT TECHNIQUE DU RUNNER, AUCUNE OBSERVATION SCIENTIFIQUE.**

Campagne close définitivement par décision du propriétaire (28/12/2026). Aucun résultat scientifique n'est revendiqué.
Les graines 95001-95010 sont **consommées** et ne seront jamais réutilisées. Successeur : M05-L11-BIS (nouvelles
graines, protocole distinct ; voir `PROTOCOLE_L11_BIS.md`).

## 1. Intégrité

| Élément | Valeur |
|---|---|
| Protocole | `PROTOCOLE_L11.md`, gelé au SHA `8c7c6f25e812297d542062d12dc7d0a9cf94a73a` |
| CI du gel | run 52219724227, `CI`, succès (test, 4 jobs Windows, GitGuardian), vérifiée par l'API au moment de l'ouverture |
| Autorisation | datée du 2026-12-28, nommant ce SHA (texte intégral dans le sceau) |
| Campagne | `eb0f5e8394b44bc8acbce15cc3c1e375` |
| Ouverture | 2026-12-28T05:11:39 (heure locale) ; sceau et marqueur hors dépôt créés avant la première unité |
| Fin d'exécution | 2026-12-28T05:12:03 (code 1) |
| Analyse officielle | 2026-12-28T05:22:48, commande `analyse` du runner au SHA gelé, état `non_concluant` |
| Ressources à l'ouverture | RAM libre 3,07 Gio ; disque 93,87 Gio |
| Unités prévues | 70 (60 P-SIMPLIFIÉ, 10 P-RÉEL), plan scellé dans `ouverture.json` |
| Unités terminées | **0** |
| Unités refusées (incident) | **70** |
| Unités manquantes hors incident | 0 |
| Observations scientifiques disponibles | **0** |
| Rejeu, modification du moteur, de seuil ou de code | aucun |

Artefacts conservés tels quels dans `benchmark/l11/` : `ouverture.json` (SHA-256 `017e8f9c…11f0e1`),
`journal.jsonl` (`188ad217…e08d4`), `analyse.json` (analyse officielle). Le marqueur hors dépôt
`%LOCALAPPDATA%\Horizon-QA\m05_l11_campagne.json` est conservé localement (non versionné). Contrôle avant
publication : ni secret ni chemin local dans les fichiers versionnés ; seule donnée personnelle, le nom du
propriétaire dans le texte de l'autorisation qu'il a rédigé pour être enregistré.

## 2. Verdicts publiés

| Population | Verdict |
|---|---|
| Supermarché | Non concluant — aucune observation scientifique disponible en raison d'un incident technique d'exécution. |
| E-commerce | Non concluant — aucune observation scientifique disponible en raison d'un incident technique d'exécution. |
| Réseau | Non concluant — aucune observation scientifique disponible en raison d'un incident technique d'exécution. |
| Fournisseur variable | Non concluant — aucune observation scientifique disponible en raison d'un incident technique d'exécution. |
| Périssables | Non concluant — aucune observation scientifique disponible en raison d'un incident technique d'exécution. |
| Pièces intermittentes | Non concluant — aucune observation scientifique disponible en raison d'un incident technique d'exécution. |
| Transfert M04 → M05 (P-RÉEL) | Non concluant — aucune observation scientifique disponible en raison d'un incident technique d'exécution. |

Lecture de `analyse.json` : le champ mécanique `recommandation.no_go` liste les entreprises **non confirmées**, ici
faute de toute observation ; il ne constitue ni un échec statistique, ni un échec commercial, ni un résultat
défavorable du modèle. Aucune observation absente n'est lue comme une satisfaction nulle, un coût nul ou une
rupture. Aucune recommandation globale ; aucune qualification, même limitée.

## 3. Cause technique (STK-25, bloquant pour l'exécution scientifique)

Contrôle fautif : `tests/validation/runner_m05_l11.py` au SHA gelé, `authorize_unit`, ligne 408
(`if holder != ppid`), alimenté ligne 844 par `os.getppid()` ; le contrôleur lance chaque unité ligne 474 avec
`sys.executable`. Le contrôle supposait que le parent direct d'une unité est le processus qui détient le verrou.

Sous Windows, `sys.executable` d'un venv est un **lanceur** (`venv\Scripts\python.exe`) qui démarre lui-même
l'interpréteur réel. Le parent direct de l'unité est donc le lanceur, jamais le runner. Preuve (venv existant,
sans graine, 28/12/2026) :

| Processus | PID | Exécutable |
|---|---|---|
| runner (détenteur du verrou) | 16604 | `venv\Scripts\python.exe` → interpréteur réel `Python314\python.exe` |
| parent direct de l'unité (`os.getppid()`) | 22512 | `venv\Scripts\python.exe` (lanceur), dont le parent est 16604 |
| unité | 18052 | — |

Le refus intervient dans le sous-processus **avant tout import du générateur** (`child` n'est jamais appelé) :
aucune donnée finale n'a été générée ni lue. Les tests du précontrôle utilisaient des doublures et la CI ne lançait
pas de véritable sous-processus d'unité : le défaut n'était pas observable avant l'ouverture.

Pourquoi aucune reprise : le protocole interdit de relancer une unité en incident et toute reprise avec un code
modifié ; une reprise au SHA gelé reproduirait le même refus. Le runner gelé n'est pas modifié.

## 4. État des graines

95001-95010 : **consommées** (sceau créé), jamais observées, jamais réutilisées (décision du propriétaire,
28/12/2026). 91001-91005, 33201 (M04), 52001-52020, 50599, 50586 : inchangées (consommées ou interdites).

## 5. Ce que cette campagne ne permet pas d'affirmer

Rien sur la validation du simulateur, la validation scientifique par entreprise, le transfert M04 → M05,
l'aptitude commerciale ou l'exposition publique. Seule conclusion : l'orchestrateur L11 n'était pas exécutable sous
Windows avec un venv. Correction, recette technique réelle et nouvelle campagne : M05-L11-BIS.

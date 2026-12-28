# Procédure de validation M05-L11-TRANSFERT — pas à pas

Référence : `PROTOCOLE_L11_TRANSFERT.md` (périmètre, règles, orchestration, correction de STK-26),
`tests/validation/runner_m05_l11_transfert.py` (exécution). Cette procédure n'autorise rien : le gel et l'ouverture
sont deux décisions distinctes du propriétaire. L11 et L11-BIS sont closes et ne sont jamais rouvertes.

## A. Gel (décision 1 du propriétaire)

1. Relire `PROTOCOLE_L11_TRANSFERT.md` (§2 graines et indépendance, §4 règles, §5.1 correction de STK-26).
2. Commit dédié : remplacer la seule ligne de statut par la mention de gel (« Statut : » + « gelé » en gras, voir
   `runner_m05_l11_transfert.FROZEN_MARK`), sans autre changement.
3. Pousser ; attendre la CI verte sur ce SHA (6 contrôles, dont les étapes Windows « Runner L11-TRANSFERT » en
   natif et depuis le venv) ; noter le SHA complet et l'identifiant du run.
4. Aucun commit entre le gel et l'ouverture : le runner exige que le code exécuté soit exactement le SHA de gel.

## B. Contrôles préalables (sur le SHA gelé, arbre propre)

```powershell
$PY = "$env:LOCALAPPDATA\Horizon\venv\Scripts\python.exe"
git status --porcelain --untracked-files=no          # doit être vide
& $PY -X utf8 -m pytest -o addopts="" -q tests/module05/test_m05_l11_transfert_runner.py   # ≈ 2 min, vrais processus
(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB                         # ≥ 2 Gio libres
```

Optionnel : répétition sur la chaîne réelle dans un dossier QA possédé hors dépôt
(`runner_m05_l11_transfert.py repetition --out <dossier> --graines 1 --charge chaine`, ≈ 50 s). Aucun calcul lourd
en parallèle ; l'instance du propriétaire (port 8000) n'est pas touchée.

## C. Ouverture (décision 2 du propriétaire, autorisation datée nommant L11-TRANSFERT et le SHA)

```powershell
$env:HORIZON_M05_L11_TRANSFERT_AUTORISE = "1"
try {
  & $PY -X utf8 tests/validation/runner_m05_l11_transfert.py ouverture `
      --autorisation "AAAA-MM-JJ <nom> : ouverture unique L11-TRANSFERT M05 au SHA <sha complet>" `
      --sha-gel <sha complet> --ci-run <identifiant du run CI>
  & $PY -X utf8 tests/validation/runner_m05_l11_transfert.py analyse
} finally { Remove-Item Env:HORIZON_M05_L11_TRANSFERT_AUTORISE -ErrorAction SilentlyContinue }
```

- Durée attendue ≈ 36 à 40 min (10 unités séquentielles de ≈ 215 s). Dès la création du sceau
  `benchmark/l11_transfert/ouverture.json` et du marqueur `%LOCALAPPDATA%\Horizon-QA\m05_l11_transfert_campagne.json`,
  97001-97010 sont **consommées**. Ne jamais effacer sceau, marqueur, verrou, journal ni zone `_en_cours/`.
- Surveillance : une unité dure ≈ 215 s ; au-delà de ≈ 10 min sans nouvel événement `unite` dans `journal.jsonl`,
  relever l'état (processus, dernière ligne du journal) **sans rien arrêter** et en référer au propriétaire.
- Arrêt systémique (refus d'autorisation d'une unité prévue) : la campagne s'arrête au premier refus, close
  `non_concluant`, jamais reprise ; publier tel quel.
- Interruption (coupure, RAM, disque) : relancer `ouverture` avec `--reprise` (même SHA, même configuration) ; seules
  les unités sans résultat ni incident sont exécutées. `analyse` pendant une interruption n'écrit que
  `analyse_provisoire.json`.
- Incident d'unité : jamais relancé ; une unité absente rend le transfert « non concluant », jamais un succès.

## D. Publication

1. Commit des résultats (`benchmark/l11_transfert/` : sceau, journal, unités, `analyse.json`) et de
   `RAPPORT_L11_TRANSFERT.md`, publiés tels quels, séparément de P-SIMPLIFIÉ de L11-BIS.
2. Mettre à jour la PR brouillon ; aucune fusion sans demande explicite.

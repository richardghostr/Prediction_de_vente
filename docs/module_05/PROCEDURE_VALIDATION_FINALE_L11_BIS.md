# Procédure de validation finale M05-L11-BIS — pas à pas

Référence : `PROTOCOLE_L11_BIS.md` (règles, orchestration), `tests/validation/runner_m05_l11_bis.py` (exécution).
Cette procédure n'autorise rien : le gel et l'ouverture sont deux décisions distinctes du propriétaire. L11 est close
(`RAPPORT_L11.md`) et n'est jamais rouverte.

## A. Gel (décision 1 du propriétaire)

1. Relire `PROTOCOLE_L11_BIS.md` (§4 règles, §5 orchestration et arrêt systémique, §10 invariance).
2. Commit dédié : remplacer la seule ligne de statut par la mention de gel (« Statut : » + « gelé » en gras, voir
   `runner_m05_l11_bis.FROZEN_MARK`), sans autre changement.
3. Pousser ; attendre la CI verte sur ce SHA ; noter le SHA complet et l'identifiant du run.
4. Aucun commit entre le gel et l'ouverture : le runner exige que le code exécuté soit exactement le SHA de gel.

## B. Contrôles préalables (sur le SHA gelé, arbre propre)

```powershell
$PY = "$env:LOCALAPPDATA\Horizon\venv\Scripts\python.exe"
git status --porcelain --untracked-files=no          # doit être vide
& $PY -X utf8 -m pytest -o addopts="" -q tests/module05/test_m05_l11_bis_runner.py   # vrais sous-processus
(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB                # ≥ 2 Gio libres
```

Optionnel : nouvelle répétition dans un dossier QA possédé hors dépôt
(`runner_m05_l11_bis.py repetition --out <dossier> --graines 10`, ≈ 25 s). Aucun calcul lourd en parallèle ;
l'instance du propriétaire (port 8000) n'est pas touchée.

## C. Ouverture (décision 2 du propriétaire, autorisation datée nommant L11-BIS et le SHA)

```powershell
$env:HORIZON_M05_L11_BIS_AUTORISE = "1"
try {
  & $PY -X utf8 tests/validation/runner_m05_l11_bis.py ouverture `
      --autorisation "AAAA-MM-JJ <nom> : ouverture unique L11-BIS M05 au SHA <sha complet>" `
      --sha-gel <sha complet> --ci-run <identifiant du run CI>
  & $PY -X utf8 tests/validation/runner_m05_l11_bis.py analyse
} finally { Remove-Item Env:HORIZON_M05_L11_BIS_AUTORISE -ErrorAction SilentlyContinue }
```

- Durée attendue ≈ 1 h 15 à 2 h, séquentielle. Dès la création du sceau `benchmark/l11_bis/ouverture.json` et du
  marqueur `%LOCALAPPDATA%\Horizon-QA\m05_l11_bis_campagne.json`, 96001-96010 sont **consommées**. Ne jamais
  effacer sceau, marqueur, verrou, journal ni zone `_en_cours/`.
- Arrêt systémique (refus d'autorisation d'une unité prévue) : la campagne s'arrête au premier refus, close
  `non_concluant`, jamais reprise ; publier tel quel.
- Interruption (coupure, RAM, disque) : relancer `ouverture` avec `--reprise` (même SHA, même configuration) ; seules
  les unités sans résultat ni incident sont exécutées. `analyse` pendant une interruption n'écrit que
  `analyse_provisoire.json`.
- Incident d'unité : jamais relancé ; l'entreprise concernée devient « non concluant », les autres continuent.

## D. Publication

1. Commit des résultats (`benchmark/l11_bis/` : sceau, journal, unités, `analyse.json`) et de `RAPPORT_L11_BIS.md`.
2. Mettre à jour la PR brouillon ; aucune fusion sans demande explicite.

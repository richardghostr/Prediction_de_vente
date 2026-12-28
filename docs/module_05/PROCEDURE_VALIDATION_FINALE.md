# Procédure de validation finale M05 (L11) — pas à pas

Référence : `PROTOCOLE_L11.md` (règles), `tests/validation/runner_m05_l11.py` (exécution). Cette procédure
n'autorise rien : le gel et l'ouverture sont deux décisions distinctes du propriétaire.

## A. Gel (décision 1 du propriétaire)

1. Relire `PROTOCOLE_L11.md` (§4 règles et ordre, §5 refus, §6 coût).
2. Commit dédié sur la branche du module : remplacer la ligne de statut par la mention exacte de gel
   (« Statut : » + « gelé » en gras, voir `runner_m05_l11.FROZEN_MARK`), sans autre changement.
3. Pousser ; attendre la CI 6/6 verte sur ce SHA (`gh run list --branch feature/module-05-inventory-optimization`).
4. Noter le SHA complet et l'identifiant du run CI.

## B. Contrôles préalables (sur le SHA gelé, arbre propre)

```powershell
$PY = "$env:LOCALAPPDATA\Horizon\venv\Scripts\python.exe"
git status --porcelain --untracked-files=no          # doit être vide
& $PY -X utf8 -m pytest -o addopts="" -q tests/module05/test_m05_l11_runner.py   # scellement et règles
& $PY -X utf8 tests/validation/runner_m05_l11.py essai --out <dossier QA possédé hors dépôt>   # 50586, 30 jours
(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB                # ≥ 2 Gio libres
```

Le runner revérifie lui-même RAM (mesure impossible = refus) et disque (≥ 2 Gio, dépôt et dossiers QA).

Aucun autre calcul lourd en parallèle ; l'instance du propriétaire (port 8000) n'est pas touchée.

## C. Ouverture (décision 2 du propriétaire, autorisation datée)

```powershell
$env:HORIZON_M05_L11_AUTORISE = "1"
& $PY -X utf8 tests/validation/runner_m05_l11.py ouverture `
    --autorisation "AAAA-MM-JJ <nom> : ouverture unique L11 M05 au SHA <sha complet>" `
    --sha-gel <sha complet> --ci-run <identifiant du run CI>
& $PY -X utf8 tests/validation/runner_m05_l11.py analyse
Remove-Item Env:HORIZON_M05_L11_AUTORISE
```

- La CI est lue par l'API GitHub (dépôt, workflow « CI », SHA exact, jobs requis et GitGuardian) : `gh` doit être
  authentifié. Emplacement imposé : `docs/module_05/benchmark/l11/` (aucune option `--out`).
- Durée attendue ≈ 1 h 15 à 2 h, séquentielle. Le sceau `benchmark/l11/ouverture.json` et le marqueur
  `%LOCALAPPDATA%\Horizon-QA\m05_l11_campagne.json` sont créés avant la première unité : à partir de là, les
  graines 95001-95010 sont **consommées**. Ne jamais effacer sceau, marqueur ni verrou.
- Interruption (coupure, RAM, disque) : relancer la même commande avec `--reprise` (même SHA, même configuration) ;
  seules les unités sans résultat ni incident sont exécutées. `analyse` pendant une interruption n'écrit que
  `analyse_provisoire.json` ; `analyse.json` n'est écrit qu'une fois, campagne `termine` ou `non_concluant`.
- Incident, résultat illisible ou incohérent : jamais relancé ; l'entreprise concernée devient « non concluant ».

## D. Publication

1. Commit des résultats (`benchmark/l11/`, sceau, journal, `analyse.json`) et de `RAPPORT_L11.md` : verdict par
   entreprise et par graine, transfert P-RÉEL, incidents, limites ; aucun seuil modifié, aucun rejeu.
2. Mettre à jour `PLAN_VALIDATION.md`, `REGISTRE_RISQUES.md`, la PR brouillon et `CLAUDE.md`.
3. Aucune fusion sans demande explicite.

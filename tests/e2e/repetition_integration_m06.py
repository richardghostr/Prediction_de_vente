"""M06-L11 §12 : répétition de la procédure d'intégration sur une installation SYNTHÉTIQUE jetable.

Copie deux espaces d'un dossier QA et une base d'identité v1 SYNTHÉTIQUE dans un dossier neuf marqué
(`.horizon-owner.json`), puis chronomètre : sauvegarde à froid, vérification, migration v1 → v2, redémarrage,
restauration dans un dossier vide, comparaisons, ancienne version face à la v2 (constante abaissée dans le processus).
Jamais sur une installation réelle : le dossier QA et la base v1 sont passés en arguments et doivent être synthétiques.

    python -X utf8 tests/e2e/repetition_integration_m06.py <dossier QA> <base v1 synthétique> <dossier de sortie neuf>
"""
import json, os, shutil, sqlite3, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
Q, V1, ROOT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
PY = sys.executable
OWNER = {"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}
assert not ROOT.exists(), "répétition déjà faite : dossier présent"
inst, backup, target = ROOT / "installation", ROOT / "sauvegarde-avant-m06", ROOT / "restauration"
(inst / "workspaces").mkdir(parents=True)
(ROOT / ".horizon-owner.json").write_text(json.dumps(OWNER), encoding="utf-8")
for s in ("recette-l10-supermarche-2", "reseau-alimentaire-prix-demonstration"):
    shutil.copytree(Q / "ws" / s, inst / "workspaces" / s)
shutil.copy2(V1, inst / "workspaces" / ".horizon-security.sqlite")
res, t = {}, time.perf_counter


def run(*a, env=None):
    t0 = t()
    p = subprocess.run([PY, "-X", "utf8", *a], cwd=REPO, capture_output=True, text=True, env=env)
    return round(t() - t0, 2), p.returncode, (p.stdout[-600:] + p.stderr[-600:])


def uv(path):
    with sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True) as db:
        return db.execute("PRAGMA user_version").fetchone()[0], \
            {k: db.execute(f"SELECT count(*) FROM {k}").fetchone()[0] for k in ("users", "organizations", "memberships", "invitations")}


res["avant"] = uv(inst / "workspaces" / ".horizon-security.sqlite")
res["sauvegarde"] = run("scripts/maintenance/cold_backup.py", "backup", "--source", str(inst), "--dest", str(backup), "--git-sha", "repetition")
res["verification"] = run("scripts/maintenance/cold_backup.py", "verify", "--backup", str(backup))
env = dict(os.environ, HORIZON_SECURITY_DB=str(inst / "workspaces" / ".horizon-security.sqlite"),
           WORKSPACES_DIR=str(inst / "workspaces"), PYTHONDONTWRITEBYTECODE="1")
res["migration_v2"] = run("-c", "from src.security import auth; auth.initialize_database(); print('ok')", env=env)
res["apres_migration"] = uv(inst / "workspaces" / ".horizon-security.sqlite")
res["redemarrage"] = run("-c", "from src.security import auth; auth.initialize_database(); print('ok')", env=env)
res["restauration"] = run("scripts/maintenance/cold_backup.py", "restore", "--backup", str(backup), "--target", str(target))
res["apres_restauration"] = uv(target / "workspaces" / ".horizon-security.sqlite")
res["comparaison_source_migree"] = run("scripts/maintenance/cold_backup.py", "compare", "--backup", str(backup), "--source", str(inst))
res["comparaison_restauration"] = run("scripts/maintenance/cold_backup.py", "compare", "--backup", str(backup), "--source", str(target))
# ancienne version face à la v2 : le code refuse une base plus récente que lui (simulé en abaissant la constante)
res["ancienne_version_face_v2"] = run("-c", "from src.security import auth; auth.DB_SCHEMA_VERSION = 1\n"
                                      "try:\n auth.initialize_database(); print('ACCEPTE')\nexcept RuntimeError as e: print('REFUS', e)", env=env)
(ROOT / "resultat.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1)[:5000])

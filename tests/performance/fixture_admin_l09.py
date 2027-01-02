"""Fixture de performance M06-L09 : organisations de 10, 100 et 1 000 membres ou espaces (comptes synthétiques).

À exécuter UNIQUEMENT dans l'environnement d'une instance QA isolée (HORIZON_SECURITY_DB et WORKSPACES_DIR d'un
dossier QA marqué `.horizon-owner.json`) ; refuse sinon. Crée un administrateur dédié `perf-l09-admin@example.invalid`
(jamais administrateur de plateforme) et six organisations « Perf L09 — N membres / N espaces ».

Identification des données : noms « Perf L09 … », adresses `perf-l09-…@example.invalid`, espaces vides « Perf L09
espace k ». Pour la vitesse, les membres synthétiques partagent UNE empreinte Argon2id calculée une fois (aucun secret
réel ; ces comptes ne servent qu'à remplir la liste). Aucune donnée commerciale.
    python tests/performance/fixture_admin_l09.py <creds_sortie.json>
"""
from __future__ import annotations

import json
import os
import secrets
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SIZES = (10, 100, 1000)


def _owned(path: str | None) -> bool:
    """Le dossier (ou un parent) porte le marqueur QA Horizon."""
    if not path:
        return False
    p = Path(path).resolve()
    for d in [p, *p.parents]:
        m = d / ".horizon-owner.json"
        if m.exists():
            try:
                return json.loads(m.read_text(encoding="utf-8")).get("owner") == "horizon"
            except (OSError, ValueError):
                return False
    return False


def main(out: Path) -> None:
    if not (_owned(os.environ.get("HORIZON_SECURITY_DB")) and _owned(os.environ.get("WORKSPACES_DIR"))):
        sys.exit("refus : HORIZON_SECURITY_DB et WORKSPACES_DIR doivent désigner un dossier QA marqué")
    from src.security import auth
    from src.workspace.store import create_workspace
    password = secrets.token_urlsafe(24)
    shared = auth.hash_password(secrets.token_urlsafe(24))       # empreinte commune des membres de remplissage
    now = time.time()

    def user(email: str, name: str, digest: str) -> str:
        uid = str(uuid.uuid4())
        with auth.connection(write=True) as db:
            db.execute("INSERT INTO users(id,email,display_name,password_hash,status,created_at,updated_at) "
                       "VALUES(?,?,?,?,?,?,?)", (uid, auth.normalize_email(email), name, digest, "active", now, now))
        return uid

    tag = secrets.token_hex(3)
    admin = user(f"perf-l09-admin-{tag}@example.invalid", "Perf L09 Admin", auth.hash_password(password))
    orgs: dict[str, str] = {}
    t0 = time.perf_counter()
    for n in SIZES:
        org = auth.create_organization(f"Perf L09 — {n} membres")
        auth.add_membership(admin, org, "org_admin")
        roles = ("viewer", "analyst", "org_admin")
        for k in range(n - 1):
            uid = user(f"perf-l09-{tag}-{n}-{k:04d}@example.invalid", f"Membre synthétique {k:04d} Ñ", shared)
            auth.add_membership(uid, org, roles[k % 3] if k % 17 else "viewer")
        orgs[f"membres_{n}"] = org
    t_members = time.perf_counter() - t0
    t0 = time.perf_counter()
    for n in SIZES:
        org = auth.create_organization(f"Perf L09 — {n} espaces")
        auth.add_membership(admin, org, "org_admin")
        for k in range(n):
            ws = create_workspace(f"Perf L09 espace {n}-{k:04d}")
            auth.create_workspace_binding(ws.slug, org, admin)
        orgs[f"espaces_{n}"] = org
    t_spaces = time.perf_counter() - t0
    out.write_text(json.dumps({"p": {"email": f"perf-l09-admin-{tag}@example.invalid", "password": password,
                                     "org": orgs["espaces_10"]}, "orgs": orgs,
                               "preparation_s": {"membres": round(t_members, 1), "espaces": round(t_spaces, 1)}},
                              ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"orgs": list(orgs), "membres_s": round(t_members, 1), "espaces_s": round(t_spaces, 1)}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

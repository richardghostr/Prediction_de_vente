"""Recette complémentaire M06-L11 (§6.1) : isolation des stocks entre deux organisations, par rôle, sur un serveur QA
isolé et des comptes synthétiques. Complète `recette_m05_l09.py` (assertions historiques inchangées) : son scénario J
utilisait un compte à la fois administrateur de A et administrateur de plateforme.

  python tests/e2e/recette_m06_l11_isolation.py prepare CREDS.json OUT_CREDS.json   (environnement du serveur QA)
  python tests/e2e/recette_m06_l11_isolation.py run PORT OUT_CREDS.json OUT.json
  python tests/e2e/recette_m06_l11_isolation.py release PORT CREDS.json OUT_CREDS.json

`prepare` ajoute à la base de sécurité QA (jamais une base réelle) : un administrateur ordinaire de A, un analyste de A
et un administrateur de plateforme sans aucune appartenance. Mots de passe aléatoires, jamais dans le dépôt.
`run` n'écrit rien dans les espaces : les écritures testées sont celles qui doivent être refusées.
`release` rétrograde ensuite l'administrateur ajouté en lecteur, par l'API (compte `a`) : les recettes L09 (B11, C8)
exigent un seul administrateur actif dans A.
"""
from __future__ import annotations

import json
import secrets
import sys
import time
import uuid
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def prepare(src: str, out: str) -> None:
    from src.security import auth
    base = json.loads(Path(src).read_text(encoding="utf-8"))
    org_a, org_b = base["a"]["org"], base["b"]["org"]
    creds = {k: base[k] for k in ("v", "b")}
    now = time.time()
    for tag, role in (("aa", "org_admin"), ("an", "analyst"), ("pf", None)):
        email, pw, uid = f"l11-{tag}@example.invalid", secrets.token_urlsafe(32), str(uuid.uuid4())
        with auth.connection(write=True) as db:
            if db.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
                raise SystemExit(f"compte {email} déjà présent : préparation déjà faite")
            db.execute("INSERT INTO users(id,email,display_name,password_hash,status,created_at,updated_at) "
                       "VALUES(?,?,?,?,?,?,?)", (uid, email, f"Synthetic L11 {tag}", auth.hash_password(pw),
                                                 "active", now, now))
            if role is None:
                db.execute("INSERT INTO platform_admins(user_id,created_at) VALUES(?,?)", (uid, now))
        if role:
            auth.add_membership(uid, org_a, role)
        creds[tag] = {"email": email, "password": pw, "org": org_a if role else None}
    creds["org_a"], creds["org_b"] = org_a, org_b
    Path(out).write_text(json.dumps(creds), encoding="utf-8")
    print("prepared")


def client(port: int, c: dict) -> httpx.Client:
    h = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120)
    h.post("/api/auth/login", json={"email": c["email"], "password": c["password"]}).raise_for_status()
    h.headers["X-CSRF-Token"] = h.cookies.get("horizon_csrf") or ""
    return h


def run(port: int, creds_path: str, out: str) -> int:
    cr = json.loads(Path(creds_path).read_text(encoding="utf-8"))
    res: list[dict] = []

    def check(name: str, ok: object, detail: object = "") -> None:
        res.append({"name": name, "ok": bool(ok), "detail": str(detail)[:300]})
        print(("OK  " if ok else "ÉCHEC ") + name + ("" if ok else f" — {detail}"))

    H = {k: client(port, cr[k]) for k in ("aa", "an", "v", "b", "pf")}
    spaces = {k: [s["id"] for s in H[k].get("/api/spaces").json() if s.get("kind") != "demo"] for k in H}
    sa, sb = spaces["aa"], spaces["b"]

    def stocked(who, ids):                  # espace propre exercé : le premier qui a des références de stock
        for s in ids:
            r = H[who].get(f"/api/spaces/{s}/inventory/items")
            if r.status_code == 200 and (r.json().get("total") or 0) > 0:
                return s
        return ids[0]
    own_a, own_b = stocked("aa", sa), stocked("b", sb)
    check("l'espace propre de A exercé a des références de stock", own_a != sa[0] or
          (H["aa"].get(f"/api/spaces/{own_a}/inventory/items").json().get("total") or 0) > 0, own_a)
    check("A et B ont chacun au moins un espace", sa and sb, spaces)
    check("aucun espace commun entre A et B", not set(sa) & set(sb), (sa, sb))
    for k in ("an", "v"):
        check(f"{k} (org A) voit exactement les espaces de A", sorted(spaces[k]) == sorted(sa), spaces[k])
    check("pf (plateforme, sans appartenance) ne liste aucun espace d'organisation", spaces["pf"] == [], spaces["pf"])

    reads = ["inventory/summary", "inventory/items", "inventory/recommendations", "inventory/journal",
             "inventory/settings", "inventory/suppliers"]
    writes = [("put", "inventory/settings", {}), ("post", "inventory/recommendations/compute", {}),
              ("post", "inventory/entries", {}), ("post", "inventory/journal/feedback", {}),
              ("post", "inventory/simulate", {})]

    def probe(who, space, own):
        h = H[who]
        for r in reads:
            code = h.get(f"/api/spaces/{space}/{r}").status_code
            if own:
                check(f"{who} lit {r} de son espace", code == 200, code)
            else:
                check(f"{who} ne lit pas {r} de l'autre organisation (404)", code == 404, code)
        code = h.get(f"/api/spaces/{space}/inventory/export.csv").status_code
        if not own:
            check(f"{who} n'exporte pas les stocks de l'autre organisation (404)", code == 404, code)
        elif who == "v":
            check("v (lecteur) ne peut pas exporter (403)", code == 403, code)
        else:
            check(f"{who} exporte les stocks de son espace", code in (200, 409), code)
        for m, r, body in writes:
            code = getattr(h, m)(f"/api/spaces/{space}/{r}", json=body).status_code
            if not own:
                check(f"{who} : {m.upper()} {r} refusé sur l'autre organisation (404)", code == 404, code)
            elif who == "v":
                check(f"v (lecteur) : {m.upper()} {r} refusé (403)", code == 403, code)

    for who in ("aa", "an", "v"):
        probe(who, own_a, True)
        for s in sb:
            probe(who, s, False)
    probe("b", own_b, True)
    for s in sa:
        probe("b", s, False)
    for s in sa + sb:                       # plateforme sans appartenance : aucune donnée d'espace
        code = H["pf"].get(f"/api/spaces/{s}/inventory/summary").status_code
        check(f"pf ne lit pas les stocks de {s} (404)", code == 404, code)
        code = H["pf"].put(f"/api/spaces/{s}/inventory/settings", json={}).status_code
        check(f"pf ne modifie pas les réglages de {s} (404)", code == 404, code)
    # administration : l'organisation de l'autre est invisible ; la plateforme administre (droit documenté)
    for who, other in (("aa", "org_b"), ("b", "org_a")):
        code = H[who].get(f"/api/admin/organizations/{cr[other]}/overview").status_code
        check(f"{who} n'administre pas l'autre organisation (403/404)", code in (403, 404), code)
    for who in ("an", "v"):
        code = H[who].get(f"/api/admin/organizations/{cr['org_a']}/overview").status_code
        check(f"{who} n'administre pas sa propre organisation (403)", code == 403, code)
    code = H["pf"].get(f"/api/admin/organizations/{cr['org_a']}/overview").status_code
    check("pf voit la vue d'administration d'une organisation (rôle plateforme)", code == 200, code)
    for h in H.values():
        h.close()
    ok = sum(r["ok"] for r in res)
    Path(out).write_text(json.dumps({"passed": ok, "total": len(res), "checks": res}, ensure_ascii=False, indent=1),
                         encoding="utf-8")
    print(f"{ok}/{len(res)}")
    return 0 if ok == len(res) else 1


def release(port: int, base_path: str, creds_path: str) -> int:
    base, cr = (json.loads(Path(x).read_text(encoding="utf-8")) for x in (base_path, creds_path))
    a = client(port, base["a"])
    try:
        url = f"/api/security/organizations/{cr['org_a']}/members"
        uid = next(m["id"] for m in a.get(url).json()["members"] if m.get("email") == cr["aa"]["email"])
        code = a.patch(f"{url}/{uid}", json={"role": "viewer"}).status_code
        n = sum(m["role"] == "org_admin" and m["status"] == "active" for m in a.get(url).json()["members"])
    finally:
        a.close()
    print(f"release : HTTP {code}, administrateurs actifs de A : {n}")
    return 0 if code == 200 and n == 1 else 1


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "release":
        sys.exit(release(int(sys.argv[2]), sys.argv[3], sys.argv[4]))
    else:
        sys.exit(run(int(sys.argv[2]), sys.argv[3], sys.argv[4]))

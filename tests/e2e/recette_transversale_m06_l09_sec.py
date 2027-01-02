"""Recette transversale M06-L09-SEC (§9) par HTTP, sur l'instance QA isolée (jamais l'installation personnelle).

Comptes synthétiques seulement (`example.invalid`) ; aucun message envoyé (aucun service d'envoi) ; aucun
entraînement. Jetons, liens et mots de passe ne sont ni affichés ni enregistrés : le rapport ne contient que des
statuts et des identifiants publics.

  python tests/e2e/recette_transversale_m06_l09_sec.py <port> <creds.json> <rapport.json> [--tag s1]
"""
import json
import secrets
import sys
import threading
from pathlib import Path

import httpx

PORT, CREDS, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "s1"
BASE = f"http://127.0.0.1:{PORT}"
creds = json.loads(CREDS.read_text(encoding="utf-8"))
steps, checks = [], []
SECRET_KEYS = ("invitation_token", "token_hash", "session_hash", "password", "request_id", "event_id")


def client(email=None, password=None):
    c = httpx.Client(base_url=BASE, timeout=120)
    if email:
        r = c.post("/api/auth/login", json={"email": email, "password": password})
        r.raise_for_status()
        c.headers["X-CSRF-Token"] = c.cookies.get("horizon_csrf")
    return c


def step(n, label, ok, detail=""):
    steps.append({"etape": n, "label": label, "ok": bool(ok), "detail": detail if isinstance(detail, (dict, list)) else str(detail)[:300]})
    print(("OK " if ok else "KO ") + f"{n:02d} {label}" + (f" — {str(detail)[:160]}" if detail != "" else ""))


def check(label, ok, detail=""):
    checks.append({"controle": label, "ok": bool(ok), "detail": detail if isinstance(detail, (dict, list)) else str(detail)[:300]})
    print(("OK " if ok else "KO ") + f"[compl.] {label}" + (f" — {str(detail)[:160]}" if detail != "" else ""))


def clean(text):
    return not any(f'"{k}"' in text for k in SECRET_KEYS)


def invite(admin, org, email, role="analyst"):
    r = admin.post(f"/api/security/organizations/{org}/invitations", json={"email": email, "role": role})
    r.raise_for_status()
    rows = admin.get(f"/api/admin/organizations/{org}/invitations", params={"q": email}).json()["invitations"]
    return r.json()["invitation_token"], rows[0]["id"]


def accept(token, pw, name="Membre SEC"):
    return client().post("/api/auth/invitations/accept", json={"token": token, "display_name": name, "password": pw})


def main():
    a = client(creds["a"]["email"], creds["a"]["password"])                 # administrateur de plateforme + org A
    org_a, org_b = creds["a"]["org"], creds["b"]["org"]
    me = a.get("/api/account").json()
    step(1, "connexion de l'administrateur", me["user"]["email"] == creds["a"]["email"] and me["user"]["is_platform_admin"])
    r = a.post("/api/security/organizations", json={"name": f"Recette SEC {TAG} — Ñandú"})
    org_s = r.json().get("id")
    step(2, "création d'une organisation QA", r.status_code == 201 and bool(org_s))
    r = a.post("/api/spaces", json={"name": f"Recette SEC {TAG} espace", "organization_id": org_a})
    sid = r.json().get("id")
    step(3, "création d'un espace (organisation A)", r.status_code == 201, sid)
    r1 = a.post(f"/api/security/workspaces/{sid}/assign", json={"organization_id": org_s})
    r = a.post(f"/api/security/workspaces/{sid}/assign", json={"organization_id": org_s, "reassign": True})
    step(4, "rattachement autorisé (réaffectation sans confirmation refusée, puis confirmée)",
         r1.status_code == 409 and r.status_code == 200 and r.json()["outcome"] == "reassigned",
         {"sans_confirmation": r1.status_code, "confirme": r.status_code, "resultat": r.json().get("outcome")})
    rows_s = a.get(f"/api/admin/organizations/{org_s}/spaces").json()["rows"]
    rows_a = a.get(f"/api/admin/organizations/{org_a}/spaces", params={"size": 50}).json()
    act_s = a.get(f"/api/admin/organizations/{org_s}/activity").json()["events"]
    act_a = a.get(f"/api/admin/organizations/{org_a}/activity").json()["events"]
    step(5, "rattachement et audit vérifiés (arrivée et départ)",
         any(x["id"] == sid for x in rows_s) and all(x["id"] != sid for x in rows_a["rows"])
         and any(e["action"] == "Espace rattaché à l'organisation" and e["result"] == "réussi" for e in act_s)
         and any(e["action"] == "Espace transféré vers une autre organisation" for e in act_a),
         {"journal_arrivee": [e["action"] for e in act_s][:3], "journal_depart": [e["action"] for e in act_a][:2]})
    email = f"sec-{TAG}-{secrets.token_hex(3)}@example.invalid"
    pw = secrets.token_urlsafe(18)                                             # synthétique, jamais écrit
    token1, iid1 = invite(a, org_s, email)
    step(6, "invitation d'un compte synthétique (aucun envoi)", bool(iid1))
    r = a.post(f"/api/security/organizations/{org_s}/invitations/{iid1}/revoke")
    step(7, "révocation de l'invitation", r.status_code == 200 and r.json()["status"] == "revoked" and clean(r.text))
    used = accept(token1, pw)
    hist = a.get(f"/api/admin/organizations/{org_s}/invitations", params={"status": "revoked"}).json()
    step(8, "lien révoqué inutilisable (refus serveur) ; historique conservé",
         used.status_code == 400 and any(i["id"] == iid1 and i["revoked_by"] for i in hist["invitations"]),
         {"acceptation": used.status_code, "revoquees": hist["counts"]["revoked"]})
    token2, iid2 = invite(a, org_s, email)
    step(9, "nouvelle invitation", bool(iid2) and iid2 != iid1)
    acc = accept(token2, pw)
    step(10, "acceptation", acc.status_code == 200)
    m = client(email, pw)
    m2 = client(email, pw)                                                     # second onglet / appareil
    spaces = m.get("/api/spaces").json()
    step(11, "droits vérifiés (espace visible en analyste ; administration refusée)",
         [s["role"] for s in spaces if s["id"] == sid] == ["analyst"]
         and m.get(f"/api/admin/organizations/{org_s}/overview").status_code == 403,
         {"espaces": len(spaces)})
    pw2 = secrets.token_urlsafe(18)
    r = m.post("/api/auth/change-password", json={"current_password": pw, "new_password": pw2})
    m.headers["X-CSRF-Token"] = m.cookies.get("horizon_csrf")
    step(12, "changement légitime du mot de passe", r.status_code == 200)
    step(13, "anciennes sessions fermées, nouvelle session conservée",
         m2.get("/api/account").status_code == 401 and m.get("/api/account").status_code == 200)
    roles = [x["role"] for x in m.get("/api/account").json()["memberships"] if x["organization_id"] == org_s]
    step(14, "rôle inchangé après le changement de mot de passe", roles == ["analyst"], roles)
    uid = next(x["id"] for x in a.get(f"/api/security/organizations/{org_s}/members").json()["members"]
               if x["email"] == email)
    r = a.delete(f"/api/security/organizations/{org_s}/members/{uid}")
    after = m.get("/api/account").status_code
    m3 = client(email, pw2)
    inv_row = a.get(f"/api/admin/organizations/{org_s}/invitations", params={"q": email, "status": "accepted"}).json()
    step(15, "retrait d'accès (sessions fermées ; plus aucun espace ; invitation acceptée ≠ accès actif)",
         r.status_code == 200 and after == 401 and all(s["id"] != sid for s in m3.get("/api/spaces").json())
         and inv_row["invitations"][0]["membership_active"] is False,
         {"session_apres_retrait": after})
    b = client(creds["b"]["email"], creds["b"]["password"])
    iso = {"apercu_S": b.get(f"/api/admin/organizations/{org_s}/overview").status_code,
           "invitations_S": b.get(f"/api/admin/organizations/{org_s}/invitations").status_code,
           "revocation_S": b.post(f"/api/security/organizations/{org_s}/invitations/{iid2}/revoke").status_code,
           "revocation_dans_B_avec_id_S": b.post(f"/api/security/organizations/{org_b}/invitations/{iid2}/revoke").status_code,
           "rattachement": b.post(f"/api/security/workspaces/{sid}/assign", json={"organization_id": org_b, "reassign": True}).status_code,
           "espace_visible": any(s["id"] == sid for s in b.get("/api/spaces").json())}
    step(16, "isolation de la deuxième organisation", iso == {"apercu_S": 404, "invitations_S": 404, "revocation_S": 404,
                                                              "revocation_dans_B_avec_id_S": 404, "rattachement": 403,
                                                              "espace_visible": False}, iso)
    out = [x.post("/api/auth/logout").status_code for x in (m3, b)]
    step(17, "déconnexion", out == [200, 200] and m3.get("/api/account").status_code == 401 and b.get("/api/account").status_code == 401)

    # ------------------------------------------------------------------ cas complémentaires
    forged = httpx.Client(base_url=BASE, timeout=60)
    forged.cookies.set("horizon_session", "x" * 43)
    check("session expirée ou inconnue : 401", forged.get("/api/account").status_code == 401)
    e2 = f"sec-{TAG}-role-{secrets.token_hex(3)}@example.invalid"
    t, _ = invite(a, org_s, e2, "analyst")
    accept(t, pw)
    r_cli = client(e2, pw)
    uid2 = next(x["id"] for x in a.get(f"/api/security/organizations/{org_s}/members").json()["members"] if x["email"] == e2)
    a.patch(f"/api/security/organizations/{org_s}/members/{uid2}", json={"role": "viewer"})
    closed = r_cli.put(f"/api/spaces/{sid}/calendar", json={"calendar": {"version": 99}}).status_code
    r_cli = client(e2, pw)
    again = r_cli.put(f"/api/spaces/{sid}/calendar", json={"calendar": {"version": 99}}).status_code
    check("rôle retiré pendant une action : session fermée (401), puis écriture refusée (403)", (closed, again) == (401, 403),
          {"pendant": closed, "apres_reconnexion": again})
    # limitation du changement de mot de passe (compte distinct, sans effet sur les autres)
    fails = [r_cli.post("/api/auth/change-password", json={"current_password": "faux " + secrets.token_hex(4),
                                                           "new_password": secrets.token_urlsafe(18)}).status_code for _ in range(6)]
    lim = r_cli.post("/api/auth/change-password", json={"current_password": pw, "new_password": secrets.token_urlsafe(18)})
    check("changement de mot de passe limité (5 échecs, puis 429 même avec le bon mot de passe) ; session conservée",
          fails[:5] == [400] * 5 and fails[5] == 429 and lim.status_code == 429 and int(lim.headers.get("Retry-After", 0)) > 0
          and r_cli.get("/api/account").status_code == 200 and "Réessayez dans" in lim.json()["detail"]["message"],
          {"echecs": fails, "apres": lim.status_code, "retry_after_s": lim.headers.get("Retry-After")})
    check("limitation sans effet sur un autre compte (connexion et compte)",
          client(creds["v"]["email"], creds["v"]["password"]).get("/api/account").status_code == 200)
    # changement rapide d'organisation (requêtes entrelacées)
    seen, lock = [], threading.Lock()

    def read(org):
        d = a.get(f"/api/admin/organizations/{org}/overview").json()
        with lock:
            seen.append((org, d["organization"]["id"]))
    th = [threading.Thread(target=read, args=(o,)) for o in [org_a, org_s, org_b] * 4]
    [x.start() for x in th]
    [x.join() for x in th]
    check("changement rapide d'organisation : chaque réponse correspond à sa demande", all(x == y for x, y in seen) and len(seen) == 12)
    # double soumission
    _, iid3 = invite(a, org_s, f"sec-{TAG}-dbl-{secrets.token_hex(3)}@example.invalid")
    res = []
    th = [threading.Thread(target=lambda: res.append(a.post(f"/api/security/organizations/{org_s}/invitations/{iid3}/revoke").status_code))
          for _ in range(2)]
    [x.start() for x in th]
    [x.join() for x in th]
    dbl = [a.post(f"/api/security/workspaces/{sid}/assign", json={"organization_id": org_s}).json().get("outcome") for _ in range(2)]
    check("double soumission : révocation 200 puis 409 ; rattachement inchangé", sorted(res) == [200, 409] and dbl == ["unchanged"] * 2,
          {"revocations": sorted(res), "rattachements": dbl})
    # anciens comptes et anciennes invitations (base QA créée avant SEC-C, migrée v1 -> v2 au démarrage)
    old = a.get(f"/api/admin/organizations/{org_a}/invitations", params={"size": 100}).json()
    olds = {k: client(creds[k]["email"], creds[k]["password"]).get("/api/account").status_code for k in ("v", "n", "e")}
    check("anciens comptes et invitations historiques lisibles après migration",
          all(v == 200 for v in olds.values()) and old["total"] >= 1 and all(i["id"] and i["status"] in old["known_statuses"]
                                                                                 for i in old["invitations"]) and clean(json.dumps(old)),
          {"comptes": olds, "invitations_org_A": old["counts"]})
    a.post("/api/auth/logout")
    OUT.write_text(json.dumps({"tag": TAG, "etapes": steps, "controles_complementaires": checks,
                               "reussies": sum(s["ok"] for s in steps), "total": len(steps),
                               "controles_reussis": sum(c["ok"] for c in checks), "controles_total": len(checks)},
                              ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{sum(s['ok'] for s in steps)}/{len(steps)} étapes ; {sum(c['ok'] for c in checks)}/{len(checks)} contrôles")
    sys.exit(0 if all(s["ok"] for s in steps) and all(c["ok"] for c in checks) else 1)


if __name__ == "__main__":
    main()

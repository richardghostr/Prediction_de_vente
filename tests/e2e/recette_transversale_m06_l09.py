"""Recette transversale M06-L09 (§19) et matrice de sécurité (§15), par HTTP, sur l'instance QA isolée.

Comptes synthétiques seulement (`example.invalid`) ; aucun message envoyé (le serveur n'a aucun service d'envoi) ;
aucun entraînement. Les liens d'invitation ne sont ni affichés ni enregistrés : le rapport ne contient que des statuts.

  python tests/e2e/recette_transversale_m06_l09.py <port> <creds.json> <rapport.json> [--tag t1]
"""
import json
import secrets
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

PORT, CREDS, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "t1"
BASE = f"http://127.0.0.1:{PORT}"
DATA_SPACE = "recette-l08-centre-de-donnees"            # espace de l'organisation A, avec ventes (recettes L08)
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
    print(("OK " if ok else "KO ") + f"{n:02d} {label}" + (f" — {str(detail)[:150]}" if detail != "" else ""))


def check(label, ok, detail=""):
    checks.append({"controle": label, "ok": bool(ok), "detail": str(detail)[:300]})
    print(("OK " if ok else "KO ") + f"[sécu] {label}" + (f" — {str(detail)[:150]}" if detail != "" else ""))


def clean(text):
    return not any(f'"{k}"' in text for k in SECRET_KEYS)


def main():
    org_a, org_b = creds["a"]["org"], creds["b"]["org"]
    a = client(creds["a"]["email"], creds["a"]["password"])
    step(1, "connexion de l'administrateur", a.get("/api/account").json()["user"]["email"] == creds["a"]["email"])
    ov = a.get(f"/api/admin/organizations/{org_a}/overview")
    step(2, "consultation de l'organisation", ov.status_code == 200 and clean(ov.text),
         {"membres": ov.json()["members"]["total"], "espaces": ov.json()["spaces"]["total"]})
    r = a.post("/api/spaces", json={"name": f"Recette L09 espace {TAG}", "organization_id": org_a})
    sid = r.json().get("id")
    # M06-L10 : la liste est paginée (50 par page) ; une organisation QA réutilisée peut dépasser une page
    rows, page = [], 1
    while True:
        lp = a.get(f"/api/admin/organizations/{org_a}/spaces", params={"size": 50, "page": page}).json()
        rows += lp["rows"]
        if not lp["rows"] or page * lp["size"] >= lp["total"]:
            break
        page += 1
    step(3, "création d'un espace de test (état « vide » lu sans calcul)", r.status_code == 201 and any(x["id"] == sid and x["state"] == "empty" for x in rows), sid)
    email = f"l09-{TAG}-{secrets.token_hex(3)}@example.invalid"
    pw = secrets.token_urlsafe(18)                          # synthétique, jamais écrit dans le rapport
    inv = a.post(f"/api/security/organizations/{org_a}/invitations", json={"email": email, "role": "analyst"})
    token = inv.json().get("invitation_token")
    lst = a.get(f"/api/admin/organizations/{org_a}/invitations")
    pending = [i for i in lst.json()["invitations"] if i["email"] == email]
    step(4, "invitation d'un membre synthétique (lien à usage unique, aucun envoi)",
         inv.status_code == 201 and inv.json().get("delivery") == "manual" and pending and pending[0]["status"] == "pending"
         and token not in lst.text and clean(lst.text), {"statut": pending[0]["status"] if pending else None})
    anon = client()
    acc = anon.post("/api/auth/invitations/accept", json={"token": token, "display_name": f"Membre L09 {TAG}", "password": pw})
    again = client().post("/api/auth/invitations/accept", json={"token": token, "display_name": "x", "password": pw})
    step(5, "acceptation par le lien ; second usage refusé", acc.status_code == 200 and again.status_code == 400,
         {"acceptation": acc.status_code, "second_usage": again.status_code})
    m = client(email, pw)
    me = m.get("/api/account").json()
    step(6, "connexion du nouveau membre", [x["role"] for x in me["memberships"] if x["organization_id"] == org_a] == ["analyst"])
    perm = m.get("/api/account/permissions").json()
    can_write = m.put(f"/api/spaces/{DATA_SPACE}/calendar", json={"calendar": {"version": 99}}).status_code
    step(7, "droits effectifs = matrice (analyste : écriture autorisée, corps invalide refusé en 422)",
         can_write == 422 and [x["role"] for x in perm["mine"]] == ["analyst"], can_write)
    an = m.get(f"/api/spaces/{DATA_SPACE}/analytics/sales")
    view = m.post(f"/api/spaces/{DATA_SPACE}/analytics/views", json={"name": f"Vue L09 {TAG}", "params": {"measure": "quantity"}})
    step(8, "analyse autorisée consultée ; vue personnelle enregistrée", an.status_code == 200 and view.status_code in (200, 201),
         {"analyse": an.status_code, "vue": view.status_code})
    forbidden = {"administration": m.get(f"/api/admin/organizations/{org_a}/overview").status_code,
                 "membres": m.get(f"/api/security/organizations/{org_a}/members").status_code,
                 "suppression": m.request("DELETE", f"/api/spaces/{sid}", json={"confirm": "x"}).status_code}
    step(9, "actions interdites au rôle analyste refusées (403)", set(forbidden.values()) == {403}, forbidden)
    uid = next(x["id"] for x in a.get(f"/api/security/organizations/{org_a}/members").json()["members"] if x["email"] == email)
    ch = a.patch(f"/api/security/organizations/{org_a}/members/{uid}", json={"role": "viewer"})
    step(10, "l'administrateur passe le membre au rôle Lecteur", ch.status_code == 200)
    step(11, "la session existante du membre est fermée (401)", m.get("/api/account").status_code == 401)
    m = client(email, pw)
    step(12, "nouvelle connexion", m.get("/api/account").status_code == 200)
    newp = {"export": m.get(f"/api/spaces/{DATA_SPACE}/analytics/sales/export.csv").status_code,
            "ecriture": m.put(f"/api/spaces/{DATA_SPACE}/calendar", json={"calendar": {"version": 99}}).status_code,
            "lecture": m.get(f"/api/spaces/{DATA_SPACE}/analytics/sales").status_code}
    step(13, "nouvelles permissions (lecteur : lecture oui, export et écriture 403)", newp == {"export": 403, "ecriture": 403, "lecture": 200}, newp)
    vm = m.get(f"/api/spaces/{DATA_SPACE}/analytics/views").json().get("views", [])
    rm = a.delete(f"/api/security/organizations/{org_a}/members/{uid}")
    step(14, "retrait d'accès", rm.status_code == 200, rm.status_code)
    gone = m.get("/api/account").status_code
    m = client(email, pw)
    res = {"session": gone, "espaces": m.get("/api/spaces").json(), "appartenances": m.get("/api/account").json()["memberships"],
           "espace": m.get(f"/api/spaces/{DATA_SPACE}").status_code, "vues": m.get(f"/api/spaces/{DATA_SPACE}/analytics/views").status_code}
    step(15, "aucune donnée résiduelle (session fermée, aucun espace, vues inaccessibles)",
         res["session"] == 401 and res["espaces"] == [] and res["appartenances"] == [] and res["espace"] == 404 and res["vues"] == 404
         and len(vm) >= 1, {k: v for k, v in res.items()})
    b = client(creds["b"]["email"], creds["b"]["password"])
    iso = {"b_admin_de_A": b.get(f"/api/admin/organizations/{org_a}/overview").status_code,
           "b_espace_de_A": b.get(f"/api/spaces/{DATA_SPACE}").status_code,
           # `a` est aussi administrateur de la plateforme : l'isolation se vérifie avec un administrateur ordinaire (e)
           "e_admin_de_A": client(creds["e"]["email"], creds["e"]["password"]).get(f"/api/admin/organizations/{org_a}/overview").status_code,
           "b_voit_vue_A": b.get(f"/api/spaces/{DATA_SPACE}/analytics/views").status_code}
    b_act = b.get(f"/api/admin/organizations/{org_b}/activity").json()["events"]
    step(16, "isolation de la deuxième organisation", set(iso.values()) == {404} and not any(e.get("target") == f"Membre L09 {TAG}" for e in b_act), iso)
    lo = m.post("/api/auth/logout", json={})
    step(17, "déconnexion ; la session ne sert plus", lo.status_code == 200 and m.get("/api/account").status_code == 401)

    # ------------------------------------------------------------------ matrice de sécurité complémentaire (§15)
    check("sans session : 401 sur toutes les lectures d'administration",
          all(client().get(f"/api/admin/organizations/{org_a}/{r}").status_code == 401 for r in ("overview", "spaces", "invitations", "activity")))
    v = client(creds["v"]["email"], creds["v"]["password"])
    check("lecteur : 403 sur l'administration, la matrice reste lisible",
          v.get(f"/api/security/organizations/{org_a}/members").status_code == 403
          and v.get(f"/api/admin/organizations/{org_a}/overview").status_code == 403 and v.get("/api/account/permissions").status_code == 200)
    nocsrf = httpx.Client(base_url=BASE, cookies=a.cookies, timeout=60)
    check("écriture sans jeton CSRF refusée", nocsrf.post(f"/api/security/organizations/{org_a}/invitations",
                                                          json={"email": f"x-{email}", "role": "viewer"}).status_code == 403)
    check("rôle inexistant refusé (422)", a.post(f"/api/security/organizations/{org_a}/invitations",
                                                 json={"email": f"y-{email}", "role": "owner"}).status_code == 422)
    check("adresse déjà membre refusée (409)", a.post(f"/api/security/organizations/{org_a}/invitations",
                                                      json={"email": creds["v"]["email"], "role": "viewer"}).status_code == 409)
    me_id = a.get("/api/auth/me").json()["user"]["id"]
    admins = [x for x in a.get(f"/api/security/organizations/{org_a}/members").json()["members"] if x["role"] == "org_admin" and x["status"] == "active"]
    if len(admins) == 1:
        check("dernier administrateur : modification de son propre rôle refusée (409)",
              a.patch(f"/api/security/organizations/{org_a}/members/{me_id}", json={"role": "viewer"}).status_code == 409)
    # modification simultanée : deux administrateurs (ici le même, deux requêtes) changent le même membre
    e2, p2 = f"l09-{TAG}-c-{secrets.token_hex(3)}@example.invalid", secrets.token_urlsafe(18)
    t2 = a.post(f"/api/security/organizations/{org_a}/invitations", json={"email": e2, "role": "viewer"}).json()["invitation_token"]
    client().post("/api/auth/invitations/accept", json={"token": t2, "display_name": f"Concurrence L09 {TAG}", "password": p2})
    u2 = next(x["id"] for x in a.get(f"/api/security/organizations/{org_a}/members").json()["members"] if x["email"] == e2)
    with ThreadPoolExecutor(2) as ex:
        codes = list(ex.map(lambda role: a.patch(f"/api/security/organizations/{org_a}/members/{u2}", json={"role": role}).status_code, ["analyst", "org_admin"]))
    final = next(x["role"] for x in a.get(f"/api/security/organizations/{org_a}/members").json()["members"] if x["id"] == u2)
    check("modification simultanée : le serveur sérialise, un seul état final (dernière écriture)",
          codes == [200, 200] and final in ("analyst", "org_admin"), {"codes": codes, "final": final})
    a.delete(f"/api/security/organizations/{org_a}/members/{u2}")
    act = a.get(f"/api/admin/organizations/{org_a}/activity", params={"limit": 200})
    labels = {e["action"] for e in act.json()["events"]}
    check("activité : invitation, acceptation, rôle, retrait et espace tracés, sans secret",
          {"Invitation créée", "Invitation acceptée", "Rôle modifié", "Accès retiré", "Espace créé"} <= labels and clean(act.text)
          and token not in act.text, sorted(labels))
    check("réponses d'administration non mises en cache", "no-store" in a.get(f"/api/admin/organizations/{org_a}/overview").headers.get("cache-control", ""))
    t0 = time.perf_counter()
    for _ in range(10):
        a.get(f"/api/admin/organizations/{org_a}/spaces", params={"size": 25})
    mesure = {"liste_espaces_ms_moyenne": round((time.perf_counter() - t0) * 100, 1)}
    rep = {"tag": TAG, "etapes": steps, "securite": checks, "mesures": mesure,
           "resultat": f"{sum(s['ok'] for s in steps)}/{len(steps)} étapes, {sum(c['ok'] for c in checks)}/{len(checks)} contrôles"}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(rep["resultat"], mesure)
    return 0 if all(s["ok"] for s in steps) and all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())

"""M05-L10-E (STK-11) — journal des décisions, retours, rapprochement, métriques, alertes, archivage ; L10-D tâche
de fond (progression, annulation, double clic, reprise). Données synthétiques, graine des tests API (20261227)."""
from __future__ import annotations

import json
import threading
import time
import uuid
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.inventory import compute_job as CJ
from src.inventory import followup as F
from src.inventory import journal as J
from src.inventory import recommend as R
from tests.module05.test_m05_l09_api import (EFF, LAST, _import, _member, computed, env,  # noqa: F401
                                             stocked)
from tests.module05.test_m05_l10_display import FORBIDDEN, _strings

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


def _ws(sid):
    from src.workspace.store import get_workspace
    return get_workspace(sid)


def _dec(c, sid, product="007", store="M1"):
    r = c.get(f"/api/spaces/{sid}/inventory/journal", params={"product": product, "store": store})
    assert r.status_code == 200, r.text
    rows = r.json()["rows"]
    assert rows, r.json()
    return rows[0]


# ------------------------------------------------------------------------------------------------ journal (API)
def test_compute_freezes_decisions_once_and_refresh_adds_none(computed):  # noqa: F811
    c, sid = computed["client"], computed["sid"]
    ws = _ws(sid)
    decs, bad = J.decisions(ws.path, computed["org"])
    assert bad == 0 and len(decs) == len(computed["set"]["recommendations"])
    snap = Path(ws.path) / J.DIR / "decisions" / f"{computed['set']['set_id']}.json"
    before = snap.read_bytes()
    r = c.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={})      # rafraîchissement : même jeu
    assert r.status_code == 200 and r.json()["set_id"] == computed["set"]["set_id"]
    assert snap.read_bytes() == before                                                # immuable
    assert len(J.decisions(ws.path, computed["org"])[0]) == len(decs)                # aucune décision de plus
    ev = J.events(ws.path, computed["org"])["events"]
    assert [e["type"] for e in ev].count("calcul") >= 2
    assert [e["type"] for e in ev].count("publication") == 1                         # jeu courant inchangé
    d = decs[0]
    for k in ("decision_id", "store_id", "product_id", "supplier_id", "unit", "decision_date", "stock", "quantities",
              "policy", "service_level", "constraints", "level", "reasons", "qualification", "versions", "digest",
              "forecast_protection", "hypotheses"):
        assert k in d, k


def test_feedback_statuses_corrections_and_idempotence(computed):  # noqa: F811
    c, sid = computed["client"], computed["sid"]
    d = _dec(c, sid)
    url = f"/api/spaces/{sid}/inventory/journal/feedback"
    assert c.post(url, json={"decision_id": d["decision_id"], "status": "inconnu"}).status_code == 422
    assert c.post(url, json={"decision_id": d["decision_id"], "status": "modifiee"}).status_code == 422
    assert c.post(url, json={"decision_id": d["decision_id"], "status": "refusee", "quantity": 3}).status_code == 422
    assert c.post(url, json={"decision_id": d["decision_id"], "status": "refusee", "motif": "x"}).status_code == 422
    assert c.post(url, json={"decision_id": "0" * 20, "status": "refusee"}).status_code == 404
    rid = uuid.uuid4().hex
    body = {"decision_id": d["decision_id"], "status": "modifiee", "quantity": 12, "motif": "place",
            "request_id": rid}
    r1 = c.post(url, json=body)
    assert r1.status_code == 201, r1.text
    r2 = c.post(url, json=body)                                                    # double clic
    assert r2.status_code == 200 and r2.json()["event_id"] == r1.json()["event_id"]
    r3 = c.post(url, json={"decision_id": d["decision_id"], "status": "refusee"})
    assert r3.status_code == 409 and r3.json()["detail"]["code"] == "retour_existant"
    r4 = c.post(url, json={"decision_id": d["decision_id"], "status": "refusee", "motif": "tresorerie",
                           "corrects": r1.json()["event_id"]})
    assert r4.status_code == 201
    r5 = c.post(url, json={"decision_id": d["decision_id"], "status": "reportee", "corrects": r1.json()["event_id"]})
    assert r5.status_code == 409 and r5.json()["detail"]["code"] == "retour_deja_corrige"
    row = _dec(c, sid)
    assert row["status"] == "refusee" and row["feedback_corrections"] == 1 and row["retained_quantity"] is None
    ev = J.events(_ws(sid).path, computed["org"])["events"]
    assert any(e["event_id"] == r1.json()["event_id"] and e["quantity"] == 12 for e in ev)   # jamais écrasé
    tl = c.get(f"/api/spaces/{sid}/inventory/journal/items/M1/007").json()["timeline"]
    kinds = [x["kind"] for x in tl]
    assert "decision" in kinds and kinds.count("retour") == 2
    assert any(x["text"].startswith("Correction : Refusée") for x in tl)
    assert any("12 pièces" in x["text"] for x in tl)                                # unités et pluriels


def test_followed_is_never_an_order_and_requires_a_proposal(computed):  # noqa: F811
    c, sid = computed["client"], computed["sid"]
    d = _dec(c, sid, product="A2", store="M2")
    url = f"/api/spaces/{sid}/inventory/journal/feedback"
    r = c.post(url, json={"decision_id": d["decision_id"], "status": "suivie"})
    if d["proposal"] is None:
        assert r.status_code == 409 and r.json()["detail"]["code"] == "aucune_proposition"
    else:
        assert r.status_code == 201 and r.json()["quantity"] == d["proposal"]
        assert _dec(c, sid, product="A2", store="M2")["reconciliation"] != "rapprochee"   # suivie ≠ commande
    assert "pas une commande passée" in c.get(f"/api/spaces/{sid}/inventory/journal").json()["note"]


def test_reconciliation_is_explicit_unique_and_traced(computed):  # noqa: F811
    c, sid = computed["client"], computed["sid"]
    d = _dec(c, sid, product="007", store="M2")
    other = _dec(c, sid, product="A2", store="M1")
    od = (LAST + __import__("pandas").Timedelta(days=1)).strftime("%Y-%m-%d")
    lines = [{"order_id": f"CMD{i}", "line_id": "1", "supplier_id": "F1", "store_id": "M2", "product_id": "007",
              "ordered_quantity": "12", "cancelled_quantity": "0", "unit": "piece", "order_date": od,
              "expected_receipt_date": od, "status": "ouverte", "effective_date": od, "source": "test"}
             for i in (1, 2)]
    assert _import(c, sid, "purchase_order_line", lines, known_at=f"{od}T09:00:00").status_code == 200
    assert _dec(c, sid, product="007", store="M2")["reconciliation"] == "rapprochement_ambigu"   # jamais forcé
    url = f"/api/spaces/{sid}/inventory/journal/links"
    assert c.post(url, json={"decision_id": d["decision_id"], "order_id": "CMD9", "line_id": "1"}).status_code == 404
    bad = c.post(url, json={"decision_id": other["decision_id"], "order_id": "CMD1", "line_id": "1"})
    assert bad.status_code == 409 and bad.json()["detail"]["code"] == "commande_autre_article"
    r = c.post(url, json={"decision_id": d["decision_id"], "order_id": "CMD1", "line_id": "1"})
    assert r.status_code == 201, r.text
    assert c.post(url, json={"decision_id": d["decision_id"], "order_id": "CMD1", "line_id": "1"}).status_code == 200
    row = _dec(c, sid, product="007", store="M2")
    assert row["reconciliation"] == "rapprochee" and row["lines"][0]["order_id"] == "CMD1"
    assert row["lines"][0]["ordered_quantity"] == 12 and row["lines"][0]["partielle"] is False
    u = c.post(f"{url}/cancel", json={"event_id": r.json()["event_id"]})
    assert u.status_code == 201
    assert c.post(f"{url}/cancel", json={"event_id": r.json()["event_id"]}).status_code == 404
    assert _dec(c, sid, product="007", store="M2")["reconciliation"] == "rapprochement_ambigu"
    kinds = [e["type"] for e in J.events(_ws(sid).path, computed["org"])["events"]]
    assert "rapprochement" in kinds and "rapprochement_annule" in kinds                  # historique conservé


def test_metrics_and_alerts_publish_population_and_never_claim(computed):  # noqa: F811
    c, sid = computed["client"], computed["sid"]
    m = c.get(f"/api/spaces/{sid}/inventory/journal/metrics").json()
    assert m["n_decisions"] >= 4
    for name in ("commandes_constatees", "frequence_rupture", "duree_rupture_jours", "cycles_observes",
                 "delai_realise_jours", "surstock", "gaspillage", "couverture"):
        x = m[name]
        for k in ("population", "period", "n", "denominator", "exclusions", "provenance", "unit"):
            assert k in x, (name, k)
        if not x["evaluated"]:
            assert x["value"] is None and x["text"]                                         # jamais 0
    for s in ("suivie", "modifiee", "refusee", "reportee", "commande_externe", "sans_reponse"):
        assert s in m["reponses"]
    assert any("ne mesurent pas la performance du moteur" in w for w in m["avertissements"])
    a = c.get(f"/api/spaces/{sid}/inventory/journal/alerts").json()
    assert a["rules_version"] == F.ALERT_RULES_VERSION and "ne signifie pas une bonne performance" in a["note"]
    st = [e for e in a["evaluations"] if e["rule"] == "ruptures_frequentes"]
    assert st and all(e["result"] == F.INSUFFICIENT for e in st)                          # sous l'effectif minimal
    assert "aucune" in a["automatic_actions"]
    for path in ("journal", "journal/metrics", "journal/alerts", "journal/items/M1/007"):
        doc = c.get(f"/api/spaces/{sid}/inventory/{path}").json()
        bad = [(p, s) for p, s in _strings(doc) if FORBIDDEN.search(s)]
        assert not bad, (path, bad[:5])


def test_journal_permissions_and_isolation(computed):  # noqa: F811
    c, sid = computed["client"], computed["sid"]
    d = _dec(c, sid)
    viewer = _member(computed["security"], computed["org"], "viewer-m05l10j@example.invalid", "viewer")
    assert viewer.get(f"/api/spaces/{sid}/inventory/journal").status_code == 200
    for path, body in (("journal/feedback", {"decision_id": d["decision_id"], "status": "refusee"}),
                       ("journal/links", {"decision_id": d["decision_id"], "order_id": "X", "line_id": "1"}),
                       ("journal/links/cancel", {"event_id": "0" * 20}),
                       ("recommendations/job/cancel", {})):
        assert viewer.post(f"/api/spaces/{sid}/inventory/{path}", json=body).status_code == 403, path
    ws = _ws(sid)
    assert J.decisions(ws.path, computed["other_org"])[0] == []
    assert J.events(ws.path, computed["other_org"])["events"] == []


def test_consultation_is_traced_once_per_day(computed):  # noqa: F811
    c, sid = computed["client"], computed["sid"]
    for _ in range(3):
        assert c.get(f"/api/spaces/{sid}/inventory/items/M1/A2").status_code == 200
    ev = [e for e in J.events(_ws(sid).path, computed["org"])["events"] if e["type"] == "consultation"
          and e["series_key"] == "M1 / A2"]
    assert len(ev) == 1


# ------------------------------------------------------------------------------------------------ stockage (§20)
def _doc(sid="rec-20250101-aaaaaaaaaaaa", org="org-a", date="2025-01-01"):
    return {"set_id": sid, "organization_id": org, "decision_date": date, "computed_at": f"{date}T08:00:00",
            "recommendations": [{"series_key": "M1 / P1", "store_id": "M1", "product_id": "P1", "unit": "piece",
                                 "level": "A", "quantities": {"proposal": 6.0}, "digest": "d1"}]}


def _ev(org="org-a", at=None):
    return {"type": "calcul", "organization_id": org, "actor": "t", "set_id": "rec-20250101-aaaaaaaaaaaa",
            **({"at": at} if at else {})}


def test_unreadable_line_is_counted_and_next_append_is_clean(tmp_path):
    J.append(tmp_path, _ev(at="2025-01-02T10:00:00"))
    f = tmp_path / J.DIR / "events" / "2025-01.jsonl"
    with f.open("ab") as fh:
        fh.write(b'{"schema": 1, "type": "calc')                        # écriture interrompue
    J.append(tmp_path, _ev(at="2025-01-03T10:00:00"))
    out = J.events(tmp_path)
    assert len(out["events"]) == 2 and out["illisibles"] == 1 and out["chaine_rompue"] == 0


def test_altered_or_removed_line_breaks_the_chain(tmp_path):
    for i in range(3):
        J.append(tmp_path, _ev(at=f"2025-01-0{i + 2}T10:00:00"))
    f = tmp_path / J.DIR / "events" / "2025-01.jsonl"
    lines = f.read_bytes().split(b"\n")
    f.write_bytes(b"\n".join([lines[0], lines[2], b""]))                 # suppression d'une ligne
    assert J.events(tmp_path)["chaine_rompue"] == 1


def test_concurrent_appends_lose_nothing(tmp_path):
    errs = []

    def worker():
        try:
            for _ in range(10):
                J.append(tmp_path, _ev(at="2025-01-05T10:00:00"))
        except Exception as exc:                                         # pragma: no cover
            errs.append(exc)
    ts = [threading.Thread(target=worker) for _ in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    out = J.events(tmp_path)
    assert not errs and len(out["events"]) == 60 and out["chaine_rompue"] == 0 and out["illisibles"] == 0
    assert sorted(e["seq"] for e in out["events"]) == list(range(1, 61))


def test_disk_full_leaves_previous_events_intact(tmp_path, monkeypatch):
    J.append(tmp_path, _ev(at="2025-01-02T10:00:00"))
    real = Path.open

    class Full:
        def __init__(self, fh):
            self.fh = fh

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.fh.close()

        def write(self, b):
            self.fh.write(b[: len(b) // 2])
            raise OSError(28, "No space left on device")

    def fake(self, mode="r", *a, **k):
        fh = real(self, mode, *a, **k)
        return Full(fh) if mode == "ab" and self.suffix == ".jsonl" else fh
    monkeypatch.setattr(Path, "open", fake)
    with pytest.raises(OSError):
        J.append(tmp_path, _ev(at="2025-01-03T10:00:00"))
    monkeypatch.setattr(Path, "open", real)
    out = J.events(tmp_path)
    assert len(out["events"]) == 1 and out["illisibles"] == 1                   # demi-ligne comptée, jamais lue
    J.append(tmp_path, _ev(at="2025-01-04T10:00:00"))                          # reprise
    assert len(J.events(tmp_path)["events"]) == 2


def test_snapshot_is_written_once_and_isolated(tmp_path):
    assert J.snapshot(tmp_path, _doc())["written"] is True
    assert J.snapshot(tmp_path, _doc())["written"] is False
    assert len(J.decisions(tmp_path, "org-a")[0]) == 1
    assert J.decisions(tmp_path, "org-b")[0] == []
    with pytest.raises(J.JournalError):
        J.snapshot(tmp_path, _doc(sid="../x"))


def test_archive_simulation_execution_restoration_and_corruption(tmp_path):
    J.snapshot(tmp_path, _doc())
    J.snapshot(tmp_path, _doc(sid="rec-20250301-bbbbbbbbbbbb", date="2025-03-01"))
    for at in ("2025-01-02T10:00:00", "2025-01-09T10:00:00", "2025-03-02T10:00:00"):
        J.append(tmp_path, _ev(at=at))
    before_ev = J.events(tmp_path, "org-a")["events"]
    before_dec = J.decisions(tmp_path, "org-a")[0]
    plan = J.archive(tmp_path, "2025-03-15")                                     # simulation par défaut
    assert plan["executed"] is False and plan["months"][0]["month"] == "2025-01"
    assert (tmp_path / J.DIR / "events" / "2025-01.jsonl").exists()
    done = J.archive(tmp_path, "2025-03-15", execute=True)
    assert done["months"][0]["status"] == "archive" and not (tmp_path / J.DIR / "events" / "2025-01.jsonl").exists()
    assert J.events(tmp_path, "org-a")["events"] == before_ev                    # consultation identique
    assert J.decisions(tmp_path, "org-a")[0] == before_dec
    assert J.snapshot(tmp_path, _doc())["written"] is False                      # archivé = existe
    # archive corrompue : comptée illisible, jamais interprétée
    z = next((tmp_path / J.DIR / "archive").glob("2025-01*.zip"))
    data = bytearray(z.read_bytes())
    with zipfile.ZipFile(z) as zz:
        man = json.loads(zz.read("manifest.json"))
    with zipfile.ZipFile(z, "w") as zz:
        for n in man["files"]:
            zz.writestr(n, b"altere")
        zz.writestr("manifest.json", json.dumps(man))
    out = J.events(tmp_path, "org-a")
    assert out["illisibles"] >= 1 and len(out["events"]) == 1                    # seul mars reste lisible
    z.write_bytes(bytes(data))                                                   # restauration de la sauvegarde
    assert J.events(tmp_path, "org-a")["events"] == before_ev


def test_archive_interrupted_keeps_loose_files_and_lock_refuses_second(tmp_path, monkeypatch):
    J.append(tmp_path, _ev(at="2025-01-02T10:00:00"))

    def boom(*a, **k):
        raise OSError("écriture interrompue")
    monkeypatch.setattr(J, "_atomic", boom)
    with pytest.raises(OSError):
        J.archive(tmp_path, "2025-03-01", execute=True)
    monkeypatch.undo()
    assert (tmp_path / J.DIR / "events" / "2025-01.jsonl").exists()
    assert len(J.events(tmp_path)["events"]) == 1
    with J._lock(tmp_path):
        out = {}

        def other():
            try:
                J.archive(tmp_path, "2025-03-01", execute=True)
            except J.JournalBusy as exc:
                out["busy"] = exc.code
        t = threading.Thread(target=other)
        t.start()
        t.join()
    assert out.get("busy") == "journal_occupe"


def test_volume_estimate_is_explicit():
    v = J.volume_estimate(1500.0, 1000)
    assert v["decisions_par_an"] == 1000 * 7 * 52 and v["octets_total"] > v["octets_decisions"]
    assert set(v["hypotheses"]) == {"decisions_par_semaine", "evenements_par_decision", "octets_par_evenement"}


# ------------------------------------------------------------------------------------------------ tâche de fond
def _fake_ws(tmp_path):
    return SimpleNamespace(path=str(tmp_path), slug=f"ws-{uuid.uuid4().hex[:6]}")


def test_background_job_progress_double_click_cancel_and_keeps_previous(tmp_path, monkeypatch):
    ws = _fake_ws(tmp_path)
    (tmp_path / R.DIR).mkdir(parents=True)
    (tmp_path / R.CURRENT).write_text(json.dumps({"set_id": "rec-20250101-aaaaaaaaaaaa"}), encoding="utf-8")
    gate = threading.Event()

    def slow(ws_, *, progress, cancel, **k):
        progress("lecture_ventes", 0.01)
        gate.wait(5)
        if cancel():
            raise R.RecommendationError(R.CANCELLED, "annulé", 409)
        return {"set_id": "rec-20250102-bbbbbbbbbbbb"}
    monkeypatch.setattr(CJ.R, "compute", slow)
    j1 = CJ.start(ws, organization_id="o", actor="a", decision_date=None)
    j2 = CJ.start(ws, organization_id="o", actor="a", decision_date=None)         # double clic
    assert j1["created"] and not j2["created"] and j2["job_id"] == j1["job_id"]
    for _ in range(50):
        if (CJ.status(ws) or {}).get("progress"):
            break
        time.sleep(0.02)
    assert CJ.status(ws)["state"] == CJ.RUNNING and CJ.status(ws)["progress"] > 0
    assert CJ.cancel(ws)["cancel_requested"] is True
    gate.set()
    for _ in range(100):
        if CJ.status(ws)["state"] != CJ.RUNNING:
            break
        time.sleep(0.02)
    st = CJ.status(ws)
    assert st["state"] == CJ.CANCELLED and st["set_id"] is None
    assert R.current_id(Path(ws.path)) == "rec-20250101-aaaaaaaaaaaa"            # jeu précédent en vigueur
    with pytest.raises(R.RecommendationError):
        CJ.cancel(ws)


def test_background_job_failure_is_published_and_interruption_detected(tmp_path, monkeypatch):
    ws = _fake_ws(tmp_path)

    def broken(ws_, **k):
        raise KeyError("x")
    monkeypatch.setattr(CJ.R, "compute", broken)
    CJ.start(ws, organization_id="o", actor="a", decision_date=None)
    for _ in range(100):
        if CJ.status(ws)["state"] != CJ.RUNNING:
            break
        time.sleep(0.02)
    st = CJ.status(ws)
    assert st["state"] == CJ.FAILED and st["error"]["code"] == "erreur_interne"
    # reprise : une tâche « en cours » d'un autre processus est déclarée interrompue
    p = Path(ws.path) / R.DIR / "job.json"
    p.write_text(json.dumps({"job_id": "dead", "state": CJ.RUNNING, "pid": -1}), encoding="utf-8")
    assert CJ.status(ws)["state"] == CJ.INTERRUPTED
    p.write_text("{tronqué", encoding="utf-8")
    assert CJ.status(ws)["state"] == CJ.INTERRUPTED


def test_background_compute_over_http(computed):  # noqa: F811
    c, sid = computed["client"], computed["sid"]
    r = c.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={"background": True})
    assert r.status_code == 202, r.text
    for _ in range(600):
        st = c.get(f"/api/spaces/{sid}/inventory/recommendations/job").json()["job"]
        if st["state"] != CJ.RUNNING:
            break
        time.sleep(0.1)
    assert st["state"] == CJ.DONE and st["progress"] == 1.0 and st["set_id"], st
    assert st["error"] is None


def test_same_day_recompute_never_hides_the_user_answer():
    """Recette L10-F (capture du suivi) : après un recalcul du même jour, la réponse « suivie » et le rapprochement
    saisis sur la première décision disparaissaient (« Sans réponse »). La décision répondue prime ; sinon la plus
    récente ; un seul décompte par série et par jour."""
    from src.inventory import followup as F
    d1 = {"decision_id": "a" * 20, "series_key": "M1 / 007", "decision_date": "2025-08-23",
          "computed_at": "2026-12-28T01:00:00+00:00", "store_id": "M1", "product_id": "007"}
    d2 = dict(d1, decision_id="b" * 20, computed_at="2026-12-28T02:00:00+00:00")
    ev = [{"type": "retour", "decision_id": "a" * 20}]
    for order in ([d1, d2], [d2, d1]):
        pop = F.population(order, None, None, {}, F.answered_ids(ev))
        assert [d["decision_id"] for d in pop["decisions"]] == ["a" * 20] and pop["recalculs_meme_jour"] == 1
        assert [d["decision_id"] for d in F.population(order, None, None, {})["decisions"]] == ["b" * 20]
    link = [{"type": "rapprochement", "decision_id": "a" * 20}]
    assert F.population([d2, d1], None, None, {}, F.answered_ids(link))["decisions"][0]["decision_id"] == "a" * 20
    both = ev + [{"type": "retour", "decision_id": "b" * 20}]
    assert F.population([d1, d2], None, None, {}, F.answered_ids(both))["decisions"][0]["decision_id"] == "b" * 20

"""M03-L08 (ING-34) — caractères invalides et identifiants exacts, par HTTP, sur tous les parcours.

Constat (SHA de départ 8ddd3d8) : pandas range les chaînes dans des tables de hachage de chaînes C ; un texte y est
coupé à son premier NUL. « M1\\x00 » et « M1 » étaient confondus par `groupby` : une série disparaissait sans
diagnostic (2 lignes reçues, 1 acceptée, quantité perdue). Python >= 3.11 ne refuse plus le NUL dans `csv`.
Attendu : refus explicite à l'entrée (CSV, ZIP, aperçu, assemblage, import, import incrémental), version active
inchangée ; et conservation EXACTE des identifiants Unicode et des zéros initiaux jusqu'à la version publiée.
Comptes, organisations et fichiers synthétiques uniquement."""
from __future__ import annotations

import io
import zipfile

import pandas as pd
import pytest

PAD = "".join(f"2024-01-{d:02d},M1,A1,{d}\n" for d in range(1, 29)) * 8      # > 4 096 octets avant le NUL


@pytest.fixture(scope="module")
def client(authenticated_client_factory):
    from src.serve import service
    from src.serve.api import app
    service.invalidate()
    return authenticated_client_factory(app)


def _space(client, org, name):
    r = client.post("/api/spaces", json={"name": name, "organization_id": org})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _upload(client, sid, name, data, mime="text/csv"):
    return client.post(f"/api/spaces/{sid}/upload", files={"file": (name, data, mime)})


def _import(client, sid, up):
    u = up.json()
    return client.post(f"/api/spaces/{sid}/import", json={"upload_id": u["upload_id"], "mapping": u["mapping"],
                                                          "missing_days": "zero", "holidays": "none"})


def _active(sid) -> pd.DataFrame:
    from src.workspace.store import get_workspace
    ws = get_workspace(sid)
    return pd.concat([pd.read_csv(ws.path / "data" / "original" / f"{s}.csv", dtype=str, keep_default_na=False)
                      for s in ("train", "validation", "test")], ignore_index=True)


def _current(client, sid):
    r = client.get(f"/api/spaces/{sid}/versions")
    assert r.status_code == 200, r.text
    return r.json()["current"]


def _refused(r, *words):
    assert r.status_code in (400, 413, 422), (r.status_code, r.text[:300])
    text = r.text
    assert "Traceback" not in text and "workspaces" not in text
    assert any(w in text for w in words), text[:400]


def _sales(stores=("M1", "M2"), days=170) -> str:
    rows = [f"{d.strftime('%Y-%m-%d')},{s},A1,{(d.dayofyear + len(s)) % 5 + 1}"
            for d in pd.date_range("2024-01-01", periods=days) for s in stores]
    return "Date,Magasin,Article,Qte\n" + "\n".join(rows) + "\n"


def test_csv_with_a_nul_is_refused_at_preview(client, security_account):
    sid = _space(client, security_account["organization_id"], "L08 NUL CSV")
    data = ("Date,Magasin,Article,Qte\n" + PAD + "2024-02-01,M1\x00,A1,2\n").encode("utf-8")
    _refused(_upload(client, sid, "ventes.csv", data), "caractère nul")
    assert _current(client, sid) is None                                    # rien publié


def test_nul_in_the_first_bytes_is_refused_with_its_line(client, security_account):
    """Un octet nul dans les 4 096 premiers octets est vu par la détection d'encodage (refus « binaire ») : le
    message donne aussi sa ligne (recette HTTP L08)."""
    sid = _space(client, security_account["organization_id"], "L08 NUL début")
    data = "Date,Magasin,Article,Qte\n2024-01-01,M1,A1,2\n2024-01-02,M1\x00,A1,3\n".encode("utf-8")
    r = _upload(client, sid, "ventes.csv", data)
    _refused(r, "caractère nul")
    assert "ligne 3" in r.text
    assert _current(client, sid) is None


def _set_aside_explicitly(r, name):
    """Politique L05 des dépôts multiples : un fichier illisible est écarté AVEC une note explicite (nom, ligne,
    cause) ; les autres sont assemblés. Jamais de fusion d'identifiants, jamais de silence."""
    assert r.status_code == 200, r.text[:300]
    asm = r.json()["assembly"]
    note = next(n for n in asm["notes"] if name in n)
    assert "caractère nul" in note and "ligne" in note
    assert all(t["name"].split(" › ")[-1] != name for t in asm["tables"])
    assert "M1\x00" not in r.text and "\\u0000" not in r.text


def test_zip_member_with_a_nul_is_set_aside_with_an_explicit_note(client, security_account):
    sid = _space(client, security_account["organization_id"], "L08 NUL ZIP")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("2023.csv", _sales())
        z.writestr("2024.csv", "Date,Magasin,Article,Qte\n" + PAD + "2024-02-01,M1\x00,A1,2\n")
    _set_aside_explicitly(_upload(client, sid, "ventes.zip", buf.getvalue(), "application/zip"), "2024.csv")


def test_zip_with_only_a_nul_member_is_refused(client, security_account):
    sid = _space(client, security_account["organization_id"], "L08 NUL ZIP seul")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("2024.csv", "Date,Magasin,Article,Qte\n" + PAD + "2024-02-01,M1\x00,A1,2\n")
    _refused(_upload(client, sid, "ventes.zip", buf.getvalue(), "application/zip"), "caractère nul", "octet 0")
    assert _current(client, sid) is None


def test_forged_xlsx_with_a_nul_entity_is_a_controlled_refusal(client, security_account):
    from openpyxl import Workbook
    sid = _space(client, security_account["organization_id"], "L08 NUL XLSX")
    wb = Workbook()
    ws = wb.active
    ws.append(["Date", "Magasin", "Article", "Qte"])
    ws.append(["2024-01-01", "M1ZZNULZZ", "A1", 1])
    raw = io.BytesIO()
    wb.save(raw)
    forged = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw.getvalue())) as zin, zipfile.ZipFile(forged, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            zout.writestr(item, zin.read(item.filename).replace(b"ZZNULZZ", b"&#0;"))
    r = _upload(client, sid, "ventes.xlsx", forged.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    assert r.status_code in (400, 413, 415, 422), (r.status_code, r.text[:300])   # jamais 500, jamais accepté
    assert "Traceback" not in r.text and _current(client, sid) is None


def test_xlsx_escape_sequence_stays_a_distinct_literal_identifier(client, security_account):
    """openpyxl ne décode pas « _x0000_ » dans une cellule : le code reste un texte distinct de « M1 »."""
    from openpyxl import Workbook
    sid = _space(client, security_account["organization_id"], "L08 XLSX litteral")
    wb = Workbook()
    ws = wb.active
    ws.append(["Date", "Magasin", "Article", "Qte"])
    for d in pd.date_range("2024-01-01", periods=170):
        ws.append([d.strftime("%Y-%m-%d"), "M1", "A1", 1])
        ws.append([d.strftime("%Y-%m-%d"), "M1_x0000_", "A1", 2])
    buf = io.BytesIO()
    wb.save(buf)
    up = _upload(client, sid, "ventes.xlsx", buf.getvalue(),
                 "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    assert up.status_code == 200, up.text
    r = _import(client, sid, up)
    assert r.status_code == 200, r.text
    active = _active(sid)
    assert set(active["store_id"]) == {"M1", "M1_x0000_"}                  # deux séries, aucune fusion
    assert pd.to_numeric(active["quantity"]).sum() == 170 * 3


def test_multi_file_assembly_sets_a_nul_file_aside_explicitly(client, security_account):
    sid = _space(client, security_account["organization_id"], "L08 NUL assemblage")
    files = [("files", ("2023.csv", _sales().encode("utf-8"), "text/csv")),
             ("files", ("2024.csv", ("Date,Magasin,Article,Qte\n" + PAD + "2024-02-01,M1\x00,A1,2\n").encode("utf-8"),
                        "text/csv"))]
    _set_aside_explicitly(client.post(f"/api/spaces/{sid}/upload", files=files), "2024.csv")


def test_incremental_deposit_with_a_nul_leaves_the_active_version_untouched(client, security_account):
    sid = _space(client, security_account["organization_id"], "L08 NUL incremental")
    first = _import(client, sid, _upload(client, sid, "v1.csv", _sales().encode("utf-8")))
    assert first.status_code == 200, first.text
    before = _current(client, sid)
    total = pd.to_numeric(_active(sid)["quantity"]).sum()
    data = ("Date,Magasin,Article,Qte\n" + PAD.replace("2024-01", "2024-07") + "2024-08-01,M1\x00,A1,2\n")
    _refused(_upload(client, sid, "v2.csv", data.encode("utf-8")), "caractère nul")
    assert _current(client, sid) == before and pd.to_numeric(_active(sid)["quantity"]).sum() == total


@pytest.mark.parametrize("bad", ["M\x1f1", "M\x011", "M\x7f1", "M1\x1f", "\x1cM1", "M1\x0b", "M1\x85", "M\x901"])
def test_invisible_control_characters_in_identifiers_are_refused(bad):
    """\\x1f est le séparateur interne des empreintes série × mois : (« a\\x1fb », « c ») et (« a », « b\\x1fc »)
    auraient la même clé. Refus explicite à la normalisation (tables déposées par programme ou par fichier)."""
    from src.ingestion.diagnostics import DataValidationError
    from src.workspace import ingest
    mapping = {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
               "price": None, "on_promo": None, "stock": None}
    raw = pd.DataFrame({"Date": ["2024-01-01", "2024-01-02"], "Magasin": [bad, "M2"], "Article": ["A", "A"],
                        "Qte": ["1", "2"]})
    with pytest.raises(DataValidationError) as exc:
        ingest.normalize(raw, mapping, "zero")
    assert "contrôle" in str(exc.value) or "nul" in str(exc.value)


def test_edge_control_character_never_merges_silently_with_the_visible_code():
    """Avant L08 : « M1\\x1f » (séparateur invisible en fin de cellule) était retiré par `str.strip()` et ses
    ventes additionnées à celles de « M1 », sans message. Désormais : refus explicite."""
    from src.ingestion.diagnostics import DataValidationError
    from src.workspace import ingest
    mapping = {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
               "price": None, "on_promo": None, "stock": None}
    raw = pd.DataFrame({"Date": ["2024-01-01", "2024-01-01"], "Magasin": ["M1", "M1\x1f"], "Article": ["A", "A"],
                        "Qte": ["2", "3"]})
    with pytest.raises(DataValidationError, match="contrôle invisible"):
        ingest.normalize(raw, mapping, "zero")


def test_edge_whitespace_controls_are_still_trimmed_as_before():
    from src.workspace import ingest
    mapping = {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
               "price": None, "on_promo": None, "stock": None}
    raw = pd.DataFrame({"Date": ["2024-01-01"], "Magasin": ["M1\t"], "Article": ["\nA"], "Qte": ["1"]})
    df, _ = ingest.normalize(raw, mapping, "zero")
    assert df["store_id"].tolist() == ["M1"] and df["product_id"].tolist() == ["A"]


def test_unicode_identifiers_and_leading_zeros_are_published_exactly(client, security_account):
    sid = _space(client, security_account["organization_id"], "L08 identifiants exacts")
    stores = ["007", "07", "7", "Épicerie ü", "E\u0301picerie", "Ω-7", "ｆｕｌｌ", "東京"]
    rows = [f"{d.strftime('%Y-%m-%d')};{s};00042;{i + 1}" for d in pd.date_range("2024-01-01", periods=170)
            for i, s in enumerate(stores)]
    data = ("Date;Magasin;Article;Qte\n" + "\n".join(rows) + "\n").encode("utf-8")
    up = _upload(client, sid, "ventes.csv", data)
    assert up.status_code == 200, up.text
    r = _import(client, sid, up)
    assert r.status_code == 200, r.text
    active = _active(sid)
    assert sorted(set(active["store_id"])) == sorted(stores)              # rien de traduit, rien de fusionné
    assert set(active["product_id"]) == {"00042"}
    per = active.assign(q=pd.to_numeric(active["quantity"])).groupby("store_id")["q"].sum()
    assert {s: per[s] for s in stores} == {s: 170 * (i + 1) for i, s in enumerate(stores)}

"""Assemblage de plusieurs fichiers d'entreprise (ventes, stock, catalogue, promotions)."""
import io
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.workspace.assemble import ImportLimitError, assemble, guess_columns, read_tables

STORES, PRODUCTS = ["LYON", "PARIS"], {"A01": "Baguette", "B02": "Croissant", "C03": "Café moulu"}


def _sales(start, end, seed=0):
    rng = np.random.default_rng(seed)
    rows = [(d, s, p, int(rng.poisson(20)), 1.5) for d in pd.date_range(start, end) for s in STORES for p in PRODUCTS]
    return pd.DataFrame(rows, columns=["Date vente", "Magasin", "Code article", "Qté vendue", "Prix unitaire"])


def _csv(df, sep=";", enc="cp1252"):
    out = df.copy()
    out["Date vente"] = out["Date vente"].dt.strftime("%d/%m/%Y")
    out["Prix unitaire"] = out["Prix unitaire"].map(lambda x: f"{x:.2f}".replace(".", ","))
    return out.to_csv(sep=sep, index=False).encode(enc)


def _xlsx(sheets, title=None):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, df in sheets.items():
            start = 2 if title else 0
            df.to_excel(w, sheet_name=name, index=False, startrow=start)
            if title:
                w.sheets[name].cell(row=1, column=1, value=title)
    return buf.getvalue()


@pytest.fixture(scope="module")
def bundle():
    """Export réaliste : ventes 2024 et 2025 qui se recouvrent en décembre (mêmes chiffres),
    stock hebdomadaire dans un classeur avec titre, catalogue, promotions par période, ZIP."""
    full = _sales("2024-01-01", "2025-06-30")
    v24 = full[full["Date vente"] <= "2024-12-31"]
    v25 = full[full["Date vente"] >= "2024-12-01"]                   # décembre en double
    mondays = full[full["Date vente"].dt.dayofweek == 0]
    stock = mondays.rename(columns={"Date vente": "Date"})[["Date", "Magasin", "Code article"]].assign(Stock=7)
    cat = pd.DataFrame({"Code article": list(PRODUCTS), "Libellé": list(PRODUCTS.values()), "Prix": [1.2, 1.1, 4.5]})
    promo = pd.DataFrame({"Code article": ["B02"], "Magasin": ["PARIS"], "Date début": ["01/03/2024"],
                          "Date fin": ["10/03/2024"], "Remise": ["20%"]})
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as z:
        z.writestr("export/ventes_2024.csv", _csv(v24))
        z.writestr("export/ventes_2025.csv", _csv(v25, sep=",", enc="utf-8"))
        z.writestr("export/stock.xlsx", _xlsx({"Inventaire": stock}, title="Inventaire hebdomadaire — édité le 01/07"))
        z.writestr("export/articles.csv", cat.to_csv(sep=";", index=False).encode("cp1252"))
        z.writestr("export/promos.csv", promo.to_csv(sep=";", index=False).encode())
        z.writestr("export/notice.pdf", b"%PDF-1.4")
        z.writestr("__MACOSX/._ventes_2024.csv", b"x")
    tables, notes = read_tables([("export.zip", zbuf.getvalue())])
    return full, tables, notes


def test_roles_are_recognised(bundle):
    _, tables, notes = bundle
    out, report = assemble(tables)
    roles = {t["name"].split("/")[-1]: t["role"] for t in report["tables"]}
    assert roles == {"articles.csv": "catalog", "promos.csv": "promotions", "stock.xlsx": "stock",
                     "ventes_2024.csv": "sales", "ventes_2025.csv": "sales"}
    assert any("notice.pdf" in n for n in notes) and not any("MACOSX" in n for n in notes)
    stock = next(t for t in report["tables"] if t["role"] == "stock")
    assert any("titre" in n for n in stock["notes"])                    # ligne de titre Excel ignorée


def _overlap(report):
    return next(q for q in report["questions"] if q["id"].startswith("sales_overlap:"))


def test_overlap_is_a_decision_then_counted_once(bundle):
    """M03-L05 (ING-12) : deux exports qui se recouvrent en décembre (mêmes chiffres). Rien n'est retiré sans
    décision (le plus récent n'est pas l'autorité) ; la question montre les quantités de chaque fichier ;
    « mêmes ventes exportées deux fois » les compte une fois, et les lignes écartées sont tracées."""
    full, tables, _ = bundle
    dec = full[full["Date vente"].between("2024-12-01", "2024-12-31")]
    out, report = assemble(tables)
    q = _overlap(report)
    assert q["blocking"] and q["id"] in report["blocking"] and q["details"]["identical"]
    assert {"keep_all", "dedupe_identical", "refuse"} <= {o["value"] for o in q["options"]}
    assert len(out) == len(full) + len(dec)                            # aucune ligne retirée sans décision
    out, report = assemble(tables, {"decisions": {q["id"]: "dedupe_identical"}})
    assert q["id"] not in report["blocking"] and report["decisions_applied"] == {q["id"]: "dedupe_identical"}
    assert len(out) == len(full)                                       # décembre compté une fois
    assert out["quantity"].sum() == pytest.approx(full["Qté vendue"].sum())
    assert report["set_aside"]["rows"] == len(dec) and report["conservation"]["complete"]
    assert report["period"] == ["2024-01-01", "2025-06-30"]


def _answer_dates(tables, order="day_first"):
    """Dates ambiguës (jour et mois ≤ 12) : la question est posée et bloque ; on y répond comme l'utilisateur."""
    _, report = assemble(tables)
    asked = {q["id"]: order for q in report["questions"] if q.get("kind") == "date"}
    assert set(asked) <= set(report["blocking"])
    return {"confirm": asked}


def test_joins(bundle):
    _, tables, _ = bundle
    ov = _answer_dates(tables)
    ov["decisions"] = {_overlap(assemble(tables)[1])["id"]: "dedupe_identical"}
    out, report = assemble(tables, ov)
    # M03-L05 : les codes restent les identifiants ; les libellés du catalogue ne servent qu'à l'affichage
    assert set(out["product_id"]) == set(PRODUCTS)
    assert report["labels"]["products"] == PRODUCTS
    assert out["price"].eq(1.5).all()                                  # prix des ventes gardé, pas le catalogue
    d = pd.to_datetime(out["date"])
    assert out.loc[d.dt.dayofweek == 0, "stock"].eq(7).all()           # inventaires du lundi
    assert out.loc[d.dt.dayofweek != 0, "stock"].isna().all()          # pas de stock inventé entre deux relevés
    promo = (out["product_id"] == "B02") & (out["store_id"] == "PARIS") & d.between("2024-03-01", "2024-03-10")
    assert out.loc[promo, "on_promo"].eq(1).all() and out.loc[~promo, "on_promo"].eq(0).all()


def test_overrides_change_role(bundle):
    _, tables, _ = bundle
    stock_id = next(t.id for t in tables if "stock" in t.name)
    out, report = assemble(tables, {"roles": {stock_id: "other"}})
    assert "stock" not in out.columns


def test_one_file_per_store_is_a_decision():
    """Deux fichiers sans colonne magasin, mêmes jours, chiffres différents. M03-L05 : aucun magasin n'est
    déduit du nom de fichier sans confirmation ; la question est bloquante et sans réponse par défaut."""
    a, b = (_sales("2024-01-01", "2024-06-30", seed=k).query("Magasin == 'LYON'").drop(columns="Magasin")
            for k in (1, 2))
    tables, _ = read_tables([("ventes_lyon.csv", _csv(a)), ("ventes_paris.csv", _csv(b))])
    out, report = assemble(tables)
    q = _overlap(report)
    assert q["blocking"] and q["value"] is None and "split_stores" in {o["value"] for o in q["options"]}
    assert "store_id" not in out.columns and len(out) == len(a) + len(b)   # rien inventé, rien retiré
    out1, r1 = assemble(tables, {"decisions": {q["id"]: "split_stores"}})
    assert set(out1["store_id"]) == {"ventes_lyon", "ventes_paris"} and len(out1) == len(a) + len(b)
    assert not r1["blocking"]
    lyon = next(o["value"] for o in q["options"] if o["label"].endswith("« ventes_lyon.csv »"))
    out2, r2 = assemble(tables, {"decisions": {q["id"]: lyon}})       # garder un fichier sur les jours communs
    assert "store_id" not in out2.columns and len(out2) == len(a) and r2["set_aside"]["rows"] == len(b)


def test_wide_excel_is_unpivoted():
    days = pd.date_range("2024-01-01", periods=10)
    wide = pd.DataFrame({"Article": ["Baguette", "Croissant"], **{d.strftime("%d/%m/%Y"): [5, 3] for d in days}})
    tables, _ = read_tables([("ventes_janvier.xlsx", _xlsx({"Feuil1": wide}))])
    out, report = assemble(tables)
    assert report["tables"][0]["role"] == "sales" and len(out) == 20 and out["quantity"].sum() == 80


def test_column_guess_prefers_exact_period_names():
    df = pd.DataFrame({"Date début": ["01/03/2024"] * 5, "Date fin": ["05/03/2024"] * 5, "Produit": list("abcde")})
    g = guess_columns(df)
    assert g["start"] == "Date début" and g["end"] == "Date fin" and g["date"] is None


def test_suspicious_zip_rejected():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("ventes.csv", b"0" * (60 * 1024 ** 2))
    with pytest.raises(ValueError, match="suspect"):
        read_tables([("bombe.zip", buf.getvalue())])


def test_archive_budgets_cover_multiple_zip_and_excel_inputs(monkeypatch):
    from src.workspace import assemble as assembly

    first, second = io.BytesIO(), io.BytesIO()
    with zipfile.ZipFile(first, "w") as archive:
        archive.writestr("one.csv", b"a,b\n1,2\n")
    with zipfile.ZipFile(second, "w") as archive:
        archive.writestr("two.csv", b"a,b\n3,4\n")
    monkeypatch.setattr(assembly, "MAX_UNZIPPED", 12)
    with pytest.raises(ValueError, match="cumulée"):
        read_tables([("first.zip", first.getvalue()), ("second.zip", second.getvalue())])

    monkeypatch.setattr(assembly, "MAX_UNZIPPED", 8 * 1024 ** 2)
    monkeypatch.setattr(assembly, "MAX_ARCHIVE_ENTRIES", 1)
    with pytest.raises(ValueError, match="entrées"):
        read_tables([("entries-a.zip", first.getvalue()), ("entries-b.zip", second.getvalue())])

    monkeypatch.setattr(assembly, "MAX_ARCHIVE_ENTRIES", 10_000)
    monkeypatch.setattr(assembly, "MAX_UNZIPPED", 1)
    with pytest.raises(ValueError, match="décompressés"):
        read_tables([("workbook.xlsx", _xlsx({"Sales": pd.DataFrame({"A": [1], "B": [2]})}))])


def test_csv_shape_limits_fail_the_whole_deposit(monkeypatch):
    from src.workspace import assemble as assembly

    monkeypatch.setattr(assembly, "MAX_IMPORT_ROWS", 2)
    with pytest.raises(assembly.ImportLimitError, match="lignes"):
        read_tables([("sales.csv", b"date,product,quantity\n2024-01-01,A,1\n2024-01-02,A,2\n")])

    monkeypatch.setattr(assembly, "MAX_IMPORT_ROWS", 100)
    monkeypatch.setattr(assembly, "MAX_IMPORT_COLUMNS", 2)
    with pytest.raises(assembly.ImportLimitError, match="colonnes"):
        read_tables([("wide.csv", b"date,product,quantity\n2024-01-01,A,1\n")])


def test_csv_at_synthetic_cell_limit_passes_and_over_limit_fails(monkeypatch):
    from src.workspace import assemble as assembly

    csv_data = b"date,product,quantity\n2024-01-01,A,1\n2024-01-02,B,2\n"
    monkeypatch.setattr(assembly, "MAX_IMPORT_ROWS", 10)
    monkeypatch.setattr(assembly, "MAX_IMPORT_COLUMNS", 3)
    monkeypatch.setattr(assembly, "MAX_IMPORT_CELLS", 9)
    tables, _ = read_tables([("near-limit.csv", csv_data)])
    assert len(tables) == 1

    monkeypatch.setattr(assembly, "MAX_IMPORT_CELLS", 8)
    with pytest.raises(ImportLimitError, match="cellules") as error:
        read_tables([("over-limit.csv", csv_data)])
    assert "limite autorisée de 8 cellules renseignées" in str(error.value)
    assert "au moins 9 détectées" in str(error.value)
    assert "les données précédentes ne sont pas modifiées" in str(error.value)


def test_malformed_zip_is_rejected():
    with pytest.raises(ValueError, match="archive ZIP lisible"):
        read_tables([("broken.zip", b"not a zip file")])


def test_failed_archive_expansion_cleans_temporary_files(monkeypatch, tmp_path):
    from src.workspace import assemble as assembly

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("sales.csv", b"date,product,quantity\n2024-01-01,A,1\n")
    monkeypatch.setattr(assembly, "MAX_TEMP_BYTES", 1)
    temporary_roots = []
    original_temporary_directory = assembly.tempfile.TemporaryDirectory

    def tracked_temporary_directory(*args, **kwargs):
        kwargs["dir"] = tmp_path
        directory = original_temporary_directory(*args, **kwargs)
        temporary_roots.append(Path(directory.name))
        return directory

    monkeypatch.setattr(assembly.tempfile, "TemporaryDirectory", tracked_temporary_directory)
    with pytest.raises(ValueError, match="plafond temporaire"):
        read_tables([("cleanup.zip", archive.getvalue())])
    assert temporary_roots and all(not path.exists() for path in temporary_roots)


def test_actual_xlsx_rows_are_checked_when_declared_dimension_is_too_small(monkeypatch):
    raw = _xlsx({"Sales": pd.DataFrame({"Date": ["2024-01-01", "2024-01-02"],
                                        "Product": ["A", "B"], "Quantity": [1, 2]})})
    source, rewritten = io.BytesIO(raw), io.BytesIO()
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(rewritten, "w") as output:
        for item in original.infolist():
            content = original.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                worksheet_start = b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                assert content.startswith(worksheet_start)
                content = content.replace(worksheet_start,
                                          worksheet_start + b'<dimension ref="A1:A1"/>', 1)
            output.writestr(item, content)
    monkeypatch.setattr("src.workspace.assemble.MAX_IMPORT_ROWS", 2)
    with pytest.raises(ImportLimitError, match="lignes"):
        read_tables([("misreported.xlsx", rewritten.getvalue())])


def test_xlsx_without_declared_dimension_is_readable():
    from openpyxl import Workbook

    raw = io.BytesIO()
    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("Sales")
    sheet.append(["Date", "Product", "Quantity"])
    sheet.append(["2024-01-01", "A", 1])
    workbook.save(raw)
    tables, _ = read_tables([("missing-dimension.xlsx", raw.getvalue())])
    assert len(tables) == 1
    assert len(tables[0].df) == 1


def test_archive_path_traversal_is_rejected():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("../outside.csv", b"a,b\n1,2\n")
    with pytest.raises(ValueError, match="chemin d'archive interdit"):
        read_tables([("unsafe.zip", buf.getvalue())])


def test_no_sales_file_is_explained():
    tables, _ = read_tables([("articles.csv", b"Code;Libelle\nA;Pain\nB;Lait\n")])
    with pytest.raises(ValueError, match="Aucun fichier de ventes"):
        assemble(tables)


def test_thousands_of_daily_files_in_a_zip():
    """Un fichier par jour et par magasin sur 4 ans : 2 922 fichiers, sans limite de nombre."""
    import time
    days = pd.date_range("2021-01-01", "2024-12-31")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for d in days:
            for s in STORES:
                body = "Date;Magasin;Article;Qte\n" + "".join(f"{d:%d/%m/%Y};{s};{p};3\n" for p in PRODUCTS)
                z.writestr(f"caisse/{s}/ventes_{d:%Y-%m-%d}.csv", body)
    t0 = time.time()
    tables, notes = read_tables([("caisse.zip", buf.getvalue())])
    out, report = assemble(tables)
    # fichiers d'un seul jour ≤ 12 : ambigus chacun ; UNE question pour la famille (pas une par fichier)
    dq = [q for q in report["questions"] if q.get("kind") == "date"]
    assert len(dq) == 1 and len(dq[0]["sources"]) > 100
    out, report = assemble(tables, {"confirm": {dq[0]["id"]: "day_first"}})
    assert not report["blocking"]
    assert len(tables) == len(days) * 2 and len(out) == len(days) * 2 * 3
    assert len({t["group"] for t in report["tables"]}) == 1                # une seule ligne à l'écran
    assert time.time() - t0 < 120


def test_sales_without_store_are_not_assigned_an_invented_store():
    """M03-L04 : un fichier sans magasin mêlé à des fichiers avec magasin n'est plus versé dans un magasin
    « MAGASIN » inventé ; ses lignes restent sans magasin et l'import les met en quarantaine (décision)."""
    from src.workspace import ingest as ing
    with_store = _sales("2024-01-01", "2024-06-30", seed=1)
    without = _sales("2024-07-01", "2024-07-31", seed=2).query("Magasin == 'LYON'").drop(columns="Magasin")
    tables, _ = read_tables([("ventes_s1.csv", _csv(with_store)), ("ventes_juillet.csv", _csv(without))])
    out, report = assemble(tables)
    assert "MAGASIN" not in set(out["store_id"].dropna())
    assert out["store_id"].isna().sum() == len(without)
    assert any("sans magasin" in f["text"] for f in report["findings"])
    mapping = {k: k for k in ("date", "store_id", "product_id", "quantity", "price") if k in out.columns}
    with pytest.raises(ing.QualityDecisionRequired) as err:
        ing.normalize(out, mapping)
    rep = err.value.report
    assert rep["counts"]["quarantined"] == len(without)
    assert any(a["rule_id"] == "identifiers.missing_store_id" for a in rep["anomalies"])


def test_catalog_price_is_not_copied_onto_history():
    """ING-19 (M03-L04) : le prix d'un catalogue est un prix actuel ; il n'est pas recopié sur le passé."""
    sales = _sales("2024-01-01", "2024-03-31", seed=3).drop(columns="Prix unitaire")
    cat = pd.DataFrame({"Code article": list(PRODUCTS), "Désignation": list(PRODUCTS.values()),
                        "Prix de vente": [1.1, 1.3, 4.9]})
    tables, _ = read_tables([("ventes.csv", _csv(sales.assign(**{"Prix unitaire": 0.0})).replace(b";0,00", b";")),
                             ("catalogue.csv", cat.to_csv(sep=";", index=False).encode("cp1252"))])
    out, report = assemble(tables, _answer_dates(tables))
    assert "price" not in out.columns or out["price"].isna().all()
    assert any("prix actuels" in f["text"] for f in report["findings"])

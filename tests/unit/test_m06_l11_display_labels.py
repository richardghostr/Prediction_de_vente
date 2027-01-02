"""M06-L11 §2.2 — libellés d'affichage lus dans `labels.json` (version de données pointée) : jamais inventés."""
from __future__ import annotations

import json

from src.workspace.display_labels import display_labels


def _write(tmp_path, doc):
    (tmp_path / "labels.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")


def test_labels_from_sales_file_with_exact_codes(tmp_path):
    _write(tmp_path, {"stores": {"LIL": "Lille Centre", "007": "Magasin zéro-zéro-sept"},
                      "products": {"007": "Café moulu 250 g", "ÉPI-1": "Épices « douces »"}})
    assert display_labels(tmp_path, "LIL", "007") == {"store_label": "Lille Centre", "product_label": "Café moulu 250 g",
                                                      "store_label_unique": True, "source": "fichier de ventes"}
    assert display_labels(tmp_path, "007", "ÉPI-1")["product_label"] == "Épices « douces »"   # zéros, Unicode
    assert display_labels(tmp_path, "7", "7")["store_label"] is None                         # « 7 » ≠ « 007 »


def test_homonymous_stores_are_flagged_not_merged(tmp_path):
    _write(tmp_path, {"stores": {"A1": "Centre", "B2": "Centre", "C3": " "}, "products": {}})
    a = display_labels(tmp_path, "A1", "X")
    assert a["store_label"] == "Centre" and a["store_label_unique"] is False
    assert display_labels(tmp_path, "C3", "X")["store_label"] is None                          # vide = absent


def test_missing_or_unreadable_file_gives_no_label(tmp_path):
    assert display_labels(tmp_path, "S", "P") == {"store_label": None, "product_label": None,
                                                  "store_label_unique": None, "source": None}
    (tmp_path / "labels.json").write_text("{pas du json", encoding="utf-8")
    assert display_labels(tmp_path, "S", "P")["product_label"] is None

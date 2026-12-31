"""M06-L08 (§15) : les modèles de fichiers téléchargeables passent dans les VRAIS lecteurs et contrôles.

Ventes : lecteur unifié M03 (`reader.scan_csv`) et moteur de correspondance M03 (`mapping.propose_frame`).
Inventaire : correspondance M05 (`inventory.mapping.propose`) puis validation complète du contrat
(`inventory.store.prepare`, sans rien écrire). Aucun fichier n'est publié dans un espace."""
from pathlib import Path

import pandas as pd
import pytest

EX = Path(__file__).resolve().parents[2] / "src" / "web" / "assets" / "exemples"
INVENTORY = {"inventaire_releves.csv": "stock_snapshot", "commandes_fournisseur.csv": "purchase_order_line",
             "receptions.csv": "receipt", "delais_fournisseur.csv": "lead_time",
             "contraintes_commande.csv": "order_constraint"}
SALES = ["ventes_simple.csv", "ventes_multi_magasins_prix.csv", "ventes_demo_200_jours.csv"]


@pytest.mark.parametrize("name", SALES)
def test_ventes_lues_par_le_lecteur_m03_et_reconnues(name):
    from src.ingestion import mapping as M
    from src.ingestion import reader as R
    path = EX / name
    prof, df = R.scan_csv(path, name=name)                                     # tableau entier, texte brut
    assert len(df) == sum(1 for _ in path.open(encoding="utf-8-sig")) - 1      # aucune ligne perdue
    proposal, _ = M.propose_frame(df)
    fields = {k for k, v in proposal.fields.items() if v.get("column")}
    assert {"date", "product_id", "quantity"} <= fields, proposal.fields
    if "magasin" in df.columns:
        assert "store_id" in fields
    assert df["produit"].astype(str).str.startswith("000123").any()            # zéros initiaux conservés


@pytest.mark.parametrize("name,kind", sorted(INVENTORY.items()))
def test_inventaire_valide_par_le_contrat_m05(name, kind):
    from src.inventory import contract as C
    from src.inventory import mapping as IM
    from src.inventory import store as ST
    raw = pd.read_csv(EX / name, sep=";", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    prop = IM.propose(raw.columns, kind)
    mapping = {p["column"]: p["field"] for p in prop}
    assert len(set(mapping.values())) == len(mapping)                           # aucune colonne en double
    v = ST.prepare(kind, raw, mapping, "org-exemple", "fichier")
    rejected = [i for i in v.issues if i["level"] == C.REJECTED]
    assert not rejected, rejected
    assert len(v.accepted) == len(raw)


def test_ventes_simple_trop_courte_pour_un_entrainement_est_annoncee():
    """Le petit modèle n'a pas l'historique minimal : l'interface le dit (catalogue des exemples)."""
    from src.serve.data_view import EXAMPLES
    small = next(e for e in EXAMPLES if e["file"] == "ventes_simple.csv")
    assert small["training"] is False and "historique" in small["note"]
    demo = next(e for e in EXAMPLES if e["file"] == "ventes_demo_200_jours.csv")
    assert demo["training"] is True
    for e in EXAMPLES:
        assert (EX / e["file"]).is_file(), e["file"]

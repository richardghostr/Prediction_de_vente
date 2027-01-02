"""M06-L08 : lectures de présentation du centre de données (contrat `donnees-interface/1`).

Lecture seule. Chaque champ est lu dans un état serveur existant (résumé de l'espace, version active et manifeste,
statut du modèle, autorisation d'entraînement, rapport de qualité M03, manifeste des lots d'inventaire M05) ; rien
n'est recalculé ni déduit au-delà de ce qui est publié. Règles :

- aucun score global de qualité ;
- un domaine non fourni est « absent », jamais « obligatoire » s'il est facultatif ;
- ventes (M03) et inventaire (M05) restent deux chaînes distinctes : aucune version globale unique n'est supposée ;
- aucune donnée brute ni chemin interne n'est exposé.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.serve import service as S
from src.utils.clock import server_today

SCHEMA = "donnees-interface/1"

# Domaines M05 (tables du contrat `horizon.inventory`) : ce qu'ils permettent, tel que documenté par M05.
INVENTORY_DOMAINS = [
    ("stock_snapshot", "Relevés de stock", "projection du stock et situation des produits"),
    ("purchase_order_line", "Commandes fournisseur", "quantités déjà commandées, réceptions attendues"),
    ("receipt", "Réceptions", "réceptions partielles et reste à recevoir"),
    ("lead_time", "Délais fournisseur", "date d'arrivée d'une commande et certaines recommandations"),
    ("order_constraint", "Contraintes de commande", "colis, minimums et multiples de commande"),
    ("calendar", "Calendriers d'ouverture et de livraison", "jours de commande et de réception possibles"),
    ("cost", "Coûts", "seulement certaines analyses économiques simulées"),
    ("perishability", "Péremption", "suivi des lots qui périment"),
    ("item_setting", "Réglages par article", "fournisseur habituel, stock minimal, capacité"),
    ("promotion", "Promotions annoncées", "signalement des recommandations touchées par une promotion"),
]


# Modèles de fichiers SYNTHÉTIQUES (src/web/assets/exemples/, générés par tests/e2e/make_examples_m06_l08.py et
# contrôlés par les vrais lecteurs : tests/unit/test_m06_l08_examples.py). Un modèle n'est pas un jeu d'entraînement :
# `training` indique s'il a l'historique minimal pour préparer des prévisions.
EXAMPLES = [
    {"file": "ventes_simple.csv", "type": "ventes", "label": "Ventes d'un seul magasin", "training": False,
     "note": "14 jours seulement : montre le format, mais l'historique est trop court pour préparer des prévisions."},
    {"file": "ventes_multi_magasins_prix.csv", "type": "ventes", "label": "Ventes de plusieurs magasins, avec prix, unité et devise",
     "training": False, "note": "14 jours : format seulement, historique trop court pour préparer des prévisions."},
    {"file": "ventes_demo_200_jours.csv", "type": "ventes", "label": "Jeu de démonstration complet (200 jours, 2 magasins, 4 produits)",
     "training": True, "note": "Données fictives : permet de suivre tout le premier parcours. À n'importer que dans un espace d'essai."},
    {"file": "inventaire_releves.csv", "type": "stock_snapshot", "label": "Relevés de stock (physique et disponible)",
     "training": False, "note": "Chaque nature de stock est une ligne distincte."},
    {"file": "commandes_fournisseur.csv", "type": "purchase_order_line", "label": "Commandes fournisseur",
     "training": False, "note": "Une quantité annulée vide reste inconnue."},
    {"file": "receptions.csv", "type": "receipt", "label": "Réceptions (dont une réception partielle)", "training": False,
     "note": "Une réception partielle est une ligne."},
    {"file": "delais_fournisseur.csv", "type": "lead_time", "label": "Délais fournisseur", "training": False,
     "note": "Produit vide = délai valable pour tous les produits du fournisseur."},
    {"file": "contraintes_commande.csv", "type": "order_constraint", "label": "Contraintes de commande", "training": False,
     "note": "Une contrainte absente reste inconnue : elle n'est jamais déclarée inexistante."},
]


def _json(path: Path) -> Dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _sales(ctx: S.Ctx, summ: Dict[str, Any]) -> Dict[str, Any]:
    if not summ.get("has_data"):
        return {"status": "absent"}
    st = summ.get("stats") or {}
    kf = set(summ.get("known_future") or [])
    cfg = ctx.cfg
    carried = set(getattr(cfg.data, "carried_forward", None) or []) if cfg is not None else set()
    labels = _json(Path(ctx.ws.path) / "labels.json") if ctx.ws is not None else {}
    units = (labels.get("units") or {}) if isinstance(labels.get("units"), dict) else {}
    end = summ.get("data_end")
    age = None
    if end:
        age = int((pd.Timestamp(server_today()) - pd.Timestamp(end)).days)   # date de référence du serveur (UX-18)
    return {
        "status": "present",
        "period": {"start": summ.get("data_start"), "end": end, "days": st.get("days")},
        "age_days": age,
        "freshness": summ.get("freshness"),
        "n_series": summ.get("n_series"), "n_stores": summ.get("n_stores") or st.get("n_stores"),
        "n_products": st.get("n_products"), "rows": st.get("rows_out"),
        "target": st.get("target"),
        # prix : colonne publiée (au passé) ou planifiée ; jamais déduite d'une valeur
        "price": "present" if ("price" in kf or "price" in carried) else "absent",
        "promotions": "present" if "on_promo" in kf else "absent",
        "stock_column": "present" if summ.get("has_stock") else "absent",
        "units": {"column": bool(units.get("unit_column")), "currency_column": bool(units.get("currency_column"))},
        "excluded_series": len(summ.get("excluded") or []),
        "unreliable_periods": summ.get("unreliable_applied") or 0,
        "rows_quarantined": st.get("rows_quarantined"), "rows_excluded": st.get("rows_excluded"),
    }


def _version(ws_path: Path) -> Dict[str, Any]:
    from src.workspace import dataset_ops, versions
    info = versions.lineage(ws_path)
    cur = info.get("dataset_version_id")
    out: Dict[str, Any] = {"status": info.get("status"), "active": cur, "count": len(versions.version_ids(ws_path))}
    if cur:
        try:
            d = versions.describe(ws_path, cur)
            out.update(published_at=d.get("created_at"), kind=d.get("kind"), rows=d.get("rows"),
                       series=d.get("series"), period=d.get("period"),
                       sources=[s.get("name") for s in d.get("sources") or []][:20])
        except versions.VersionError as exc:
            out["error"] = exc.code
    out["model"] = dataset_ops.model_status(ws_path)
    return out


def _quality(ws_path: Path) -> Dict[str, Any]:
    """Comptes du QualityReport M03 du dernier import publié (gravités et décisions telles que publiées)."""
    doc = _json(ws_path / "data_quality.json")
    if "schema_version" not in doc:
        return {"available": False}
    anomalies = doc.get("anomalies") if isinstance(doc.get("anomalies"), list) else []
    by_sev: Dict[str, int] = {}
    for a in anomalies:
        sev = str(a.get("severity") or "INFO")
        by_sev[sev] = by_sev.get(sev, 0) + 1
    counts = doc.get("counts") or {}
    return {"available": True, "by_severity": by_sev, "anomalies": len(anomalies),
            "blocking": len(doc.get("blocking") or []), "pending": len(doc.get("pending") or []),
            "rows": {k: counts.get(k) for k in ("received", "accepted", "quarantined", "excluded")},
            "period": doc.get("period")}


def _inventory(ws_path: Path) -> List[Dict[str, Any]]:
    from src.inventory import store as ST
    batches = ST.manifest(ws_path).get("batches", [])
    out = []
    for table, label, enables in INVENTORY_DOMAINS:
        b = [x for x in batches if x.get("table") == table]
        out.append({"id": table, "label": label, "enables": enables, "optional": True,
                    "status": "present" if b else "absent", "batches": len(b),
                    "rows": sum(int(x.get("rows") or 0) for x in b),
                    "last_imported_at": max((x.get("imported_at") or "" for x in b), default=None) or None,
                    "manual": sum(1 for x in b if x.get("source") == "saisie")})
    return out


def _next_actions(sales: Dict[str, Any], version: Dict[str, Any], consent: Dict[str, Any],
                  inventory: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Actions nécessaires, dérivées de l'état ; aucune n'est présentée comme faite."""
    acts: List[Dict[str, str]] = []
    if sales.get("status") != "present":
        acts.append({"id": "importer_ventes", "text": "Importer vos ventes : c'est le point de départ."})
        return acts
    ms = (version.get("model") or {}).get("state")
    if not consent.get("granted"):
        acts.append({"id": "autoriser", "text": "Autoriser l'entraînement sur la version active (aucune autorisation n'est transférée d'une version à l'autre)."})
    if ms == "no_model":
        acts.append({"id": "preparer", "text": "Préparer les prévisions : aucun modèle n'a encore été entraîné."})
    elif ms == "different":
        acts.append({"id": "preparer", "text": "Le modèle actif a été entraîné sur une version antérieure de vos données ; préparez à nouveau les prévisions pour en tenir compte."})
    elif ms == "unreadable":
        acts.append({"id": "preparer", "text": "Le modèle en service est illisible : préparez à nouveau les prévisions."})
    if sales.get("price") == "absent":
        acts.append({"id": "prix", "text": "Ajouter les prix (facultatif) : ils permettent de valoriser les ventes."})
    if not any(d["status"] == "present" for d in inventory if d["id"] == "stock_snapshot"):
        acts.append({"id": "stock", "text": "Ajouter des relevés de stock (facultatif) : ils permettent la projection de stock."})
    return acts


def overview(ctx: S.Ctx, consent: Dict[str, Any]) -> Dict[str, Any]:
    """Vue d'ensemble de l'espace. `consent` : statut d'autorisation déjà calculé par la route (organisation)."""
    summ = S.summary(ctx)
    ws_path = Path(ctx.ws.path)
    sales = _sales(ctx, summ)
    version = _version(ws_path) if sales["status"] == "present" or (ws_path / "datasets").exists() else {"status": "none"}
    inventory = _inventory(ws_path)
    quality = _quality(ws_path) if sales["status"] == "present" else {"available": False}
    domains = [{"id": "sales", "label": "Ventes", "status": sales["status"], "optional": False,
                "enables": "analyses des ventes, préparation des prévisions"},
               {"id": "price", "label": "Prix de vente", "status": sales.get("price", "absent"), "optional": True,
                "enables": "valorisation des ventes et des prévisions (chiffre d'affaires)", "within": "sales"},
               {"id": "promotions", "label": "Promotions (historique)", "status": sales.get("promotions", "absent"),
                "optional": True, "enables": "apprentissage de l'effet des promotions, si le modèle les lit", "within": "sales"},
               {"id": "stock_history", "label": "Stock historique (colonne des ventes)",
                "status": sales.get("stock_column", "absent"), "optional": True,
                "enables": "repérer les ruptures passées ; ne remplace pas un relevé de stock", "within": "sales"},
               *inventory]
    run = summ.get("run") or None
    return {
        "schema": SCHEMA, "space": {"id": ctx.id, "name": ctx.name},
        "sales": sales, "version": version, "quality": quality, "consent": {
            "granted": bool(consent.get("granted")), "policy": consent.get("policy"),
            "dataset_version_id": consent.get("dataset_version_id"),
            "needs_initialization": bool(consent.get("needs_initialization"))},
        "model": {"present": bool(run), "selected": (run or {}).get("selected"),
                  "trained_through": (run or {}).get("trained_through"), "created_at": (run or {}).get("created_at")},
        "domains": domains,
        "next_actions": _next_actions(sales, version, consent, inventory),
    }


def compare_versions(ws_path: Path, a: str, b: str) -> Dict[str, Any]:
    """Comparaison DESCRIPTIVE de deux versions de ventes (a = ancienne, b = nouvelle) : produits et magasins
    apparus ou absents, période, jours ajoutés, valeurs modifiées (comparaison exacte clé par clé, M03 `delta`).
    Une valeur n'est dite modifiée que si la comparaison exacte le démontre ; rien n'est réécrit."""
    from src.ingestion import delta
    from src.workspace import versions
    base = versions.diff(ws_path, a, b)

    def table(vid: str) -> pd.DataFrame:
        man = versions.load_manifest(ws_path, vid)
        return delta.read_sales_csv(versions.read_version_file(ws_path, vid, "sales_daily.csv.gz", man))
    ta, tb = table(a), table(b)
    d = delta.compare(ta, tb)
    pa, pb = set(ta["product_id"].astype(str)), set(tb["product_id"].astype(str))
    sa, sb = set(ta["store_id"].astype(str)), set(tb["store_id"].astype(str))
    da, db = set(ta["date"]), set(tb["date"])
    LIMIT = 50
    return {**base,
            "counts": dict(d.counts),
            "products": {"added": sorted(pb - pa)[:LIMIT], "absent": sorted(pa - pb)[:LIMIT],
                         "n_added": len(pb - pa), "n_absent": len(pa - pb)},
            "stores": {"added": sorted(sb - sa)[:LIMIT], "absent": sorted(sa - sb)[:LIMIT]},
            "period": {"from": [str(min(da).date()), str(max(da).date())] if da else None,
                       "to": [str(min(db).date()), str(max(db).date())] if db else None,
                       "dates_added": len(db - da), "dates_absent": len(da - db)},
            "note": ("« Absent » signifie absent de la nouvelle version : ce n'est pas une suppression démontrée de "
                     "vos ventes. Les valeurs modifiées viennent d'une comparaison exacte jour par jour.")}


def _mib(n: int) -> int:
    return int(n // (1024 * 1024))


def import_catalog() -> Dict[str, Any]:
    """Types d'import réellement acceptés par le serveur, avec leurs limites effectives (variables d'environnement
    bornées comprises) et les colonnes du contrat de chaque chaîne. Les chaînes restent DISTINCTES : ventes (M03,
    sessions d'import à états, versions de données) ; inventaire (M05, lots immuables) ; plan promotionnel (M04)."""
    from src.inventory import views as IV
    from src.serve import inventory_api as IA
    from src.serve import web as W
    sales = {
        "id": "ventes", "chain": "M03", "label": "Ventes (historique)",
        "formats": ["CSV", "TXT", "TSV", "XLSX", "XLSM", "ZIP"], "multiple_files": True, "folder": True,
        "max_mib": _mib(W.MAX_UPLOAD),
        "required": ["date de vente (ou période)", "produit", "quantité vendue"],
        "optional": ["magasin (vide si un seul magasin)", "prix unitaire", "promotion", "stock du soir",
                     "nom du produit", "nom du magasin", "unité", "devise", "retours (quantités négatives)"],
        "consequences": ["rien n'est publié avant le récapitulatif et votre confirmation",
                         "une publication crée une nouvelle version de vos ventes ; l'ancienne reste consultable",
                         "le modèle actif n'est pas modifié ; une nouvelle autorisation d'entraînement est nécessaire"],
        "update_rules": ["ajout de jours nouveaux : sans confirmation particulière",
                         "correction de jours déjà importés : jamais implicite, confirmée explicitement",
                         "remplacement complet : jamais implicite, confirmé explicitement",
                         "réimport identique : aucune nouvelle version"],
        "rollback": "retour à une version antérieure, explicite et confirmé (Historique et versions)",
    }
    schema = IV.schema()
    inv = []
    for table, label, enables in INVENTORY_DOMAINS:
        t = schema["tables"].get(table)
        if not t:
            continue
        fields = [f for f in t["fields"] if f["name"] not in ("organization_id", "source")]
        inv.append({"id": table, "chain": "M05", "label": label, "enables": enables,
                    "formats": ["CSV", "TXT", "TSV", "XLSX", "XLSM"], "multiple_files": False, "folder": False,
                    "max_mib": _mib(IA.MAX_INVENTORY_UPLOAD),
                    "required": [f["name"] for f in fields if f.get("required")],
                    "optional": [f["name"] for f in fields if not f.get("required")],
                    "manual_entry": table in (schema.get("manual_tables") or []),
                    "consequences": ["un aperçu précède toute publication",
                                     "chaque lot publié est immuable ; un réimport identique ne crée aucun doublon",
                                     "les recommandations déjà calculées ne sont pas actualisées en silence : elles sont signalées anciennes"],
                    "update_rules": ["une correction est une nouvelle ligne, connue plus tard : l'historique n'est jamais effacé",
                                     "la date de connaissance n'est jamais devinée"]})
    plan = {"id": "plan", "chain": "M04", "label": "Plan promotionnel (événements à venir)",
            "formats": ["CSV", "TXT", "TSV", "XLSX", "XLSM"], "multiple_files": True, "folder": False,
            "max_mib": _mib(W.MAX_UPLOAD), "required": ["date", "produit", "promotion"], "optional": ["magasin"],
            "consequences": ["seules les promotions sont lues ; un prix saisi dans un plan n'est pas utilisé",
                             "une promotion ne change une prévision que si le modèle actif lit les promotions"],
            "update_rules": ["un nouveau plan s'ajoute ; chaque plan déposé peut être retiré"]}
    return {"schema": SCHEMA, "sales": sales, "inventory": inv, "plan": plan, "examples": EXAMPLES,
            "note": ("Ventes et stocks sont importés par deux chaînes distinctes : aucune publication simultanée "
                     "ventes + stocks n'existe.")}

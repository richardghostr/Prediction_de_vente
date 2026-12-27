"""Évaluateur indépendant du simulateur (M05-L07, couche D).

Seul module à lire la vérité synthétique (demande vraie, ventes perdues, attente) produite par `simulate.run`. Chaque
métrique publie son numérateur, son dénominateur et sa nature :

- `synthetique_connue` : calculée sur la vérité du scénario synthétique (jamais disponible sur données réelles) ;
- `estimation` : dépend d'une convention déclarée (par exemple la durée de couverture du surstock) ;
- `hypothese` : coût calculé avec des montants déclarés par le scénario.

Une métrique non calculable (dénominateur nul, coût non déclaré) vaut `None` avec un motif. Aucune addition d'unités
ou de devises différentes : les quantités d'une organisation sont dans son unité, les coûts dans sa devise unique.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np
import pandas as pd

KNOWN, ESTIMATE, HYPOTHESIS = "synthetique_connue", "estimation", "hypothese"


def ratio(num: float, den: float, *, nature: str = KNOWN, unit: Optional[str] = None,
          reason_if_none: str = "denominateur_nul") -> Dict[str, Any]:
    num, den = float(num), float(den)
    if den <= 0:
        return {"valeur": None, "numerateur": num, "denominateur": den, "nature": nature, "unite": unit,
                "motif": reason_if_none}
    return {"valeur": num / den, "numerateur": num, "denominateur": den, "nature": nature, "unite": unit}


def value(v: Optional[float], *, nature: str = KNOWN, unit: Optional[str] = None, reason: Optional[str] = None,
          **extra) -> Dict[str, Any]:
    out = {"valeur": None if v is None else float(v), "nature": nature, "unite": unit, **extra}
    if v is None:
        out["motif"] = reason or "non_calculable"
    return out


def _runs(flags: np.ndarray) -> List[int]:
    out, cur = [], 0
    for f in flags:
        if f:
            cur += 1
        elif cur:
            out.append(cur)
            cur = 0
    if cur:
        out.append(cur)
    return out


def series_metrics(days: pd.DataFrame, lines: pd.DataFrame, *, coverage_days: int, n_days: int,
                   unit: str = "u") -> Dict[str, Any]:
    """Métriques d'un ensemble de séries sur la fenêtre d'évaluation (`in_eval`). `days`, `lines` : sorties de
    `simulate.run`, déjà filtrées sur les séries voulues. `coverage_days` : N jours de demande vraie future au-delà
    desquels le stock est un surstock (convention déclarée)."""
    ev = days[days["in_eval"]]
    opened = ev[ev["open"]]
    dem = float(opened["demand"].sum())
    short = opened["lost"] + opened["backlog_new"]
    so = opened[(opened["demand"] > 0) & (short > 0)]
    total = int((so["served_new"] == 0).sum())
    out: Dict[str, Any] = {
        "series": int(days["key"].nunique()), "jours_evalues": int(ev["day"].nunique()),
        "demande_vraie": value(dem, unit=unit),
        "taux_satisfaction_quantites": ratio(opened["served_new"].sum(), dem, unit="part"),
        "frequence_rupture": ratio(len(so), len(opened), unit="part des jours ouverts"),
        "ruptures_totales": ratio(total, len(opened), unit="part des jours ouverts"),
        "ruptures_partielles": ratio(len(so) - total, len(opened), unit="part des jours ouverts"),
        "ventes_perdues": value(float(opened["lost"].sum()), unit=unit),
        "unites_mises_en_attente": value(float(opened["backlog_new"].sum()), unit=unit),
        "attente_moyenne": ratio(ev["backlog_end"].sum(), len(ev), unit=unit),
        "perimes": value(float(ev["expired"].sum()), unit=unit),
        "demarque": value(float(ev["shrink"].sum()), unit=unit),
    }
    durations, cycles, cyc_ok = [], 0, 0
    over_units, over_days, over_n = 0.0, 0, 0
    for _, g in days.sort_values(["key", "day"]).groupby("key", sort=True):
        ge = g[g["in_eval"]]
        go = ge[ge["open"]]
        durations += _runs(((go["lost"] + go["backlog_new"]) > 0).to_numpy())
        # cycles de réapprovisionnement : d'une réception (incluse) à la suivante (exclue), complets dans la fenêtre
        rec = ge.index[ge["receipts"].to_numpy() > 0]
        flags = ((ge["lost"] + ge["backlog_new"]) > 0).to_numpy()
        pos = {ix: i for i, ix in enumerate(ge.index)}
        for a, b in zip(rec[:-1], rec[1:]):
            cycles += 1
            cyc_ok += int(not flags[pos[a]:pos[b]].any())
        dmd = g["demand"].to_numpy(float)
        phys = g["physical_end"].to_numpy(float)
        dayi = g["day"].to_numpy()
        inev = g["in_eval"].to_numpy()
        csum = np.concatenate([[0.0], np.cumsum(dmd)])
        for i in range(len(g)):
            if not inev[i] or dayi[i] + coverage_days >= n_days:
                continue
            fut = csum[i + 1 + coverage_days] - csum[i + 1]
            ex = max(0.0, phys[i] - fut)
            over_units += ex
            over_days += int(ex > 0)
            over_n += 1
    out["duree_moyenne_rupture"] = ratio(sum(durations), len(durations), unit="jours ouverts",
                                         reason_if_none="aucune_rupture")
    out["service_par_cycle"] = ratio(cyc_ok, cycles, unit="part des cycles complets",
                                     reason_if_none="aucun_cycle_complet")
    mean_stock = float(ev["physical_end"].mean()) if len(ev) else None
    out["stock_moyen"] = value(mean_stock, unit=unit, reason="aucun_jour")
    out["stock_max"] = value(float(ev["physical_end"].max()) if len(ev) else None, unit=unit, reason="aucun_jour")
    per_day = dem / max(1, len(ev)) if len(ev) else 0.0
    out["jours_de_couverture"] = ratio(mean_stock or 0.0, per_day, nature=KNOWN, unit="jours",
                                       reason_if_none="demande_nulle")
    out["surstock_unites_moyennes"] = ratio(over_units, over_n, nature=ESTIMATE, unit=unit,
                                            reason_if_none="aucun_jour_mesurable")
    out["surstock_part_des_jours"] = ratio(over_days, over_n, nature=ESTIMATE, unit="part",
                                           reason_if_none="aucun_jour_mesurable")
    out["surstock_convention"] = (f"stock de fin de journée au-delà de la demande vraie des {coverage_days} jours "
                                  "suivants")
    served = float((ev["served_new"] + ev["served_backlog"]).sum())
    out["rotation"] = ratio(served, (mean_stock or 0.0), unit="ventes / stock moyen", reason_if_none="stock_moyen_nul")
    ln = lines[(lines["placed"] >= ev["day"].min()) & (lines["placed"] <= ev["day"].max())] if len(ev) else lines[:0]
    n_series = max(1, int(days["key"].nunique()))
    out["commandes"] = value(float(len(ln)), unit="lignes")
    out["frequence_commandes_par_serie_28j"] = ratio(len(ln) * 28.0, n_series * max(1, out["jours_evalues"]),
                                                     unit="commandes / série / 28 jours")
    rec = ln[ln["received"] > 0]
    known = rec[rec["expected"].notna()]
    late = int((known["first_receipt"].astype(float) > known["expected"].astype(float)).sum())
    out["receptions_en_retard"] = ratio(late, len(known), unit="part des lignes reçues à date prévue connue",
                                        reason_if_none="aucune_ligne_recue")
    out["unites_commandees_par_source"] = {str(k): float(v) for k, v in ln.groupby("source")["quantity"].sum().items()}
    return out


def costs(days: pd.DataFrame, lines: pd.DataFrame, declared: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Coûts sur la fenêtre d'évaluation, seulement avec des montants **déclarés** (une seule devise). Un poste non
    déclaré reste indisponible ; le total comparable ne somme que les postes déclarés et liste ceux qui manquent."""
    if not declared:
        return {"statut": "non_declares",
                "total_comparable": value(None, nature=HYPOTHESIS, reason="aucun_cout_declare")}
    cur = declared.get("currency")
    if not cur:
        return {"statut": "devise_absente",
                "total_comparable": value(None, nature=HYPOTHESIS, reason="devise_non_declaree")}
    ev = days[days["in_eval"]]
    ln = lines[(lines["placed"] >= ev["day"].min()) & (lines["placed"] <= ev["day"].max())] if len(ev) else lines[:0]
    parts = {
        "commande": (declared.get("order_fixed"), float(len(ln))),
        "possession": (declared.get("holding_per_unit_day"), float(ev["physical_end"].sum())),
        "rupture": (declared.get("stockout_per_unit"), float((ev["lost"] + ev["backlog_new"]).sum())),
        "peremption": (declared.get("expiry_per_unit"), float(ev["expired"].sum())),
    }
    out: Dict[str, Any] = {"statut": "declares", "devise": cur}
    total, missing = 0.0, []
    for name, (rate, qty) in parts.items():
        if rate is None:
            out[name] = value(None, nature=HYPOTHESIS, unit=cur, reason="montant_non_declare")
            missing.append(name)
        else:
            out[name] = value(float(rate) * qty, nature=HYPOTHESIS, unit=cur, quantite=qty, taux=float(rate))
            total += float(rate) * qty
    out["total_comparable"] = value(total, nature=HYPOTHESIS, unit=cur, postes_absents=missing,
                                    note="somme des seuls postes déclarés ; comparable entre politiques d'une même "
                                         "organisation, jamais entre devises")
    return out


def decisions_summary(decisions: pd.DataFrame, levels: Iterable[str] = ("A", "B", "C")) -> Dict[str, Any]:
    """Répartition A/B/C des décisions de la chaîne Horizon (colonne `d_chain_level`), part exécutable, sources."""
    out: Dict[str, Any] = {"decisions": int(len(decisions))}
    if decisions.empty:
        return out
    if "d_chain_level" in decisions.columns:
        ch = decisions[decisions["d_chain_level"].notna()]
        out["chaine"] = {"n": int(len(ch)),
                         "repartition": {lv: ratio(int((ch["d_chain_level"] == lv).sum()), len(ch), unit="part")
                                         for lv in levels}}
        if "d_executable" in ch.columns:
            out["chaine"]["executables"] = ratio(int(ch["d_executable"].fillna(False).astype(bool).sum()), len(ch),
                                                 unit="part des décisions de la chaîne")
        if "d_primary" in ch.columns:
            vc = ch.loc[ch["d_chain_level"] != "A", "d_primary"].value_counts().head(12)
            out["chaine"]["motifs_principaux_non_A"] = {str(k): int(v) for k, v in vc.items()}
    out["par_source"] = {str(k): {"decisions": int(len(g)), "unites": float(g["quantity"].sum()),
                                  "commandes": int((g["quantity"] > 0).sum())}
                         for k, g in decisions.groupby("source")}
    return out

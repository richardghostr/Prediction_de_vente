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

from src.inventory.policies import base as BS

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


# --------------------------------------------------------------------------------------------- besoins de commande
CONTINUOUS_REVIEW, PERIODIC_REVIEW = "continue", "periodique"
NO_RESPONSE = "aucune"


def order_needs(env, res, *, review: str) -> pd.DataFrame:
    """Besoins de commande calculés sur la VÉRITÉ (M05-L08-A, `PROTOCOLE_L08_A.md` §5), jamais accessibles au décideur
    et indépendants du moteur testé.

    Un jour d de décision possible (chaque jour en révision continue ; le jour de revue en révision périodique), la
    série a un **besoin** si sa position vraie avant décision (physique début − réservé − attente + restes ouverts)
    est inférieure à la demande vraie des jours d … a − 1, où a est l'arrivée réelle (délai réel et report aux jours de
    livraison ouverts) d'une commande passée à la prochaine occasion (d + 1, ou d + 7 en révision périodique). Jours
    dont l'arrivée sortirait de la simulation : non évalués. `response` = source de la commande positive passée le
    jour d (`aucune` sinon) ; `stockout_after` : rupture vraie sur d … a − 1."""
    n = env.n_days
    days, lines = res.days, res.lines
    dec = res.decisions
    rows = []
    for spec in env.series:
        k = spec.key
        dk = days[days["key"] == k].sort_values("day")
        phys = dk["physical_start"].to_numpy()
        back = dk["backlog_start"].to_numpy()
        rec = dk["receipts"].to_numpy()
        rec_before = np.concatenate([[0], np.cumsum(rec)])[:n]
        so = dk["stockout"].notna().to_numpy()
        ev = dk["in_eval"].to_numpy()
        lk = lines[lines["key"] == k] if len(lines) else lines
        placed = lk["placed"].to_numpy() if len(lk) else np.zeros(0)
        qty = lk["quantity"].to_numpy() if len(lk) else np.zeros(0)
        cday = pd.to_numeric(lk["cancel_day"], errors="coerce").to_numpy() if len(lk) else np.zeros(0)
        cq = lk["cancelled"].to_numpy() if len(lk) else np.zeros(0)
        dd = dec[(dec["key"] == k) & (dec["quantity"] > 0)] if len(dec) else dec
        src = dict(zip(dd["day"], dd["source"])) if len(dd) else {}
        dem = np.where(spec.store_open, spec.demand, 0)
        for d in range(n):
            if not ev[d]:
                continue
            if review == PERIODIC_REVIEW and env.date(d).weekday() != env.review_weekday:
                continue
            o = d + 1 if review == CONTINUOUS_REVIEW else d + env.review_days
            if o >= n:
                continue
            a = o + int(spec.lead[o])
            while a < n and not bool(spec.delivery_open[a]):
                a += 1
            if a >= n:
                continue
            before = placed < d
            opened = float(qty[before].sum()) - float(rec_before[d]) - \
                float(cq[before & ~np.isnan(cday) & (cday < d)].sum())
            pos = float(phys[d]) - float(spec.reserved) - float(back[d]) + opened
            need_dem = float(dem[d:a].sum())
            rows.append({"key": k, "day": d, "position": pos, "demand_until_arrival": need_dem,
                         "arrival_next": a, "need": bool(pos < need_dem), "response": src.get(d, NO_RESPONSE),
                         "stockout_after": bool(so[d:a].any())})
    return pd.DataFrame(rows, columns=["key", "day", "position", "demand_until_arrival", "arrival_next", "need",
                                       "response", "stockout_after"])


def _category(row: Mapping[str, Any]) -> str:
    lvl = row.get("d_chain_level")
    if lvl is None or (isinstance(lvl, float) and np.isnan(lvl)):
        return "hors_chaine"
    if lvl == "A":
        if row.get("d_proposed_status") == BS.ORDER:
            return "A_commande_executable" if bool(row.get("executable")) else "A_commande_non_executable"
        return "A_sans_commande"
    return str(lvl)


def needs_summary(needs: pd.DataFrame, chain: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Couverture des besoins de commande (dénominateur = jours de besoin calculés sur la vérité), matrice
    catégorie de la chaîne × réponse, motifs dominants des besoins sans commande Horizon, épisodes et délais."""
    nd = needs[needs["need"]] if len(needs) else needs
    out: Dict[str, Any] = {"jours_evalues": int(len(needs)), "jours_de_besoin": int(len(nd)),
                           "definition": "position vraie < demande vraie jusqu'à l'arrivée d'une commande passée à la "
                                         "prochaine occasion (PROTOCOLE_L08_A §5)"}
    out["couverture_besoins"] = ratio(int((nd["response"] != NO_RESPONSE).sum()) if len(nd) else 0, len(nd),
                                      unit="part des jours de besoin avec une commande positive le jour même",
                                      reason_if_none="aucun_besoin")
    out["reponses"] = {str(k): int(v) for k, v in nd["response"].value_counts().items()} if len(nd) else {}
    out["besoins_sans_reponse_suivis_de_rupture"] = ratio(
        int(((nd["response"] == NO_RESPONSE) & nd["stockout_after"]).sum()) if len(nd) else 0,
        int((nd["response"] == NO_RESPONSE).sum()) if len(nd) else 0,
        unit="part des jours de besoin sans commande suivis d'une rupture vraie avant l'arrivée possible",
        reason_if_none="aucun_besoin_sans_reponse")
    if chain is not None and len(chain) and len(nd):
        j = nd.merge(chain, on=["day", "key"], how="left")
        j["categorie"] = [_category(r) for r in j.to_dict("records")]
        mat: Dict[str, Dict[str, int]] = {}
        for (c, r), g in j.groupby(["categorie", "response"]):
            mat.setdefault(str(c), {})[str(r)] = int(len(g))
        out["matrice_categorie_reponse"] = mat
        noh = j[(j["response"] != "horizon_A") & j["d_primary"].notna()] if "d_primary" in j else j.iloc[0:0]
        out["motifs_besoins_sans_commande_horizon"] = {str(k): int(v) for k, v in
                                                       noh["d_primary"].value_counts().head(12).items()}
    # épisodes : jours de besoin consécutifs (jours de décision consécutifs) d'une série ; délai = jours entre le
    # premier jour de besoin et la première commande positive (toute source) dans l'épisode
    eps, delays, unanswered = 0, [], 0
    if len(needs):
        for k, g in needs.sort_values("day").groupby("key"):
            run = None
            for r in g.itertuples():
                if r.need and run is None:
                    run = {"start": r.day, "answered": None}
                if run is not None and r.need and r.response != NO_RESPONSE and run["answered"] is None:
                    run["answered"] = r.day
                if run is not None and (not r.need or r.Index == g.index[-1]):
                    eps += 1
                    if run["answered"] is None:
                        unanswered += 1
                    else:
                        delays.append(run["answered"] - run["start"])
                    run = None
    out["episodes"] = {"n": eps, "sans_commande": unanswered,
                       "delai_moyen_jours": (float(np.mean(delays)) if delays else None),
                       "delai_max_jours": (int(max(delays)) if delays else None),
                       "note": "délai entre le premier jour de besoin et la première commande positive"}
    return out

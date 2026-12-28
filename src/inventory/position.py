"""Disponibilité, position et projection journalière des stocks (M05-L02).

Contrat : `docs/module_05/CONTRAT_PROJECTION.md`. Moteur déterministe, sans FastAPI, qui ne lit que ce qui était
connu à la date de décision `t` (`temporal.as_known_at`).

Ce module **ne recommande rien** : pas de stock de sécurité, pas de quantité à commander, pas de politique. Il
projette ce qui arriverait avec la consommation fournie (prévision émise au plus tard à `t`, ou scénario explicite),
et publie ses motifs d'incertitude pour la qualification A/B/C de L03.

Formules (par organisation, magasin, produit et jour *d*) :

- `vendable_debut(d)` = disponible si connu au même instant que le physique, sinon physique − réservé si le réservé
  est connu à cet instant, sinon physique (motif `reservations_inconnues`). Les réservations sont déduites **une
  fois**, à la base, et supposées maintenues sur l'horizon (hypothèse publiée).
- `receptions(d)` = réceptions réelles connues à `t` et postérieures à l'instant du relevé (jamais celles déjà
  comprises dans le relevé), plus les restes **connus** des commandes ouvertes, à leur date prévue. Une réception
  partielle diminue le reste de sa ligne : jamais compté deux fois.
- Ordre `receptions_avant_ventes` : `servi = min(besoin, max(0, vendable_debut + receptions))`.
  Ordre `ventes_avant_receptions` : `servi = min(besoin, max(0, vendable_debut))`.
- `besoin(d)` = consommation(d) en mode `ventes_perdues`, consommation(d) + attente(d−1) en mode
  `commandes_en_attente`. Le manque `besoin − servi` est perdu dans le premier mode, mis en attente dans le second.
  Il n'est **jamais** une vente.
- `vendable_fin` = `vendable_debut + receptions − servi`, et `physique_fin` = `physique_debut + receptions − servi`.
  Conservation exacte, vérifiée par `conservation_errors`. Le physique ne devient jamais négatif. Un disponible
  négatif déclaré garde son signe et son avertissement.
- Position de stock (≠ disponible immédiat) à `t` = vendable connu + restes connus des commandes ouvertes (retards
  compris) − attente. Les restes inconnus donnent une borne haute séparée.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.inventory import contract as C
from src.inventory import temporal as T

LOST, BACKORDER = "ventes_perdues", "commandes_en_attente"
RECEIPTS_FIRST, SALES_FIRST, CONDITIONAL = "receptions_avant_ventes", "ventes_avant_receptions", "conditionnel"
END_OF_DAY = {"final": True, "physique": True, "disponible": True, "reserve": True, "en_transit": True,
              "initial": False, "attente_clients": True}
ASSUMED_TIMING = {"physique", "disponible", "reserve"}          # moment non précisé par le contrat
NUMERIC, CONDITIONAL_STATUS, NOT_NUMERIC = "chiffrée", "conditionnelle", "non_chiffrable"
SERIES = ("organization_id", "store_id", "product_id")


@dataclass
class Projection:
    days: pd.DataFrame
    series: pd.DataFrame
    pins: Dict[str, Any]
    assumptions: Dict[str, Any]
    anomalies: List[Dict[str, Any]] = field(default_factory=list)


def _ts(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _frame_digest(f: Optional[pd.DataFrame]) -> str:
    """Empreinte du contenu d'une table (colonnes et lignes triées), indépendante de l'ordre de lecture."""
    if f is None or f.empty:
        return "vide"
    g = f.drop(columns=[c for c in ("_seq",) if c in f.columns]).astype(str)
    g = g[sorted(g.columns)]
    g = g.sort_values(list(g.columns), kind="stable")
    return hashlib.sha256(g.to_csv(index=False).encode("utf-8")).hexdigest()[:16]


def _calendar(cal: Optional[pd.DataFrame], t, kind: str) -> Dict[Tuple[str, pd.Timestamp], str]:
    """(magasin, jour) → ouvert | ferme, tel que connu à t ; un jour absent reste inconnu (clé absente)."""
    if cal is None or cal.empty:
        return {}
    k = T.as_known_at(cal, t, C.TABLES["calendar"]["key"])
    k = k[k["kind"] == kind]
    return {(str(r.store_id), pd.Timestamp(r.effective_date).normalize()): str(r.day_status)
            for r in k.itertuples()}


def _base(snaps: pd.DataFrame) -> Dict[str, Any]:
    """Instant de base d'une série : relevé physique (final, physique, initial) le plus récent ; disponible et
    réservé seulement s'ils sont au MÊME instant (sinon ils ne décrivent pas le même stock)."""
    def point(r):
        d = pd.Timestamp(r["effective_date"]).normalize()
        return (d, 1 if END_OF_DAY[r["measure"]] else 0)
    out: Dict[str, Any] = {"reasons": [], "assumptions": []}
    phys = snaps[snaps["measure"].isin(["final", "physique", "initial"]) & snaps["quantity"].notna()]
    avail = snaps[(snaps["measure"] == "disponible") & snaps["quantity"].notna()]
    if phys.empty and avail.empty:
        out["reasons"].append("stock_inconnu")
        return out
    cands = phys if not phys.empty else avail
    pts = cands.apply(point, axis=1)
    best = max(pts)
    row = cands.loc[[i for i, p in pts.items() if p == best]]
    # deux mesures physiques au même instant (final et physique) : même marchandise, jamais additionnées
    if row["quantity"].nunique() > 1:
        out["reasons"].append("releves_contradictoires")
        return out
    r0 = row.iloc[0]
    out.update(point=best, measure=str(r0["measure"]), effective=best[0], age_from=best[0])
    # attente clients (STK-14a) : retenue seulement au MÊME instant que le relevé de base
    att = snaps[(snaps["measure"] == "attente_clients") & snaps["quantity"].notna()]
    att = att[att.apply(point, axis=1) == best] if not att.empty else att
    out["backlog"] = float(att["quantity"].iloc[0]) if not att.empty else 0.0
    if r0["measure"] in ASSUMED_TIMING:
        out["assumptions"].append("moment_releve_suppose_fin_de_journee")
    if not phys.empty:
        out["physical"] = float(r0["quantity"])
        same = lambda f: f[f.apply(point, axis=1) == best] if not f.empty else f    # noqa: E731
        a = same(avail)
        res = same(snaps[(snaps["measure"] == "reserve") & snaps["quantity"].notna()])
        if not a.empty:
            out["sellable"] = float(a["quantity"].iloc[0])
            out["reserved_implied"] = out["physical"] - out["sellable"]
        elif not res.empty:
            out["sellable"] = out["physical"] - float(res["quantity"].iloc[0])
            out["reserved_implied"] = float(res["quantity"].iloc[0])
        else:
            out["sellable"] = out["physical"]
            out["reasons"].append("reservations_inconnues")
    else:
        out["physical"] = None
        out["sellable"] = float(r0["quantity"])
        out["reasons"].append("physique_inconnu")
    if out["sellable"] < 0:
        out["reasons"].append("disponible_negatif_declare")
    return out


def _groups(df: Optional[pd.DataFrame]) -> Dict[Tuple[Any, Any], pd.DataFrame]:
    """Lignes par (magasin, produit) : clés = valeurs brutes (aucune conversion), ordre des lignes conservé."""
    if df is None or df.empty or "store_id" not in df.columns:
        return {}
    return {k: g for k, g in df.groupby(["store_id", "product_id"], sort=False, dropna=False)}


def project(t, horizon_days: int, consumption: pd.DataFrame, organization_id: str, *,
            snapshots: Optional[pd.DataFrame] = None, order_lines: Optional[pd.DataFrame] = None,
            receipts: Optional[pd.DataFrame] = None, calendars: Optional[pd.DataFrame] = None,
            intraday: str, mode: str = LOST, max_age_days: Optional[float] = None,
            declared_stock: Optional[Mapping[Tuple[str, str], float]] = None,
            delivery_postponement: Optional[str] = None,
            reference_units: Optional[Mapping[str, str]] = None) -> Projection:
    """Projection de `t` (inclus, décision au début du jour t) à `t + horizon_days − 1`.

    `consumption` : `organization_id`, `store_id`, `product_id`, `date`, `quantity` (vide = inconnue), `unit`,
    `issued_at` (émission de la prévision ou du scénario), `version`, `source`. Une ligne émise après `t` est
    écartée. `intraday` est obligatoire (aucun ordre intrajournalier n'est inventé ; `conditionnel` calcule les deux
    ordres). `declared_stock` : stock vendable déclaré par l'utilisateur, par (magasin, produit), quand le stock
    courant est inconnu : la projection devient « conditionnelle ». `delivery_postponement` : seule règle de report
    reconnue, `jour_ouvert_suivant`, sinon une livraison prévue un jour interdit reste incertaine."""
    if intraday not in (RECEIPTS_FIRST, SALES_FIRST, CONDITIONAL):
        raise C.ContractError("Ordre intrajournalier obligatoire : receptions_avant_ventes, ventes_avant_receptions "
                              "ou conditionnel.")
    if mode not in (LOST, BACKORDER):
        raise C.ContractError("Mode : ventes_perdues ou commandes_en_attente.")
    if delivery_postponement not in (None, "jour_ouvert_suivant"):
        raise C.ContractError("Règle de report inconnue (seule « jour_ouvert_suivant » est reconnue).")
    t = _ts(t).normalize()
    days = pd.date_range(t, periods=int(horizon_days), freq="D")
    org = lambda f: (f[f["organization_id"] == organization_id]          # noqa: E731
                     if f is not None and not f.empty else f)
    snaps_k = T.as_known_at(org(snapshots), t, C.TABLES["stock_snapshot"]["key"]) \
        if snapshots is not None and not snapshots.empty else pd.DataFrame(columns=["effective_date"])
    if not snaps_k.empty:
        # un relevé dont l'instant est postérieur au début du jour t n'est pas un stock courant (seul un relevé
        # « initial » du jour t, pris en début de journée, l'est)
        eff = snaps_k["effective_date"].dt.normalize()
        future = (eff > t) | ((eff == t) & (snaps_k["measure"] != "initial"))
        future_snaps = int(future.sum())
        snaps_k = snaps_k[~future]
    else:
        future_snaps = 0
    lines_st = (T.order_lines_as_of(org(order_lines), org(receipts), t)
                if order_lines is not None and not order_lines.empty else pd.DataFrame())
    rec_k = (T.as_known_at(org(receipts), t, C.TABLES["receipt"]["key"])
             if receipts is not None and not receipts.empty else pd.DataFrame())
    opening, delivery = _calendar(org(calendars), t, "ouverture"), _calendar(org(calendars), t, "livraison")

    cons = consumption[consumption["organization_id"] == organization_id].copy()
    cons["date"] = pd.to_datetime(cons["date"]).dt.normalize()
    cons["issued_at"] = pd.to_datetime(cons["issued_at"])
    late_fc = cons["issued_at"] > t
    cons_ok = cons[~late_fc]
    versions = sorted(map(str, cons_ok["version"].dropna().unique()))
    anomalies: List[Dict[str, Any]] = []

    keys = sorted({(str(s), str(p)) for s, p in zip(cons["store_id"], cons["product_id"])}
                  | ({(str(s), str(p)) for s, p in zip(snaps_k["store_id"], snaps_k["product_id"])}
                     if not snaps_k.empty else set()))
    # L10-D : regroupement unique par (magasin, produit) au lieu d'un filtrage de toute la table par série ;
    # clés = valeurs brutes, consultées avec des textes : même sémantique que l'égalité `== store`.
    g_snap, g_cons, g_late = _groups(snaps_k), _groups(cons_ok), _groups(cons[late_fc])
    g_rec = _groups(rec_k)
    g_lines = _groups(lines_st[~lines_st["status"].isin(["recue", "annulee"])] if not lines_st.empty else lines_st)
    day_rows, series_rows = [], []
    for store, product in keys:
        reasons: List[str] = []
        assumptions: List[str] = []
        unit_ref = (reference_units or {}).get(product)
        sn = g_snap.get((store, product), snaps_k.iloc[0:0])
        b = _base(sn) if not sn.empty else {"reasons": ["stock_inconnu"], "assumptions": []}
        reasons += b["reasons"]
        assumptions += b["assumptions"]
        units = set(sn["unit"].dropna()) if not sn.empty else set()
        cs = g_cons.get((store, product), cons_ok.iloc[0:0])
        units |= set(cs["unit"].dropna())
        if unit_ref:
            units |= {unit_ref}
        if len({str(u).strip().lower() for u in units}) > 1:
            series_rows.append({"organization_id": organization_id, "store_id": store, "product_id": product,
                                "status": NOT_NUMERIC, "reasons": ["unite_incompatible"], "assumptions": []})
            continue
        if (store, product) in g_late:
            reasons.append("prevision_emise_apres_decision_ecartee")
        status = NUMERIC
        if "stock_inconnu" in reasons or "releves_contradictoires" in reasons:
            decl = (declared_stock or {}).get((store, product))
            if decl is None:
                series_rows.append({"organization_id": organization_id, "store_id": store, "product_id": product,
                                    "status": NOT_NUMERIC, "reasons": reasons, "assumptions": assumptions})
                continue
            b = {"point": (t, 0), "physical": None, "sellable": float(decl), "effective": t, "measure": "déclaré"}
            reasons.append("hypothese_stock_declaree")
            status = CONDITIONAL_STATUS
        if float(b.get("backlog") or 0.0) > 0 and mode == LOST:
            reasons.append("attente_clients_hors_mode")              # pas d'attente en ventes perdues : à vérifier
        start_day = b["point"][0] + pd.Timedelta(days=b["point"][1])
        age = float((t - b["effective"]).days)
        if max_age_days is None:
            reasons.append("fraicheur_non_qualifiee")
        elif age > float(max_age_days):
            reasons.append("releve_trop_ancien")
            status = CONDITIONAL_STATUS if status == NUMERIC else status
        if start_day < t:
            reasons.append("jours_comblés_depuis_le_releve")
        # --- entrées par jour : réceptions réelles postérieures au relevé, restes connus des commandes ouvertes
        span = pd.date_range(min(start_day, t), days[-1], freq="D")
        confirmed = pd.Series(0.0, index=span)
        if not rec_k.empty:
            rr = g_rec.get((store, product), rec_k.iloc[0:0])
            for r in rr.itertuples():
                d = pd.Timestamp(r.effective_date).normalize()
                if (d, 1) <= b["point"] or d < start_day:
                    continue                       # déjà comprise dans le relevé : jamais ajoutée deux fois
                if delivery.get((store, d)) == "ferme":
                    anomalies.append({"code": "reception_hors_calendrier", "store_id": store, "product_id": product,
                                      "date": str(d.date()), "message": "Réception constatée un jour de livraison "
                                      "fermé : conservée, à vérifier."})
                if d in confirmed.index:
                    confirmed[d] += float(r.received_quantity)
        planned = pd.Series(0.0, index=span)
        uncertain_max, late_qty, forbidden = 0.0, 0.0, 0.0
        on_order_known = 0.0
        if not lines_st.empty:
            ll = g_lines.get((store, product), lines_st.iloc[0:0])
            for r in ll.itertuples():
                if np.isnan(r.remaining):
                    uncertain_max += float(r.remaining_max)
                    reasons.append("reste_a_recevoir_inconnu")
                    continue
                on_order_known += float(r.remaining)
                if r.remaining <= 0:
                    continue
                d = pd.Timestamp(r.expected_receipt_date).normalize() if pd.notna(r.expected_receipt_date) else None
                if d is None or d < t:
                    late_qty += float(r.remaining)
                    reasons.append("commande_en_retard_date_inconnue" if d is not None
                                   else "date_reception_inconnue")
                    continue
                st = delivery.get((store, d))
                if st == "ferme":
                    if delivery_postponement == "jour_ouvert_suivant":
                        nxt = next((x for x in span if x > d and delivery.get((store, x)) == "ouvert"), None)
                        if nxt is None:
                            forbidden += float(r.remaining)
                            reasons.append("livraison_jour_interdit_sans_jour_ouvert")
                            continue
                        d = nxt
                        assumptions.append("report_jour_ouvert_suivant")
                    else:
                        forbidden += float(r.remaining)
                        reasons.append("livraison_jour_interdit_date_incertaine")
                        continue
                elif st is None:
                    reasons.append("calendrier_livraison_inconnu")
                if d in planned.index:
                    planned[d] += float(r.remaining)
        orders = [RECEIPTS_FIRST, SALES_FIRST] if intraday == CONDITIONAL else [intraday]
        runs = {}
        for order in orders:
            runs[order] = _simulate(span, start_day, b, confirmed, planned, cs, store, opening, mode, order)
        main = runs[orders[0]]
        for flag in main.attrs.get("reasons", []):
            reasons.append(flag)
        if intraday == CONDITIONAL:
            alt = runs[SALES_FIRST]
            main = main.assign(shortfall_max=alt["shortfall"].to_numpy(), served_min=alt["served"].to_numpy())
            assumptions.append("projection_conditionnelle_deux_ordres")
        else:
            assumptions.append(f"ordre_intrajournalier_{intraday}")
        main = main[main["date"] >= t].copy()
        main.insert(0, "product_id", product)
        main.insert(0, "store_id", store)
        main.insert(0, "organization_id", organization_id)
        day_rows.append(main)
        first = main.iloc[0] if len(main) else None
        backlog0 = float(first["backlog_start"]) if first is not None and pd.notna(first["backlog_start"]) else 0.0
        sellable_t = float(first["sellable_start"]) if first is not None else np.nan
        position = (sellable_t + on_order_known - backlog0) if np.isfinite(sellable_t) else np.nan
        if main["consumption"].isna().any():
            reasons.append("consommation_inconnue")
        series_rows.append({
            "organization_id": organization_id, "store_id": store, "product_id": product, "status": status,
            "base_measure": b.get("measure"), "base_date": str(pd.Timestamp(b["effective"]).date()),
            "age_days": age, "sellable_at_t": sellable_t, "on_order_known": on_order_known,
            "on_order_uncertain_max": uncertain_max, "late_unscheduled": late_qty,
            "forbidden_day_unscheduled": forbidden, "inventory_position": position,
            "inventory_position_max": position + uncertain_max if np.isfinite(position) else np.nan,
            "projected_shortfall": float(main["shortfall"].sum(min_count=1)) if len(main) else np.nan,
            "first_risk_date": (str(main.loc[main["shortfall"] > 0, "date"].min().date())
                                if (main["shortfall"] > 0).any() else None),
            "reasons": sorted(set(reasons)), "assumptions": sorted(set(assumptions))})
    days_df = pd.concat(day_rows, ignore_index=True) if day_rows else pd.DataFrame()
    pins = {"decision_date": str(t.date()), "horizon_days": int(horizon_days), "mode": mode, "intraday": intraday,
            "forecast_versions": versions, "forecast_rows_after_decision": int(late_fc.sum()),
            "future_snapshots_ignored": future_snaps,
            "inventory_batches": sorted({str(x) for f in (snapshots, order_lines, receipts, calendars)
                                         if f is not None and "batch_id" in getattr(f, "columns", [])
                                         for x in f.loc[f["known_at"] <= t, "batch_id"].dropna()})}
    # paramètres et contenu connu à t : deux scénarios différents n'ont jamais la même empreinte (correction L03)
    pins["parameters"] = {"max_age_days": max_age_days,
                          "declared_stock": sorted([list(k), float(v)] for k, v in (declared_stock or {}).items()),
                          "delivery_postponement": delivery_postponement,
                          "reference_units": sorted((reference_units or {}).items())}
    pins["inputs_digest"] = _digest({"snapshots": _frame_digest(snaps_k), "order_lines": _frame_digest(lines_st),
                                     "receipts": _frame_digest(rec_k),
                                     "calendars": sorted(
                                         [*[["ouverture", *map(str, k), v] for k, v in opening.items()],
                                          *[["livraison", *map(str, k), v] for k, v in delivery.items()]]),
                                     "consumption": _frame_digest(cons_ok)})
    pins["digest"] = _digest(pins)
    assumptions_doc = {
        "reservations": "déduites une fois à l'instant du relevé, supposées maintenues sur l'horizon",
        "moment_releve": "initial = début de journée ; final = fin ; physique, disponible et réservé : fin de "
                         "journée supposée (publié par série)",
        "jour_inconnu": "ni ouvert ni fermé : consommation conservée, livraison planifiée avec motif",
        "manque": "jamais une vente ; perdu ou mis en attente selon le mode"}
    return Projection(days_df, pd.DataFrame(series_rows), pins, assumptions_doc, anomalies)


def _simulate(span, start_day, b, confirmed, planned, cs, store, opening, mode, order) -> pd.DataFrame:
    cmap = {pd.Timestamp(d): (q if pd.notna(q) else np.nan) for d, q in zip(cs["date"], cs["quantity"])}
    phys = b.get("physical")
    sell = b["sellable"]
    backlog = float(b.get("backlog") or 0.0) if mode == BACKORDER else 0.0      # attente connue au relevé (L08-A)
    rows, flags = [], []
    unknown = False
    for d in span:
        if d < start_day:
            continue
        rec = float(confirmed.get(d, 0.0) + planned.get(d, 0.0))
        cons = cmap.get(d, np.nan)
        op = opening.get((store, d))
        if op == "ferme":
            if pd.notna(cons) and cons > 0:
                flags.append("consommation_jour_ferme_ignoree")
            cons = 0.0
        elif op is None:
            flags.append("calendrier_ouverture_inconnu")          # ni ouvert ni fermé : consommation conservée
        if pd.isna(cons):
            unknown = True
        if unknown:
            rows.append({"date": d, "physical_start": np.nan, "sellable_start": np.nan, "receipts_confirmed":
                         float(confirmed.get(d, 0.0)), "receipts_planned": float(planned.get(d, 0.0)),
                         "consumption": cons, "need": np.nan, "served": np.nan, "shortfall": np.nan,
                         "backlog_start": np.nan, "backlog_end": np.nan, "physical_end": np.nan,
                         "sellable_end": np.nan, "stockout": None, "temporary_stockout": None})
            continue
        need = cons + (backlog if mode == BACKORDER else 0.0)
        avail = sell + rec if order == RECEIPTS_FIRST else sell
        served = min(need, max(0.0, avail))
        short = need - served
        temp = bool(order == SALES_FIRST and short > 0 and rec > 0)
        if order == SALES_FIRST and rec > 0 and short > 0 and mode == BACKORDER:
            # une attente peut être servie par la réception arrivée plus tard dans la journée
            extra = min(short, max(0.0, sell - served + rec))
            served += extra
            short -= extra
        b0 = backlog
        backlog = short if mode == BACKORDER else 0.0
        stock = ("totale" if need > 0 and served == 0 else "partielle" if 0 < served < need else None)
        s_end = sell + rec - served
        p_end = (phys + rec - served) if phys is not None else np.nan
        rows.append({"date": d, "physical_start": phys if phys is not None else np.nan, "sellable_start": sell,
                     "receipts_confirmed": float(confirmed.get(d, 0.0)), "receipts_planned": float(planned.get(d, 0.0)),
                     "consumption": cons, "need": need, "served": served, "shortfall": short,
                     "backlog_start": b0, "backlog_end": backlog, "physical_end": p_end, "sellable_end": s_end,
                     "stockout": stock, "temporary_stockout": temp})
        sell = s_end
        phys = p_end if phys is not None else None
    out = pd.DataFrame(rows)
    out.attrs["reasons"] = sorted(set(flags))
    return out


def conservation_errors(days: pd.DataFrame, tol: float = 1e-9) -> int:
    """Lignes chiffrées qui violent : début + réceptions − servi = fin (physique et vendable), ou dont le physique
    projeté est négatif, ou dont l'enchaînement fin(d) = début(d+1) est rompu."""
    if days.empty:
        return 0
    d = days[days["served"].notna()]
    rec = d["receipts_confirmed"] + d["receipts_planned"]
    bad = (d["sellable_start"] + rec - d["served"] - d["sellable_end"]).abs() > tol
    p = d["physical_start"].notna()
    bad |= p & ((d["physical_start"] + rec - d["served"] - d["physical_end"]).abs() > tol)
    bad |= p & (d["physical_end"] < -tol)
    chain = 0
    for _, g in d.groupby(list(SERIES)):
        g = g.sort_values("date")
        chain += int(((g["sellable_end"].iloc[:-1].to_numpy() - g["sellable_start"].iloc[1:].to_numpy()) != 0).sum())
    return int(bad.sum()) + chain


def observed_end_of_day_zero(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Ruptures **constatées** en fin de journée (stock final ≤ 0). Le moment de la rupture dans la journée n'est
    pas connu : jamais présentée comme une rupture intrajournalière datée."""
    f = snapshots[(snapshots["measure"] == "final") & (snapshots["quantity"] <= 0)]
    return f.assign(kind="fin_de_journee_a_zero", intraday_time="inconnu")[
        [*SERIES, "effective_date", "kind", "intraday_time"]].reset_index(drop=True)


def series_reasons(projection: Projection) -> Dict[Tuple[str, str], Sequence[str]]:
    return {(r.store_id, r.product_id): r.reasons for r in projection.series.itertuples()}

"""Calendrier d'activité déclaré (consolidation métier, ML-55, `PROTOCOLE_CONSOLIDATION_METIER.md` §1).

Un magasin peut être fermé un jour donné. Le moteur ne le devine jamais : l'absence de transactions, même
répétée, laisse le jour INCONNU. Seule une fermeture **confirmée** compte :
- statut `closed` publié par le module 03 (décision `temporal.closed_weekday` à l'import), pour la vérité ;
- calendrier déclaré par l'utilisateur (clé `calendar` de la configuration, écrite depuis `settings.yaml`), pour
  la vérité ET pour la prévision.

Entrées du calendrier (`version: 1`) :
- `kind` : `weekly_closed` (jours habituels de fermeture, `weekdays`, 0 = lundi), `closed` (fermeture
  exceptionnelle, période `start`-`end`) ou `open` (ouverture exceptionnelle, période `start`-`end`) ;
- périmètre facultatif : valeurs de colonnes de série (ex. `store_id`) ; absent = tous les magasins ;
- `start`, `end` : période d'application (facultative pour `weekly_closed`) ;
- `known_since` (obligatoire) : date à laquelle l'information était disponible ;
- `source` (obligatoire) : provenance de la décision.

Disponibilité : à une origine o, une entrée ne vaut pour la PRÉVISION que si `known_since` ≤ o (backtest,
étalonnage, suivi et production). Pour la VÉRITÉ d'un jour passé, le calendrier courant complet s'applique. Une
ouverture connue l'emporte sur une fermeture connue.

Un jour fermé connu à l'origine est prévu à 0, tracé `fermeture` (colonnes de repli), quel que soit le modèle ;
il est exclu des erreurs quotidiennes et compte pour un réel nul (et sa prévision effective) dans les semaines.
Sans calendrier, rien ne change.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

METHOD = "fermeture"
MOTIF = "jour fermé déclaré (calendrier d'activité)"
CLOSED_COL = "_closed"          # colonne cachée posée par `target.prepare` (vérité : jour fermé confirmé)
VERSION = 1
KINDS = ("weekly_closed", "closed", "open")
MAX_ENTRIES = 500
MAX_SOURCE = 200
PROPOSAL_MIN_WEEKS = 8
WEEKDAYS_FR = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")


class CalendarError(ValueError):
    """Calendrier illisible ou invalide : message en français, jamais de repli silencieux."""


def _date(v: Any, where: str) -> str:
    if isinstance(v, (_dt.date, pd.Timestamp)):
        return str(pd.Timestamp(v).date())
    if not isinstance(v, str) or not v.strip():
        raise CalendarError(f"{where} : date attendue au format AAAA-MM-JJ.")
    try:
        return str(_dt.date.fromisoformat(v.strip()))
    except ValueError:
        raise CalendarError(f"{where} : date « {v[:20]} » invalide (format AAAA-MM-JJ).") from None


def validate(doc: Any, series_cols: Sequence[str]) -> Optional[Dict[str, Any]]:
    """Document normalisé (dates ISO, clés triées) ou None si vide ; `CalendarError` sinon."""
    if doc is None or doc == {} or doc == []:
        return None
    if not isinstance(doc, dict):
        raise CalendarError("Calendrier d'activité : objet attendu (version, entries).")
    extra = set(doc) - {"version", "entries"}
    if extra:
        raise CalendarError(f"Calendrier d'activité : clé(s) inconnue(s) {sorted(extra)}.")
    if doc.get("version", VERSION) != VERSION:
        raise CalendarError(f"Calendrier d'activité : version {doc.get('version')!r} inconnue (connue : {VERSION}).")
    entries = doc.get("entries") or []
    if not isinstance(entries, list):
        raise CalendarError("Calendrier d'activité : « entries » doit être une liste.")
    if len(entries) > MAX_ENTRIES:
        raise CalendarError(f"Calendrier d'activité : au plus {MAX_ENTRIES} entrées.")
    out = []
    for i, e in enumerate(entries, 1):
        where = f"Calendrier, entrée {i}"
        if not isinstance(e, dict):
            raise CalendarError(f"{where} : objet attendu.")
        kind = e.get("kind")
        if kind not in KINDS:
            raise CalendarError(f"{where} : type « {str(kind)[:30]} » inconnu ({', '.join(KINDS)}).")
        allowed = {"kind", "weekdays", "start", "end", "known_since", "source", *series_cols}
        extra = set(e) - allowed
        if extra:
            raise CalendarError(f"{where} : clé(s) inconnue(s) {sorted(extra)}.")
        n = {"kind": kind}
        if kind == "weekly_closed":
            wd = e.get("weekdays")
            if (not isinstance(wd, list) or not wd
                    or not all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 6 for x in wd)):
                raise CalendarError(f"{where} : « weekdays » doit lister des jours 0 (lundi) à 6 (dimanche).")
            n["weekdays"] = sorted(set(wd))
        elif "weekdays" in e:
            raise CalendarError(f"{where} : « weekdays » réservé au type weekly_closed.")
        for k in ("start", "end"):
            if e.get(k) is not None:
                n[k] = _date(e[k], f"{where}, {k}")
            elif kind != "weekly_closed":
                raise CalendarError(f"{where} : « {k} » obligatoire pour le type {kind}.")
        if "start" in n and "end" in n and n["start"] > n["end"]:
            raise CalendarError(f"{where} : début postérieur à la fin.")
        n["known_since"] = _date(e.get("known_since"), f"{where}, known_since")
        src = e.get("source")
        if not isinstance(src, str) or not src.strip() or len(src) > MAX_SOURCE:
            raise CalendarError(f"{where} : « source » (provenance de la décision, {MAX_SOURCE} caractères au plus) "
                                "obligatoire.")
        n["source"] = src.strip()
        for c in series_cols:
            if e.get(c) is not None:
                if not isinstance(e[c], (str, int)) or isinstance(e[c], bool) or not str(e[c]).strip():
                    raise CalendarError(f"{where} : « {c} » doit être un identifiant.")
                n[c] = str(e[c])
        out.append(n)
    return {"version": VERSION, "entries": out} if out else None


def from_config(cfg) -> Optional[Dict[str, Any]]:
    raw = getattr(cfg, "raw", None) or {}
    return validate(raw.get("calendar"), cfg.data.series_cols)


def fingerprint(doc: Optional[Dict[str, Any]]) -> Optional[str]:
    if not doc:
        return None
    s = json.dumps(doc, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(s.encode("ascii")).hexdigest()


def record(doc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Ce qu'un run publie : document et empreinte (None sans calendrier)."""
    return {"document": doc, "sha256": fingerprint(doc)} if doc else None


def _entry_mask(e: Dict[str, Any], dates: pd.Series, df: pd.DataFrame, series_cols: Sequence[str]) -> np.ndarray:
    m = np.ones(len(df), bool)
    if "start" in e:
        m &= (dates >= pd.Timestamp(e["start"])).to_numpy()
    if "end" in e:
        m &= (dates <= pd.Timestamp(e["end"])).to_numpy()
    if e["kind"] == "weekly_closed":
        m &= dates.dt.dayofweek.isin(e["weekdays"]).to_numpy()
    for c in series_cols:
        if c in e:
            if c not in df.columns:
                return np.zeros(len(df), bool)
            m &= (df[c].astype(str) == e[c]).to_numpy()
    return m


def closed_mask(doc: Optional[Dict[str, Any]], df: pd.DataFrame, date_col: str, series_cols: Sequence[str],
                as_of=None) -> np.ndarray:
    """Lignes fermées selon le calendrier connu à `as_of` (None = calendrier courant complet)."""
    if not doc or df.empty:
        return np.zeros(len(df), bool)
    dates = pd.to_datetime(df[date_col])
    cut = None if as_of is None else pd.Timestamp(as_of)
    closed = np.zeros(len(df), bool)
    opened = np.zeros(len(df), bool)
    for e in doc["entries"]:
        if cut is not None and pd.Timestamp(e["known_since"]) > cut:
            continue
        m = _entry_mask(e, dates, df, series_cols)
        if e["kind"] == "open":
            opened |= m
        else:
            closed |= m
    return closed & ~opened


def apply(doc: Optional[Dict[str, Any]], future: pd.DataFrame, pred: pd.Series, trace: Optional[pd.DataFrame],
          date_col: str, series_cols: Sequence[str], origin) -> Tuple[pd.Series, Optional[pd.DataFrame], int]:
    """Prévision 0 sur les jours fermés CONNUS à l'origine, tracée `fermeture` ; (prévisions, trace, lignes)."""
    if not doc or future.empty:
        return pred, trace, 0
    rows = closed_mask(doc, future, date_col, series_cols, as_of=origin)
    if not rows.any():
        return pred, trace, 0
    pred = pred.copy()
    pred.loc[future.index[rows]] = 0.0
    if trace is not None:
        from src.forecasting import fallback as fb
        trace = trace.copy()
        trace.loc[future.index[rows], list(fb.COLUMNS)] = [METHOD, "calendrier d'activité", MOTIF]
    return pred, trace, int(rows.sum())


def truth(doc: Optional[Dict[str, Any]], df: pd.DataFrame, date_col: str, series_cols: Sequence[str]) -> np.ndarray:
    """Jours passés fermés selon le calendrier courant (vérité)."""
    return closed_mask(doc, df, date_col, series_cols, as_of=None)


def proposals(df: pd.DataFrame, date_col: str, series_cols: Sequence[str], target: str,
              doc: Optional[Dict[str, Any]] = None, status_col: str = "day_status") -> List[Dict[str, Any]]:
    """Fermetures hebdomadaires PROPOSÉES, à confirmer : jamais appliquées.

    Par magasin (colonne `store_id` si elle identifie les séries, sinon l'ensemble) et par jour de semaine :
    aucune vente connue sur au moins `PROPOSAL_MIN_WEEKS` semaines, toutes séries confondues, ou statut `closed`
    publié par le module 03 sur tous ces jours. Une proposition déjà couverte par le calendrier n'est pas
    répétée. L'absence de transactions n'est qu'un indice : la proposition le dit."""
    if df.empty or date_col not in df or target not in df:
        return []
    store = "store_id" if "store_id" in series_cols else None
    d = df[[date_col, target, *([store] if store else []), *([status_col] if status_col in df else [])]].copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d["_wd"] = d[date_col].dt.dayofweek
    groups = d.groupby(store, sort=True) if store else [(None, d)]
    out = []
    for s, g in groups:
        known_wd = set(g.loc[g[target].notna(), "_wd"])
        published = (set(g.loc[g[status_col].astype(str) == "closed", "_wd"]) if status_col in g else set())
        for wd in range(7):
            if wd in known_wd:
                continue
            dates = g.loc[g["_wd"] == wd, date_col].drop_duplicates()
            if len(dates) < PROPOSAL_MIN_WEEKS:
                continue
            probe = pd.DataFrame({date_col: dates.to_numpy(), **({store: str(s)} if store else {})})
            if doc and closed_mask(doc, probe, date_col, series_cols).all():
                continue
            from_m03 = wd in published
            out.append({"kind": "weekly_closed", "weekdays": [wd], **({store: str(s)} if store else {}),
                        "weekday_label": WEEKDAYS_FR[wd], "weeks": int(len(dates)),
                        "first": str(dates.min().date()), "last": str(dates.max().date()),
                        "evidence": ("fermeture confirmée à l'import (module 03) sur ces jours" if from_m03 else
                                     "aucune vente connue ces jours-là ; ce n'est pas une preuve de fermeture"),
                        "status": "à confirmer"})
    return out

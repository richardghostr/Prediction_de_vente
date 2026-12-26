"""Chargement et validation des données de ventes.

- `import_sources` copie UNE FOIS les fichiers d'origine (jamais modifiés) dans
  `data.sources_dir` et enregistre leur empreinte SHA-256.
- `load_sales` relit ces copies, vérifie les empreintes et le schéma (colonnes,
  types, unicité de (série, date), ordre et non-chevauchement des périodes),
  complète le calendrier quotidien (les jours manquants ont une cible vide,
  jamais inventée) et applique la quarantaine définie dans la configuration.

Usage :
    python -m src.data.load --import-sources   # première fois
    python -m src.data.load --check            # rapport de chargement
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import SPLITS, Config, load_config
from src.utils.logging import get_logger
from src.data.keys import ambiguity_message, ambiguous_keys, join_key

logger = get_logger(__name__)
CHECKSUMS_FILE = "checksums.json"


class DataValidationError(ValueError):
    """Les données ne respectent pas le contrat attendu."""


# ---------------------------------------------------------------------------
# Sources & checksums
# ---------------------------------------------------------------------------

def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def import_sources(cfg: Optional[Config] = None, force: bool = False) -> Dict[str, str]:
    """Copie les fichiers d'origine dans sources_dir et enregistre leurs empreintes."""
    cfg = cfg or load_config()
    d = cfg.data
    d.sources_dir.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for split in SPLITS:
        src, dst = d.original_dir / d.files[split], d.source_path(split)
        if not src.exists():
            raise FileNotFoundError(f"Fichier d'origine introuvable : {src}")
        if dst.exists() and sha256(dst) != sha256(src) and not force:
            raise DataValidationError(
                f"{dst} existe et diffère de l'original {src}. Utilisez --force pour le remplacer."
            )
        shutil.copy2(src, dst)
        checksums[d.files[split]] = sha256(dst)
        logger.info("source %s -> %s", src, dst)
    (d.sources_dir / CHECKSUMS_FILE).write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    return checksums


def verify_checksums(cfg: Config, splits: Iterable[str] = SPLITS) -> Dict[str, str]:
    path = cfg.data.sources_dir / CHECKSUMS_FILE
    if not path.exists():
        raise DataValidationError(
            f"{path} absent : lancez d'abord `python -m src.data.load --import-sources`."
        )
    expected = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for split in splits:
        name = cfg.data.files[split]
        actual = sha256(cfg.data.source_path(split))
        if expected.get(name) != actual:
            raise DataValidationError(f"Empreinte inattendue pour {name} : le fichier source a été modifié.")
        out[name] = actual
    return out


# ---------------------------------------------------------------------------
# Reading & validation
# ---------------------------------------------------------------------------

def required_columns(cfg: Config) -> List[str]:
    d = cfg.data
    return [d.date_col, *d.series_cols, d.target, *d.known_future]


def read_split(cfg: Config, split: str) -> pd.DataFrame:
    d = cfg.data
    path = d.source_path(split)
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : lancez `python -m src.data.load --import-sources`.")
    return pd.read_csv(path, dtype={c: str for c in d.series_cols})


def validate_frame(df: pd.DataFrame, cfg: Config, name: str = "données") -> Tuple[pd.DataFrame, List[str]]:
    """Contrôle le schéma et normalise les types. Lève DataValidationError pour
    les défauts bloquants ; renvoie la liste des avertissements sinon."""
    d = cfg.data
    missing = [c for c in required_columns(cfg) if c not in df.columns]
    if missing:
        raise DataValidationError(f"{name} : colonnes manquantes {missing}")
    df = df.copy()
    warnings: List[str] = []

    dates = pd.to_datetime(df[d.date_col], errors="coerce")
    if dates.isna().any():
        raise DataValidationError(f"{name} : {int(dates.isna().sum())} date(s) illisible(s)")
    df[d.date_col] = dates.dt.normalize()
    for c in d.series_cols:
        if df[c].isna().any():
            raise DataValidationError(f"{name} : identifiant manquant dans {c}")
        df[c] = df[c].astype(str)
    amb = ambiguous_keys(df, d.series_cols)
    if amb:     # M04-L04 (ML-23)
        raise DataValidationError(f"{name} : " + ambiguity_message(amb, d.series_cols))
    dup = df.duplicated([*d.series_cols, d.date_col])
    if dup.any():
        raise DataValidationError(f"{name} : {int(dup.sum())} doublon(s) (série, date)")

    for c in [d.target, *d.known_future]:
        num = pd.to_numeric(df[c], errors="coerce")
        bad = num.isna() & df[c].notna()
        if bad.any():
            raise DataValidationError(f"{name} : {int(bad.sum())} valeur(s) non numérique(s) dans {c}")
        df[c] = num.astype(float)
    if (df[d.target] < 0).any():
        raise DataValidationError(f"{name} : {int((df[d.target] < 0).sum())} valeur(s) négative(s) de {d.target}")
    n_nan = int(df[d.target].isna().sum())
    if n_nan:
        warnings.append(f"{name} : {n_nan} valeur(s) manquante(s) de {d.target} (laissées vides)")
    return df, warnings


def censor_stockouts(df: pd.DataFrame, cfg: Config) -> Tuple[pd.DataFrame, int]:
    """Jours en rupture (stock de fin de journée <= 0) : la vente observée n'est qu'une
    borne basse de la demande. La cible de ces jours est rendue inconnue (NaN) : elle
    n'entre ni dans l'apprentissage ni dans les métriques. Sans colonne de stock : rien."""
    col = cfg.data.stock_col
    if not col or col not in df.columns:
        return df, 0
    stock = pd.to_numeric(df[col], errors="coerce")
    mask = (stock <= 0) & df[cfg.data.target].notna()
    if mask.any():
        df = df.copy()
        df.loc[mask, cfg.data.target] = np.nan
    return df, int(mask.sum())


def unreliable_mask(df: pd.DataFrame, cfg: Config) -> pd.Series:
    """Lignes situées dans une période déclarée non fiable (quelle que soit leur valeur).
    Chaque période : identifiants de série (tous facultatifs : absent = toutes), start, end."""
    d = cfg.data
    mask = pd.Series(False, index=df.index)
    if not d.unreliable_periods:
        return mask
    periods = pd.DataFrame(d.unreliable_periods)
    for c in d.series_cols:
        if c not in periods:
            periods[c] = None
    full = periods[d.series_cols].notna().all(axis=1)
    dates = df[d.date_col]
    if full.any():   # périodes propres à une série : jointure (vectorisée)
        per = periods[full].astype({c: str for c in d.series_cols})
        left = df[d.series_cols].astype(str).assign(_row=np.arange(len(df)), _date=dates.to_numpy())
        j = left.merge(per, on=d.series_cols, how="inner")
        hit = j[(j["_date"] >= pd.to_datetime(j["start"])) & (j["_date"] <= pd.to_datetime(j["end"]))]["_row"]
        mask.iloc[hit.unique()] = True
    for _, p in periods[~full].iterrows():   # périodes larges (une famille, tout le magasin…)
        m = (dates >= pd.Timestamp(p["start"])) & (dates <= pd.Timestamp(p["end"]))
        for c in d.series_cols:
            if p[c] is not None and pd.notna(p[c]):
                m &= df[c].astype(str) == str(p[c])
        mask |= m
    return mask


def mask_unreliable(df: pd.DataFrame, cfg: Config) -> Tuple[pd.DataFrame, int]:
    """Périodes déclarées non fiables (ventes mal enregistrées) : cible inconnue (NaN)."""
    d = cfg.data
    if not d.unreliable_periods:
        return df, 0
    mask = unreliable_mask(df, cfg) & df[d.target].notna()
    if mask.any():
        df = df.copy()
        df.loc[mask, d.target] = np.nan
    return df, int(mask.sum())


def complete_calendar(df: pd.DataFrame, cfg: Config, end: Optional[pd.Timestamp] = None) -> Tuple[pd.DataFrame, int]:
    """Calendrier quotidien continu par série. Les jours ajoutés ont une cible
    vide (NaN) : on ne fabrique pas de ventes. Les variables connues à l'avance
    sont prolongées (prix) ou mises à 0 (promo).

    `end` (M04-L08, ML-29) : chaque série est prolongée jusqu'à ce jour (origine commune de la prévision) ; une
    série arrêtée plus tôt reçoit des jours INCONNUS, jamais des ventes nulles."""
    d = cfg.data
    end = pd.Timestamp(end) if end is not None else None
    extend = bool(end is not None and len(df)
                  and (df.groupby(d.series_cols, sort=False)[d.date_col].max() < end).any())
    if not extend and len(df) and not df[d.series_cols].isna().any().any():
        # chemin rapide : aucune série n'a de jour manquant -> seul le tri est nécessaire
        g = df.groupby(d.series_cols, sort=False)[d.date_col]
        span = (g.transform("max") - g.transform("min")).dt.days + 1
        if (span == g.transform("size")).all():
            return df.sort_values([*d.series_cols, d.date_col], kind="stable").reset_index(drop=True), 0
    parts, added = [], 0
    for key, part in df.groupby(d.series_cols, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        last = part[d.date_col].max() if end is None else max(part[d.date_col].max(), end)
        full = pd.date_range(part[d.date_col].min(), last, freq="D")
        if len(full) != len(part):
            added += len(full) - len(part)
            part = part.set_index(d.date_col).reindex(full).rename_axis(d.date_col).reset_index()
            for c, v in zip(d.series_cols, key):
                part[c] = v
            if "price" in part.columns:
                part["price"] = part["price"].ffill()
            if "on_promo" in part.columns:
                part["on_promo"] = part["on_promo"].fillna(0)
        parts.append(part)
    out = pd.concat(parts, ignore_index=True) if parts else df
    return out.sort_values([*d.series_cols, d.date_col]).reset_index(drop=True), added


def series_key(df: pd.DataFrame, cfg: Config) -> pd.Series:
    return join_key(df, cfg.data.series_cols)


def excluded_mask(df: pd.DataFrame, cfg: Config) -> pd.Series:
    keys = {" / ".join(k) for k in cfg.data.excluded_keys()}
    if not keys:
        return pd.Series(False, index=df.index)
    return series_key(df, cfg).isin(keys)


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------

@dataclass
class SalesData:
    df: pd.DataFrame                                 # toutes les périodes chargées, colonne `split`
    boundaries: Dict[str, Tuple[pd.Timestamp, pd.Timestamp]]
    checksums: Dict[str, str]
    warnings: List[str] = field(default_factory=list)
    n_excluded_rows: int = 0
    # M04-L01 : politique de cible appliquée, effectifs admissibles et exclus (src.forecasting.target)
    target_report: Dict[str, object] = field(default_factory=dict)

    def period(self, split: str) -> pd.DataFrame:
        return self.df[self.df["split"] == split]

    def until(self, split: str) -> pd.DataFrame:
        """Toutes les lignes jusqu'à la fin de `split` incluse."""
        return self.df[self.df["split_order"] <= SPLITS.index(split)]


def load_sales(
    cfg: Optional[Config] = None,
    splits: Iterable[str] = SPLITS,
    verify: bool = True,
    drop_excluded: bool = True,
    policy=None,
) -> SalesData:
    """Charge les périodes demandées. Pour l'entraînement, ne demandez PAS 'test'
    (`splits=("train", "validation")`) : le test reste scellé jusqu'à l'évaluation finale.

    M04-L01 : la cible est préparée par `src.forecasting.target.prepare` (politique de la configuration) :
    la colonne cible porte la valeur d'apprentissage, `EVAL_TARGET` la valeur d'évaluation. `policy` : celle
    d'un run (évaluation, production) ; par défaut celle de la configuration (nouvel entraînement)."""
    from src.forecasting.target import M_STOCKOUT, M_UNRELIABLE, prepare
    cfg = cfg or load_config()
    d = cfg.data
    splits = [s for s in SPLITS if s in set(splits)]
    checksums = verify_checksums(cfg, splits) if verify else {}

    frames, warnings, boundaries = [], [], {}
    for split in splits:
        df, w = validate_frame(read_split(cfg, split), cfg, name=d.files[split])
        warnings += w
        df["split"] = split
        df["split_order"] = SPLITS.index(split)
        boundaries[split] = (df[d.date_col].min(), df[d.date_col].max())
        frames.append(df)

    ordered = [boundaries[s] for s in splits]
    for (s1, (_, end1)), (s2, (start2, _)) in zip(zip(splits, ordered), zip(splits[1:], ordered[1:])):
        if start2 <= end1:
            raise DataValidationError(f"Les périodes {s1} et {s2} se chevauchent ({start2.date()} <= {end1.date()})")
        if start2 != end1 + pd.Timedelta(days=1):
            warnings.append(f"Trou entre {s1} et {s2} : {end1.date()} -> {start2.date()}")

    df = pd.concat(frames, ignore_index=True)
    amb = ambiguous_keys(df, d.series_cols)
    if amb:     # M04-L04 (ML-23) : combinaisons réparties entre fichiers de découpage
        raise DataValidationError(ambiguity_message(amb, d.series_cols))
    dup = df.duplicated([*d.series_cols, d.date_col])
    if dup.any():
        raise DataValidationError(f"{int(dup.sum())} (série, date) présentes dans plusieurs périodes")
    df, added = complete_calendar(df, cfg)
    if added:
        df["split"] = df["split"].ffill()
        df["split_order"] = df["split"].map(SPLITS.index)
        warnings.append(f"{added} jour(s) manquant(s) ajouté(s) au calendrier avec une cible vide")

    n_excl = 0
    if drop_excluded:
        mask = excluded_mask(df, cfg)
        n_excl = int(mask.sum())
        df = df[~mask].reset_index(drop=True)
    df, report = prepare(df, cfg, policy)
    report["excluded_series_rows"] = n_excl
    report["calendar_added_rows"] = int(added)
    excl = report["train"]["excluded"]
    if excl.get(M_STOCKOUT):
        warnings.append(f"{excl[M_STOCKOUT]} jour(s) en rupture de stock exclus (demande inconnue)")
    if excl.get(M_UNRELIABLE):
        warnings.append(f"{excl[M_UNRELIABLE]} jour(s) en période non fiable exclus")
    for w in warnings:
        logger.warning(w)
    return SalesData(df=df, boundaries=boundaries, checksums=checksums, warnings=warnings, n_excluded_rows=n_excl,
                     target_report=report)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Import / contrôle des données sources.")
    p.add_argument("--import-sources", action="store_true", help="Copier les fichiers d'origine + empreintes")
    p.add_argument("--force", action="store_true")
    p.add_argument("--check", action="store_true", help="Charger et résumer les données")
    args = p.parse_args(argv)
    cfg = load_config()
    if args.import_sources:
        from src.workspace.jobs import workspace_operation_lock
        with workspace_operation_lock(cfg.source_file, blocking=False):
            imported = import_sources(cfg, force=args.force)
        for name, h in imported.items():
            print(f"{name}: sha256={h[:16]}...")
    if args.check or not args.import_sources:
        data = load_sales(cfg, drop_excluded=False)
        d = cfg.data
        for split, (a, b) in data.boundaries.items():
            part = data.period(split)
            print(f"{split:<10} {a.date()} -> {b.date()}  {len(part):>6} lignes  "
                  f"{part.groupby(d.series_cols).ngroups} séries")
        print(f"Quarantaine : {[' / '.join(k) for k in d.excluded_keys()]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

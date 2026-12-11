"""Nettoyage des donnees brutes pour series temporelles de vente.

Pipeline (serie par serie) : harmonisation des dates, calendrier quotidien
complet, remplissage des valeurs manquantes, plafonnement des outliers.

Entrees / sorties (contrat):
- Entree attendue : CSV brut produit par `ingest.py`, nomme `*_ingest.csv`
  (colonnes minimales `date`, `value`).
- Sortie : CSV nettoye ecrit dans `data/interim` sous le nom `*_clean.csv`.

Exemple d'utilisation :
    python src/data/clean.py --in data/raw --out data/interim --fill ffill --outlier 3.0
"""

import os
from typing import Optional, List

import numpy as np
import pandas as pd


def detect_group_cols(df: pd.DataFrame) -> List[str]:
    """Return the series identifier columns present in `df`.

    `store_id`/`product_id` are used when present; the generic `id` column
    produced by ingestion is used as a fallback identifier.
    """
    cols = [c for c in ("store_id", "product_id") if c in df.columns]
    if "id" in df.columns and len(cols) < 2:
        cols = ["id"] + cols
    return cols


def harmonize_dates(
    df: pd.DataFrame,
    date_col: str = "date",
    fmt: Optional[str] = None,
    group_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Convertit la colonne de date en `pd.Timestamp`, supprime le fuseau,
    supprime les dates invalides et trie par serie puis par date."""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], format=fmt, errors="coerce")
    try:
        if df[date_col].dt.tz is not None:
            df[date_col] = df[date_col].dt.tz_convert(None)
    except Exception:
        pass
    df = df.dropna(subset=[date_col])
    df[date_col] = df[date_col].dt.normalize()
    sort_cols = [c for c in (group_cols or []) if c in df.columns] + [date_col]
    return df.sort_values(by=sort_cols).reset_index(drop=True)


def _group_or_frame(df: pd.DataFrame, group_cols: Optional[List[str]]):
    cols = [c for c in (group_cols or []) if c in df.columns]
    return df.groupby(cols, sort=False, dropna=False) if cols else None


def fill_missing(
    df: pd.DataFrame,
    strategy: str = "ffill",
    numeric_cols: Optional[List[str]] = None,
    group_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Remplit les valeurs manquantes selon une strategie simple, serie par serie.

    strategy: 'ffill', 'bfill', 'mean' ou 'zero'.
    Avec `group_cols`, le remplissage ne traverse jamais deux series differentes.
    """
    if strategy not in ("ffill", "bfill", "mean", "zero"):
        raise ValueError(f"Strategie inconnue : {strategy}")
    df = df.copy()
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    group_cols = [c for c in (group_cols or []) if c in df.columns]
    numeric_cols = [c for c in numeric_cols if c not in group_cols]
    grouped = _group_or_frame(df, group_cols)

    for c in numeric_cols:
        src = grouped[c] if grouped is not None else df[c]
        if strategy == "ffill":
            df[c] = src.ffill()
        elif strategy == "bfill":
            df[c] = src.bfill()
        elif strategy == "mean":
            means = src.transform("mean") if grouped is not None else df[c].mean()
            df[c] = df[c].fillna(means)
        else:
            df[c] = df[c].fillna(0)

    non_numeric = [c for c in df.columns if c not in numeric_cols and c not in group_cols]
    if non_numeric:
        if grouped is not None:
            df[non_numeric] = grouped[non_numeric].ffill()
            df[non_numeric] = _group_or_frame(df, group_cols)[non_numeric].bfill()
        else:
            df[non_numeric] = df[non_numeric].ffill().bfill()

    return df


def complete_dates(
    df: pd.DataFrame,
    date_col: str = "date",
    group_cols: Optional[List[str]] = None,
    freq: str = "D",
) -> pd.DataFrame:
    """Ajoute les dates manquantes (calendrier continu) dans chaque serie.

    Les lignes ajoutees ont des valeurs manquantes (a remplir ensuite) ; les
    colonnes d'identifiant de serie sont recopiees. Indispensable pour que
    `shift(k)` corresponde bien a k jours dans le calcul des lags.
    Les dates en double dans une meme serie sont agregees (somme des colonnes
    numeriques, premiere valeur sinon).
    """
    group_cols = [c for c in (group_cols or []) if c in df.columns]
    df = _aggregate_duplicates(df, date_col, group_cols)

    def _reindex(part: pd.DataFrame) -> pd.DataFrame:
        full = pd.date_range(part[date_col].min(), part[date_col].max(), freq=freq)
        out = part.set_index(date_col).reindex(full)
        out.index.name = date_col
        for c in group_cols:
            out[c] = part[c].iloc[0]
        return out.reset_index()

    if not group_cols:
        return _reindex(df) if len(df) else df
    parts = [_reindex(part) for _, part in df.groupby(group_cols, sort=False, dropna=False)]
    out = pd.concat(parts, ignore_index=True) if parts else df
    return out[df.columns.tolist()]


def _aggregate_duplicates(df: pd.DataFrame, date_col: str, group_cols: List[str]) -> pd.DataFrame:
    keys = group_cols + [date_col]
    if not df.duplicated(subset=keys).any():
        return df
    agg = {}
    for c in df.columns:
        if c in keys:
            continue
        if c in ("value", "quantity", "revenue"):
            agg[c] = "sum"
        elif pd.api.types.is_numeric_dtype(df[c]):
            agg[c] = "mean"
        else:
            agg[c] = "first"
    return df.groupby(keys, sort=False, dropna=False).agg(agg).reset_index()[df.columns.tolist()]


def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Renvoie un masque booleen indiquant les outliers selon le z-score."""
    s = series.dropna()
    if s.empty:
        return pd.Series([False] * len(series), index=series.index)
    mean = s.mean()
    std = s.std()
    if std == 0 or np.isnan(std):
        return pd.Series([False] * len(series), index=series.index)
    z = (series - mean) / std
    return z.abs() > threshold


def remove_outliers(df: pd.DataFrame, col: str, threshold: float = 3.0) -> pd.DataFrame:
    """Supprime les lignes ou `col` est un outlier selon le z-score (global).

    Attention : supprimer des lignes cree des trous dans les series ;
    `clean_dataframe` utilise `cap_outliers` a la place.
    """
    mask = detect_outliers_zscore(df[col], threshold=threshold)
    return df.loc[~mask].reset_index(drop=True)


def cap_outliers(
    df: pd.DataFrame,
    col: str,
    threshold: float = 3.0,
    group_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Plafonne `col` a moyenne +/- threshold * ecart-type, serie par serie.

    Les statistiques sont calculees par serie (un gros produit n'est pas
    traite comme un outlier d'un petit) et les lignes sont conservees pour
    ne pas casser la continuite temporelle.
    """
    df = df.copy()
    grouped = _group_or_frame(df, group_cols)
    if grouped is not None:
        mean = grouped[col].transform("mean")
        std = grouped[col].transform("std").fillna(0)
    else:
        mean = df[col].mean()
        std = df[col].std()
        std = 0 if pd.isna(std) else std
    lower = mean - threshold * std
    upper = mean + threshold * std
    df[col] = df[col].clip(lower=lower, upper=upper)
    return df


def _sanitize_quantity(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Repare les quantites aberrantes et recalcule `value = price * quantity`.

    Les quantites corrompues (ex. 1e15) sont remplacees par la mediane du
    produit (ou la mediane globale).
    """
    if "quantity" not in df.columns:
        return df
    df = df.copy()
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").astype(float)
    ABS_QTY_CAP = 10000  # reasonable absolute upper bound for a single-day sale
    sane = df["quantity"].where(df["quantity"] <= ABS_QTY_CAP)
    global_med = sane.median()
    if "product_id" in df.columns:
        per_prod_med = sane.groupby(df["product_id"]).transform("median").fillna(global_med)
    else:
        per_prod_med = pd.Series(global_med, index=df.index)

    # Corrupted rows: absurd absolute quantity, or far above the product's
    # typical level (REL_QTY_FACTOR x its median, e.g. runaway exponential growth)
    REL_QTY_FACTOR = 20
    bad_qty_mask = (df["quantity"] > ABS_QTY_CAP) | (
        (per_prod_med > 0) & (df["quantity"] > REL_QTY_FACTOR * per_prod_med)
    )
    if bad_qty_mask.any():
        df.loc[bad_qty_mask, "quantity"] = per_prod_med[bad_qty_mask]
    df["quantity"] = df["quantity"].fillna(global_med)

    if "price" in df.columns and value_col in df.columns:
        expected = pd.to_numeric(df["price"], errors="coerce") * df["quantity"]
        # Replace value when quantity was repaired, or when it is missing, zero,
        # or more than 100x the expected amount
        mismatch = (
            bad_qty_mask | df[value_col].isna() | (df[value_col] == 0) | (df[value_col] > expected * 100)
        )
        mismatch &= expected.notna()
        if mismatch.any():
            df.loc[mismatch, value_col] = expected.loc[mismatch]
    return df


def clean_dataframe(
    df: pd.DataFrame,
    date_col: str = "date",
    value_col: str = "value",
    fill_strategy: str = "ffill",
    outlier_threshold: Optional[float] = 3.0,
    group_cols: Optional[List[str]] = None,
    complete_missing_dates: bool = True,
) -> pd.DataFrame:
    """Pipeline de nettoyage, applique serie par serie.

    1. dates harmonisees, dates invalides supprimees, tri par serie + date
    2. quantites aberrantes reparees (si `quantity` existe)
    3. calendrier quotidien complete dans chaque serie (doublons agreges)
    4. valeurs manquantes remplies (sans traverser les series)
    5. outliers de `value_col` plafonnes par serie (z-score)

    `group_cols` est detecte automatiquement (store_id/product_id/id) si absent.
    """
    df = df.copy()
    if group_cols is None:
        group_cols = detect_group_cols(df)
    group_cols = [c for c in group_cols if c in df.columns]

    if value_col in df.columns:
        df[value_col] = pd.to_numeric(df[value_col], errors="coerce")

    if date_col in df.columns:
        df = harmonize_dates(df, date_col=date_col, group_cols=group_cols)
        df = _sanitize_quantity(df, value_col)
        if complete_missing_dates and len(df):
            df = complete_dates(df, date_col=date_col, group_cols=group_cols)
    else:
        df = _sanitize_quantity(df, value_col)

    df = fill_missing(
        df,
        strategy=fill_strategy,
        numeric_cols=[value_col] if value_col in df.columns else None,
        group_cols=group_cols,
    )

    if outlier_threshold is not None and outlier_threshold > 0 and value_col in df.columns:
        df = cap_outliers(df, col=value_col, threshold=outlier_threshold, group_cols=group_cols)

    return df.reset_index(drop=True)


def save_interim(df: pd.DataFrame, out_path: str) -> str:
    """Enregistre le DataFrame en CSV, cree les dossiers si necessaire. Retourne le chemin."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def parse_args(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Execute le nettoyage sur des CSV (defaut : data/raw -> data/interim)")
    parser.add_argument("--in", dest="input", default="data/raw", help="Fichier ou dossier d'entree (defaut : data/raw)")
    parser.add_argument("--out", dest="output", default="data/interim", help="Dossier de sortie (defaut : data/interim)")
    parser.add_argument("--fill", dest="fill", default="ffill", choices=["ffill", "bfill", "mean", "zero"], help="Strategie de remplissage des valeurs manquantes")
    parser.add_argument("--outlier", dest="outlier", type=float, default=3.0, help="Seuil z-score (par serie) pour plafonner les outliers (0 pour desactiver)")
    parser.add_argument("--pattern", dest="pattern", default="*_ingest.csv", help="Pattern glob pour selectionner les fichiers d'entree")
    parser.add_argument("--no-verbose", dest="verbose", action="store_false", help="Desactiver les messages")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    input_path = args.input
    output_dir = args.output
    fill_strategy = args.fill
    outlier_threshold = args.outlier
    pattern = args.pattern
    verbose = args.verbose

    from pathlib import Path

    inp = Path(input_path)
    outd = Path(output_dir)

    try:
        if inp.is_file():
            df = pd.read_csv(inp)
            cleaned = clean_dataframe(
                df,
                date_col="date",
                value_col="value",
                fill_strategy=fill_strategy,
                outlier_threshold=(None if outlier_threshold == 0 else outlier_threshold),
            )
            out_name = f"{inp.stem.replace('_ingest', '')}_clean{inp.suffix}"
            outp = outd / out_name
            save_interim(cleaned, str(outp))
            if verbose:
                print(f"[clean] ecrit {outp}")
        elif inp.is_dir():
            files = list(inp.glob(pattern))
            if not files:
                print(f"[clean] aucun fichier correspondant a {pattern} dans {inp}")
                return 2
            outd.mkdir(parents=True, exist_ok=True)
            for f in files:
                try:
                    df = pd.read_csv(f)
                except Exception as e:
                    print(f"[clean] ignore {f} : {e}")
                    continue
                cleaned = clean_dataframe(
                    df,
                    date_col="date",
                    value_col="value",
                    fill_strategy=fill_strategy,
                    outlier_threshold=(None if outlier_threshold == 0 else outlier_threshold),
                )
                out_name = f"{f.stem.replace('_ingest', '')}_clean{f.suffix}"
                outp = outd / out_name
                save_interim(cleaned, str(outp))
                if verbose:
                    print(f"[clean] ecrit {outp}")
        else:
            print(f"[clean] entree invalide : {inp}")
            return 2
    except Exception as e:
        print(f"[clean] erreur : {e}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

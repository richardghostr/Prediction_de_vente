"""Nettoyage des ventes importées : ce qu'un export de caisse ou d'ERP contient d'ordinaire.

Deux temps, communs à l'import d'un fichier seul et à l'assemblage de plusieurs fichiers :

1. `clean_lines` — sur les lignes brutes, quand toutes les colonnes du fichier sont encore là :
   - lignes en double à l'identique (double export), seulement si le fichier a un identifiant de ligne ;
   - commandes annulées (colonne « statut » : annulé, cancelled…) ;
   - commandes de test (« TEST », « TEST-0001 » dans une colonne) ;
   - codes magasin / produit écrits de plusieurs façons (« s01 », « S1 », « S01 ␣ », « P-03 ») réunis ;
   - magasin manquant retrouvé dans une autre colonne qui le contient (« S05-20231214-0005 »).
2. `clean_values` — sur les valeurs lues (date, quantité, prix) :
   - dates isolées loin de l'historique (1970-01-01 d'un ERP, année 2062 mal tapée) écartées ;
   - retours (quantités négatives) d'un fichier ligne à ligne : ce ne sont pas des ventes du jour ;
   - quantités rondes démesurées (100, 200… quand l'article se vend par 1 à 3) : jour laissé inconnu ;
   - prix démesurés (saisis en centimes) ou dérisoires : prix inconnu ce jour-là.

Rien n'est inventé : une valeur douteuse est écartée ou laissée inconnue, jamais « corrigée » au
jugé. Le fichier déposé est conservé tel quel ; chaque opération est comptée dans les notes.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


from src.ingestion.exact import factorize as exact_factorize

CANCEL_WORDS = ("annul", "cancel", "void", "supprim", "abandon")
STATUS_NAMES = ("statut", "status", "etat", "state")
PERCENT_NAMES = ("remise", "discount", "rabais", "reduc", "percent", "pct", "taux")
TEST_VALUE = re.compile(r"^test(?:[-_ #]?\d+)?$", re.IGNORECASE)
ISO = r"^\d{4}-\d{1,2}-\d{1,2}"
DMY = r"^(\d{1,2})([/.\-])(\d{1,2})\2(\d{2,4})(?:[ T].*)?$"
TRUE_WORDS = {"true", "vrai", "yes", "oui", "y", "o", "x"}
FALSE_WORDS = {"false", "faux", "no", "non", "n", ""}


def _int(n: int) -> str:
    return f"{int(n):,}".replace(",", " ")


def _plain(s: str) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()


def to_number(s: pd.Series) -> pd.Series:
    """« 12,5 », « 1 200 », « 15% » → nombres ; le reste → NaN (lecteur M03-L02 : même règle que l'import)."""
    from src.ingestion import numbers, reader
    if reader.enabled():
        return numbers.to_float_series(s, strip_percent=True)
    return _legacy_to_number(s)


def _legacy_to_number(s: pd.Series) -> pd.Series:
    if s.dtype != object:
        return pd.to_numeric(s, errors="coerce").astype(float)
    t = s.astype(str).str.strip().str.replace(r"[\s  %]", "", regex=True).str.replace(",", ".", regex=False)
    return pd.to_numeric(t.replace({"": np.nan, "nan": np.nan, "None": np.nan}), errors="coerce").astype(float)


# ---------------------------------------------------------------------------
# Dates : plusieurs formats dans une même colonne
# ---------------------------------------------------------------------------
FORMAT_LABELS = {"iso": "AAAA-MM-JJ", "/4": "JJ/MM/AAAA", "/2": "JJ/MM/AA", "-4": "JJ-MM-AAAA",
                 "-2": "JJ-MM-AA", ".4": "JJ.MM.AAAA", ".2": "JJ.MM.AA"}


def parse_text_dates(txt: pd.Series, order: Optional[str] = None) -> Tuple[pd.Series, Dict[str, int]]:
    """Dates écrites en texte, formats mêlés ligne à ligne (un ERP qui change de format en cours de
    route) : AAAA-MM-JJ[ hh:mm], JJ/MM/AAAA, JJ-MM-AA… L'ordre jour/mois est décidé par format :
    par les valeurs (un « mois » > 12) ou par l'ordre confirmé ; sinon ces dates restent inconnues (NaT) et la
    question est posée en amont (profil, assemblage), jamais tranchée d'office (ING-21, D29).
    `order` (« day_first » / « month_first ») : ordre confirmé par l'utilisateur quand le profil de lecture
    a trouvé la colonne ambiguë ; il s'impose alors aux formats JJ/MM.
    Renvoie (dates à minuit, format de chaque valeur : « iso », « /4 », « -2 »…, « ? » si ambiguë sans
    ordre confirmé (date inconnue) ou « » si illisible)."""
    txt = txt.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=txt.index, dtype="datetime64[ns]")
    fmt = pd.Series("", index=txt.index, dtype=object)
    ambiguous = pd.Series(False, index=txt.index)
    iso = txt.str.match(ISO)
    if iso.any():
        out[iso] = pd.to_datetime(txt[iso].str.extract(r"^(\d{4}-\d{1,2}-\d{1,2})")[0],
                                  errors="coerce", format="%Y-%m-%d")
        fmt[iso] = "iso"
    parts = txt[~iso].str.extract(DMY)
    parts = parts[parts[0].notna()]
    if len(parts):
        a, b, y = (pd.to_numeric(parts[i]).astype(int) for i in (0, 2, 3))
        short = parts[3].str.len() <= 2
        y = y.where(~short, np.where(y <= pd.Timestamp.now().year % 100 + 1, 2000 + y, 1900 + y))
        sig = parts[1] + np.where(short, "2", "4")
        for key in sig.unique():
            m = sig == key
            if order in ("day_first", "month_first"):       # ordre confirmé par l'utilisateur (M03-L02)
                month_first = order == "month_first"
            elif (b[m] > 12).any() or (a[m] > 12).any():                # les valeurs tranchent
                month_first = bool((b[m] > 12).any() and not (a[m] > 12).any())
            elif (a[m] == b[m]).all():                                  # jour = mois partout : sans ambiguïté
                month_first = False
            else:       # aucun nombre > 12 et aucun ordre confirmé : dates inconnues, jamais choisies (ING-21, D29)
                both = m & a.between(1, 12) & b.between(1, 12)
                ambiguous[both[both].index] = True
                continue
            day, month = (b[m], a[m]) if month_first else (a[m], b[m])
            idx = m[m].index
            out[idx] = pd.to_datetime(pd.DataFrame({"year": y[m], "month": month, "day": day}), errors="coerce")
            fmt[idx] = key + ("m" if month_first else "")
    fmt[out.isna()] = ""
    fmt[ambiguous] = "?"          # lisible dans les deux ordres : en attente d'une réponse, pas illisible
    return out, fmt


def describe_formats(counts: Dict[str, int]) -> str:
    total = sum(counts.values()) or 1
    items = sorted(counts.items(), key=lambda kv: -kv[1])

    def label(k: str) -> str:
        lab = FORMAT_LABELS.get(k.rstrip("m"), k)
        return lab.replace("JJ", "§").replace("MM", "JJ").replace("§", "MM") if k.endswith("m") else lab
    if len(items) == 1:
        return label(items[0][0])
    return ", ".join(f"{label(k)} ({n / total * 100:.0f} %)".replace(".", ",") for k, n in items)


# ---------------------------------------------------------------------------
# Codes magasin / produit
# ---------------------------------------------------------------------------
def _code_key(v: str) -> str:
    """« s01 », « S1 », « S-01 », « S01 ␣ » → « S1 » : même code."""
    s = re.sub(r"[^A-Z0-9]", "", _plain(v).upper())
    return re.sub(r"\d+", lambda m: str(int(m.group())), s)


def unify_codes(s: pd.Series) -> Tuple[pd.Series, int, List[str]]:
    """Réunit les écritures d'un même code ; garde la plus fréquente. (série, lignes réécrites, exemples)."""
    filled = s.notna() & (s.astype(str).str.strip() != "")
    raw = s[filled].astype(str)
    freq = raw.str.strip().value_counts()
    keys = pd.Series({v: _code_key(v) for v in raw.unique()})
    best: Dict[str, str] = {}
    for v, n in freq.items():               # du plus fréquent au moins fréquent
        best.setdefault(_code_key(v), v)
    canon = raw.map(lambda v: best.get(keys[v]) or v.strip())
    out = s.astype(object).copy()
    out[filled] = canon
    out[~filled] = np.nan
    changed = canon != raw
    pairs = pd.DataFrame({"a": raw[changed], "b": canon[changed]}).value_counts().index
    shown = lambda v: re.sub(r"^\s+|\s+$", lambda m: "␣" * len(m.group()), v)  # noqa: E731 — espaces visibles
    # exemples variés : d'abord des écritures vraiment différentes (casse, tiret, zéro), puis les espaces
    pairs = sorted(pairs, key=lambda p: p[0].strip() == p[1])
    examples = [f"« {shown(a)} » → « {b} »" for a, b in pairs[:4]]
    return out, int(changed.sum()), examples


def date_formats(s: pd.Series) -> str:
    """Formats de date d'une colonne, comptés sur les lignes : « AAAA-MM-JJ (82 %), JJ/MM/AAAA (17 %) »."""
    codes, uniq = exact_factorize(s.astype(str).str.strip())
    _, fmt = parse_text_dates(pd.Series(uniq))
    rows = pd.Series(fmt.to_numpy()[codes[codes >= 0]])
    return describe_formats(rows[rows != ""].value_counts().to_dict())


# ---------------------------------------------------------------------------
# 1. Lignes brutes
# ---------------------------------------------------------------------------
def clean_lines(raw: pd.DataFrame, cols: Dict[str, Optional[str]]) -> Tuple[pd.DataFrame, List[str]]:
    """`cols` : information → colonne du fichier (date, store_id, product_id, quantity…).
    Renvoie les lignes gardées (codes magasin/produit unifiés) et les notes."""
    notes: List[str] = []
    used = {c for c in cols.values() if c}
    other = [c for c in raw.columns if c not in used]
    df = raw

    # double export : seulement si une colonne identifie chaque ligne — elle ne se répète que là où
    # toute la ligne se répète (sinon deux ventes identiques le même jour sont légitimes)
    dup = df.duplicated()
    if dup.any():
        distinct = int((~dup).sum())
        line_id = any(df[c].nunique(dropna=False) == distinct >= 0.5 * len(df) for c in other)
        if line_id:
            df = df[~dup]
            notes.append(f"{_int(dup.sum())} ligne(s) en double à l'identique (même numéro de ligne, "
                         "export répété) comptée(s) une seule fois.")

    for c in other:
        if not any(w in _plain(c) for w in STATUS_NAMES):
            continue
        st = df[c].astype(str).map(_plain).str.strip()
        cancel = st.str.startswith(CANCEL_WORDS)
        if cancel.any():
            shown = df.loc[cancel, c].astype(str).str.strip().value_counts().index[:3]
            df = df[~cancel]
            notes.append(f"{_int(cancel.sum())} ligne(s) de commandes annulées écartée(s) "
                         f"(colonne « {c} » : {', '.join('« ' + v + ' »' for v in shown)}) : "
                         "ce ne sont pas des ventes.")

    test = pd.Series(False, index=df.index)
    hit_cols = []
    for c in other:
        if df[c].dtype != object:
            continue
        m = df[c].astype(str).str.strip().str.match(TEST_VALUE)
        if m.any():
            test |= m
            hit_cols.append(c)
    if test.any():
        df = df[~test]
        notes.append(f"{_int(test.sum())} ligne(s) de commandes de test écartée(s) (valeur « TEST » dans "
                     f"{', '.join('« ' + c + ' »' for c in hit_cols[:3])}).")

    df = df.copy()
    for k, what in (("store_id", "magasin"), ("product_id", "produit")):
        c = cols.get(k)
        if not c or c not in df:
            continue
        df[c], changed, ex = unify_codes(df[c])
        if changed:
            notes.append(f"{_int(changed)} code(s) {what} écrit(s) autrement (majuscules, espaces, tirets, zéros) "
                         f"réunis : {', '.join(ex)}.")
    c = cols.get("store_id")
    if c and c in df and df[c].isna().any():
        found, src = _recover_store(df, c, other)
        if found:
            notes.append(f"{_int(found)} ligne(s) sans magasin : magasin retrouvé dans la colonne « {src} ».")
    return df, notes


def _recover_store(df: pd.DataFrame, c: str, other: List[str]) -> Tuple[int, str]:
    """Magasin manquant : une autre colonne (n° de commande « S05-2023… ») contient le code magasin
    sur au moins 90 % des lignes où il est connu → on l'y lit."""
    known = df[c].notna()
    stores = {_code_key(v): v for v in df.loc[known, c].unique()}
    smp = df[known].sample(min(int(known.sum()), 20000), random_state=0)
    for o in other:
        if df[o].dtype != object:
            continue
        toks = smp[o].astype(str).str.upper().str.split(r"[^A-Z0-9]+", regex=True)
        ok = [any(_code_key(t) == _code_key(s) for t in tk) for tk, s in zip(toks, smp[c])]
        if not ok or np.mean(ok) < 0.9:
            continue
        miss = df.index[~known]
        cand = df.loc[miss, o].astype(str).str.upper().str.split(r"[^A-Z0-9]+", regex=True)
        got = cand.map(lambda tk: ({stores[_code_key(t)] for t in tk if _code_key(t) in stores} or {None}))
        val = got.map(lambda st: next(iter(st)) if len(st) == 1 else None).dropna()
        df.loc[val.index, c] = val           # df : copie locale de clean_lines
        return len(val), o
    return 0, ""


# ---------------------------------------------------------------------------
# Promotion / remise
# ---------------------------------------------------------------------------
def to_promo(s: pd.Series, name: str = "") -> Tuple[pd.Series, List[str]]:
    """Promotion : oui/non, nombre d'articles en promotion ou taux de remise. Une remise est lue en
    pourcentage (« 15% », « 15 » et « 0,15 » → 15) ; une remise négative ou au-delà de 100 % est
    impossible : ligne comptée sans promotion. Jamais bloquant."""
    notes: List[str] = []
    if s.dtype == bool:
        return s.astype(float), notes
    txt = s.astype(str).str.strip().str.lower()
    num = to_number(s)
    num[txt.isin(TRUE_WORDS)] = 1.0
    num[txt.isin(FALSE_WORDS) | s.isna()] = 0.0
    percent = bool(txt.str.endswith("%").any()) or any(w in _plain(name) for w in PERCENT_NAMES)
    if percent:
        pos = num[num > 0]
        if len(pos) and pos.median() > 1:
            frac = (num > 0) & (num < 1)
            if frac.any():
                num[frac] = num[frac] * 100
                notes.append(f"{_int(frac.sum())} remise(s) écrite(s) en fraction (0,15) lue(s) comme un "
                             "pourcentage (15 %).")
        bad = (num < 0) | (num > 100)
        what = "remise(s) impossible(s) (négative ou au-delà de 100 %)"
    else:
        bad = num < 0
        what = "valeur(s) de promotion négative(s)"
    if bad.any():
        num[bad] = 0.0
        notes.append(f"{_int(bad.sum())} {what} : ligne(s) comptée(s) sans promotion.")
    unread = num.isna()
    if unread.any():
        num[unread] = 0.0
        notes.append(f"{_int(unread.sum())} valeur(s) de promotion illisible(s) : comptée(s) sans promotion.")
    return num, notes


# ---------------------------------------------------------------------------
# 2. Valeurs lues
# ---------------------------------------------------------------------------
def date_outliers(dates: pd.Series, gap_days: int = 60, share: float = 0.02) -> pd.Series:
    """Lignes dont la date est isolée loin de l'historique (paquet de dates séparé du reste par plus
    de `gap_days` jours et pesant moins de `share` des lignes) : 1970-01-01, année 2062…"""
    d = dates.dropna()
    if d.empty:
        return pd.Series(False, index=dates.index)
    u = d.value_counts().sort_index()
    cluster = (u.index.to_series().diff().dt.days > gap_days).cumsum()
    size = u.groupby(cluster.values).sum()
    keep = set(size[size >= share * len(d)].index) | {size.idxmax()}
    bad_days = set(u.index[~cluster.isin(keep).values])
    return dates.isin(bad_days)


def clean_values(df: pd.DataFrame, line_level: bool) -> Tuple[pd.DataFrame, List[str]]:
    """`df` : date (Timestamp), store_id, product_id, quantity, price… une ligne par vente ou par jour.
    Ajoute `_unknown` (bool) : ligne qui rend la quantité de son jour inconnue."""
    notes: List[str] = []
    out = df.assign(_unknown=False)

    bad = date_outliers(out["date"])
    if bad.any():
        years = sorted({str(y) for y in out.loc[bad, "date"].dt.year.unique()})
        out = out[~bad]
        notes.append(f"{_int(bad.sum())} ligne(s) à date impossible, isolée(s) loin de l'historique "
                     f"({', '.join(years[:4])}) écartée(s) : date manquante ou mal saisie dans l'export.")

    q = out["quantity"]
    if line_level and (q < 0).any():
        neg = q < 0
        out = out[~neg]
        notes.append(f"{_int(neg.sum())} ligne(s) de retour (quantité négative) écartée(s) : un retour n'est pas "
                     "une vente du jour, la demande prévue est celle des ventes.")

    q = out["quantity"]
    pos = q.where(q > 0)
    p99 = pos.groupby(out["product_id"]).transform(lambda s: s.quantile(0.99))
    typo = (q >= 100) & (q % 100 == 0) & (q > 20 * p99)
    if typo.any():
        out.loc[typo, "_unknown"] = True
        notes.append(f"{_int(typo.sum())} quantité(s) ronde(s) démesurée(s) (100, 200… pour un article vendu "
                     "d'habitude par quelques unités : probable faute de frappe) : quantité de ces jours laissée "
                     "inconnue, ni comptée ni inventée. Les grosses ventes plausibles sont gardées.")

    if "price" in out:
        p = out["price"]
        med = p.where(p > 0).groupby(out["product_id"]).transform("median")
        wild = (p > 20 * med) | (p < med / 20)
        if wild.any():
            out.loc[wild, "price"] = np.nan
            notes.append(f"{_int(wild.sum())} prix démesuré(s) ou dérisoire(s) (saisi en centimes, 0,01 €…) "
                         "considéré(s) comme inconnu(s).")
    return out, notes

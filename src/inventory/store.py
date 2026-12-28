"""Import transactionnel des données opérationnelles et qualification de l'ancienne colonne de stock (M05-L01).

Stockage dans l'espace, à côté des versions de ventes (jamais à leur place) :

```text
<espace>/inventory/manifest.json        lots importés (empreinte, table, effectifs, source, date)
<espace>/inventory/batches/<id>.csv     lignes acceptées d'un lot, immuables
<espace>/inventory/legacy_stock.json    signification déclarée de l'ancienne colonne de stock (facultatif)
```

- **Publication** par `ImportTransaction` (M03-L06) : verrou de publication de l'espace, journal, retour arrière.
  Une panne avant la validation ne laisse ni lot partiel ni manifeste modifié.
- **Idempotence** : l'identifiant d'un lot est l'empreinte de son contenu métier normalisé. Un même lot réimporté
  ne crée rien.
- **Doublons techniques** (lignes identiques) : retirés et comptés. **Conflit** (même clé, même date d'effet, même
  date de connaissance, valeurs différentes) : lignes rejetées. Une correction doit porter une date de connaissance
  plus récente.
- **Date de connaissance** : colonne du fichier ou valeur déclarée à l'import. Jamais déduite en silence.
- **Ancienne colonne de stock** (`stock_col` des ventes) : jamais réinterprétée d'office. Tant que sa signification
  n'est pas déclarée (`qualify_legacy_stock`), elle ne produit aucun relevé ; elle continue seulement à marquer les
  ruptures pour l'apprentissage, comme avant. Les ventes, les versions et les modèles ne sont jamais modifiés ici.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import pandas as pd

from src.inventory import contract as C
from src.inventory import mapping as M
from src.inventory import temporal as T
from src.workspace.publish import ImportTransaction

DIR = "inventory"
MANIFEST = f"{DIR}/manifest.json"
LEGACY = f"{DIR}/legacy_stock.json"
MANIFEST_SCHEMA = "horizon.inventory.manifest/1"
LEGACY_MEANINGS = {
    "final_physique": ("final", "Stock physique relevé en fin de journée"),
    "final_disponible": ("disponible", "Stock disponible relevé en fin de journée"),
    "initial_physique": ("initial", "Stock relevé en début de journée"),
    "inconnu": (None, "Signification inconnue : la colonne ne sert qu'à marquer les ruptures, comme avant"),
}


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def manifest(workspace: Path) -> Dict[str, Any]:
    return _read_json(Path(workspace) / MANIFEST) or {"schema": MANIFEST_SCHEMA, "contract": C.VERSION,
                                                      "batches": []}


def _canonical_csv(frame: pd.DataFrame, kind: str) -> str:
    cols = [f.name for f in C.fields(kind)] + ["validation_status"]
    f = frame[cols].copy()
    for c in f.columns:
        if pd.api.types.is_datetime64_any_dtype(f[c]):
            f[c] = f[c].dt.strftime("%Y-%m-%dT%H:%M:%S")
    f = f.sort_values(cols, kind="stable", na_position="last")
    buf = io.StringIO()
    f.to_csv(buf, index=False, lineterminator="\n", float_format="%.10g")
    return buf.getvalue()


def _dedupe(v: C.Validation) -> C.Validation:
    """Doublons techniques retirés (comptés) ; conflits de valeur sur une même clé-effet-connaissance rejetés."""
    kind = v.kind
    cols = [f.name for f in C.fields(kind)]
    frame = v.frame
    dup = frame.duplicated(subset=cols, keep="first")
    issues = list(v.issues)
    if dup.any():
        issues.append({"code": "doublon_technique", "level": C.WARNING, "count": int(dup.sum()),
                       "rows": [int(i) + 1 for i in frame.index[dup][:5]],
                       "message": "Lignes identiques en double : une seule est gardée."})
        frame = frame[~dup]
    key = [*C.TABLES[kind]["key"], "effective_date", "known_at"]
    ok = frame["validation_status"] != C.REJECTED
    clash = frame[ok].duplicated(subset=key, keep=False).reindex(frame.index, fill_value=False)
    if clash.any():
        issues.append({"code": "conflit_meme_connaissance", "level": C.REJECTED, "count": int(clash.sum()),
                       "rows": [int(i) + 1 for i in frame.index[clash][:5]],
                       "message": "Valeurs différentes pour la même clé, la même date d'effet et la même date de "
                                  "connaissance : rejetées (une correction doit être connue plus tard)."})
        frame = frame.copy()
        frame.loc[clash, "validation_status"] = C.REJECTED
    return C.Validation(kind, frame, issues, int((frame["validation_status"] == C.REJECTED).sum()))


def prepare(kind: str, raw: pd.DataFrame, mapping: Mapping[str, Optional[str]], organization_id: str,
            source: str, known_at: Optional[Any] = None, constants: Optional[Dict[str, Any]] = None,
            reference_units: Optional[Mapping[str, str]] = None) -> C.Validation:
    """Applique une correspondance confirmée et valide la table (sans rien écrire)."""
    constants = dict(constants or {})
    errors = M.validate_mapping(kind, dict(mapping), constants, raw.columns)
    if errors:
        raise C.ContractError(" ".join(errors))
    keep = {c: f for c, f in mapping.items() if f}
    df = raw[list(keep)].rename(columns=keep).copy()
    for name, value in constants.items():
        df[name] = value
    if "known_at" not in df.columns:
        if known_at is None:
            raise C.ContractError("Date de connaissance requise : indiquez une colonne ou la date à laquelle ces "
                                  "informations étaient connues (jamais déduite).")
        df["known_at"] = pd.Timestamp(known_at)
    if "source" not in df.columns:
        df["source"] = source
    v = C.validate(kind, df, organization_id)
    if reference_units:
        bad, issues = C.check_units(v.frame, reference_units)
        if bad.any():
            v = C.reject_rows(v, bad, issues)
    return _dedupe(v)


def read(workspace: Path, kind: str) -> pd.DataFrame:
    """Lignes acceptées de tous les lots d'une table, dans l'ordre d'import (`_seq`), avec leur lot (`batch_id`)."""
    ws = Path(workspace)
    frames = []
    for i, b in enumerate(manifest(ws)["batches"]):
        if b["table"] != kind:
            continue
        defs = {f.name: f for f in C.fields(kind)}
        f = pd.read_csv(ws / DIR / "batches" / b["file"], dtype=str, keep_default_na=False, na_values=[""])
        for name, d in defs.items():
            if d.type in ("date", "datetime"):
                f[name] = pd.to_datetime(f[name], errors="coerce")
            elif d.type in ("decimal", "int"):
                f[name] = pd.to_numeric(f[name], errors="coerce").astype(float)
            else:
                f[name] = f[name].astype(object).where(f[name].notna(), None)
        frames.append(f.assign(batch_id=b["id"], _seq=i))
    if not frames:
        cols = [f.name for f in C.fields(kind)] + ["validation_status", "batch_id", "_seq"]
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)


def known_at(workspace: Path, kind: str, t) -> pd.DataFrame:
    """Table telle que connue à `t` (corrections postérieures invisibles)."""
    return T.as_known_at(read(workspace, kind), t, C.TABLES[kind]["key"])


def import_table(workspace: Path, kind: str, raw: pd.DataFrame, mapping: Mapping[str, Optional[str]],
                 organization_id: str, source: str, known_at: Optional[Any] = None,
                 constants: Optional[Dict[str, Any]] = None, reference_units: Optional[Mapping[str, str]] = None,
                 _before_publish=None) -> Dict[str, Any]:
    """Importe une table opérationnelle dans l'espace, en une transaction. Renvoie le rapport (sans valeur brute).

    Refus en bloc (`ContractError`) : correspondance invalide, colonne obligatoire absente, aucune ligne acceptée.
    Conflit avec une ligne déjà importée (même clé, effet et connaissance, valeur différente) : ligne rejetée."""
    ws = Path(workspace)
    v = prepare(kind, raw, mapping, organization_id, source, known_at, constants, reference_units)
    acc = v.accepted
    if acc.empty:
        raise C.ContractError("Aucune ligne acceptée : rien n'est importé. " +
                              " ".join(sorted({i["message"] for i in v.issues if i["level"] == C.REJECTED})))
    old = read(ws, kind)
    if not old.empty:
        key = [*C.TABLES[kind]["key"], "effective_date", "known_at"]
        cols = [f.name for f in C.fields(kind)]
        merged = acc.reset_index().merge(old[cols].drop_duplicates(subset=key), on=key, how="inner",
                                         suffixes=("", "_old"))
        diff = pd.Series(False, index=merged.index)
        for c in cols:
            if c in key:
                continue
            a, b = merged[c], merged[f"{c}_old"]
            diff |= ~((a == b) | (a.isna() & b.isna()))
        conflict_rows = merged.loc[diff, "index"]
        same_rows = merged.loc[~diff, "index"]
        if len(conflict_rows):
            v = C.reject_rows(v, pd.Series(v.frame.index.isin(conflict_rows), index=v.frame.index),
                              [{"code": "conflit_lot_anterieur", "level": C.REJECTED,
                                "count": int(len(conflict_rows)), "rows": [int(i) + 1 for i in conflict_rows[:5]],
                                "message": "Déjà importé avec une autre valeur pour la même date de connaissance :"
                                           " rejeté (une correction doit être connue plus tard)."}])
        if len(same_rows):
            frame = v.frame.drop(index=same_rows)
            v = C.Validation(kind, frame, v.issues + [{"code": "deja_importe", "level": C.WARNING,
                                                       "count": int(len(same_rows)), "rows": [],
                                                       "message": "Lignes déjà importées à l'identique : ignorées."}],
                             v.rejected)
        acc = v.accepted
    report = {**v.to_dict(), "accepted": int(len(acc))}
    if acc.empty:
        if any(i["code"] == "conflit_lot_anterieur" for i in v.issues):
            raise C.ContractError("Aucune ligne acceptée : valeurs en conflit avec un import antérieur à la même date "
                                  "de connaissance (une correction doit être connue plus tard).")
        return {**report, "status": "deja_importe", "batch": None}
    content = _canonical_csv(acc, kind)
    bid = hashlib.sha256(f"{kind}\n{content}".encode("utf-8")).hexdigest()[:32]
    man = manifest(ws)
    if any(b["id"] == bid for b in man["batches"]):
        return {**report, "status": "deja_importe", "batch": bid}
    entry = {"id": bid, "table": kind, "file": f"{bid}.csv", "rows": int(len(acc)), "rejected": v.rejected,
             "source": source, "imported_at": _now(), "contract": C.VERSION,
             "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()}
    new_man = {**man, "batches": [*man["batches"], entry]}
    with ImportTransaction(ws) as tx:
        bdir = tx.root / DIR / "batches"
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / entry["file"]).write_text(content, encoding="utf-8", newline="\n")
        (tx.root / MANIFEST).write_text(json.dumps(new_man, ensure_ascii=False, indent=1), encoding="utf-8")
        if _before_publish is not None:
            _before_publish(tx)
        tx.publish([f"{DIR}/batches/{entry['file']}", MANIFEST])
    return {**report, "status": "importe", "batch": bid}


def legacy_stock_status(workspace: Path) -> Dict[str, Any]:
    """Signification déclarée de l'ancienne colonne de stock ; « non_qualifiee » tant que rien n'est déclaré."""
    doc = _read_json(Path(workspace) / LEGACY)
    return doc or {"meaning": "non_qualifiee", "measure": None,
                   "effect": "aucun relevé de stock n'en est tiré ; elle marque seulement les ruptures, comme avant"}


def qualify_legacy_stock(workspace: Path, meaning: str, decided_by: str) -> Dict[str, Any]:
    """Déclaration explicite de la signification de l'ancienne colonne de stock (action de l'utilisateur)."""
    if meaning not in LEGACY_MEANINGS:
        raise C.ContractError(f"Signification inconnue : choisissez parmi {', '.join(LEGACY_MEANINGS)}.")
    measure, label = LEGACY_MEANINGS[meaning]
    doc = {"meaning": meaning, "measure": measure, "label": label, "decided_by": decided_by, "decided_at": _now()}
    with ImportTransaction(Path(workspace)) as tx:
        (tx.root / DIR).mkdir(parents=True, exist_ok=True)
        (tx.root / LEGACY).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        tx.publish([LEGACY])
    return doc


def legacy_snapshots(workspace: Path, history: pd.DataFrame, stock_col: str, store_col: str, product_col: str,
                     date_col: str, organization_id: str, known_at, unit: Optional[str]) -> pd.DataFrame:
    """Relevés tirés de l'ancienne colonne de stock, SEULEMENT si sa signification a été déclarée.

    `known_at` : date à laquelle ces relevés étaient connus d'Horizon (date de publication de la version de ventes),
    jamais leur date d'effet. Sans unité déclarée, les relevés sont rejetés (aucune unité supposée)."""
    st = legacy_stock_status(workspace)
    if st.get("measure") is None:
        raise C.ContractError("L'ancienne colonne de stock n'a pas de signification déclarée : aucun relevé n'en est "
                              "tiré (qualifiez-la d'abord).")
    df = pd.DataFrame({"store_id": history[store_col].astype(str), "product_id": history[product_col].astype(str),
                       "measure": st["measure"], "quantity": history[stock_col],
                       "unit": unit, "effective_date": history[date_col], "known_at": pd.Timestamp(known_at),
                       "source": "ancienne colonne de stock des ventes"})
    return C.validate("stock_snapshot", df, organization_id).frame

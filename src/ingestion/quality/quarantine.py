"""Quarantaine (M03-L04) : lignes invalides **localisées**, mises de côté et consultables, jamais publiées.

- Une ligne en quarantaine garde ses valeurs d'origine (texte), son numéro de ligne et ses motifs (règles).
- Rien n'est publié sans confirmation explicite de leur exclusion (pas d'import partiel implicite) ;
  une erreur structurelle (BLOCKER) n'a pas de quarantaine : le fichier entier est refusé.
- Export CSV protégé contre l'interprétation de formules par les tableurs (=, +, -, @, tabulation, retour).
- Quota : au plus `MAX_ROWS` lignes conservées (le compte exact reste dans le rapport).
"""
from __future__ import annotations

import csv
import io
import re
from typing import Dict, List, Optional

import pandas as pd

MAX_ROWS = 50_000
FORMULA_START = re.compile(r"^[=+\-@\t\r]")
NUMBER = re.compile(r"^[+-]?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?$")


def safe_cell(value) -> str:
    """Valeur sûre pour un tableur : une cellule qui commence par un caractère de formule est préfixée d'une
    apostrophe, sauf un nombre signé (« -4 » reste un nombre)."""
    s = "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)
    if FORMULA_START.match(s) and not NUMBER.match(s.strip()):
        return "'" + s
    return s


class Quarantine:
    def __init__(self) -> None:
        self._reasons: Dict[int, List[str]] = {}

    def add(self, rows: pd.Index, rule_id: str) -> int:
        """Ajoute les lignes (numéros de ligne source) avec leur motif ; renvoie le nombre de lignes nouvelles."""
        new = 0
        for r in rows:
            r = int(r)
            if r not in self._reasons:
                self._reasons[r] = []
                new += 1
            if rule_id not in self._reasons[r]:
                self._reasons[r].append(rule_id)
        return new

    def __len__(self) -> int:
        return len(self._reasons)

    def __contains__(self, row: int) -> bool:
        return int(row) in self._reasons

    @property
    def rows(self) -> List[int]:
        return sorted(self._reasons)

    def reasons(self, row: int) -> List[str]:
        return list(self._reasons.get(int(row), []))

    def frame(self, raw: pd.DataFrame, row_col: str = "_row") -> pd.DataFrame:
        """Lignes d'origine (texte) avec numéro de ligne et motifs, au plus MAX_ROWS."""
        rows = self.rows[:MAX_ROWS]
        src = raw.set_index(row_col).loc[rows] if rows else raw.iloc[0:0].set_index(row_col)
        out = src.astype(object).where(src.notna(), "").astype(str).reset_index()
        out.insert(1, "motifs", [" ; ".join(self._reasons[r]) for r in rows])
        return out.rename(columns={row_col: "ligne"})

    def to_csv(self, raw: pd.DataFrame, row_col: str = "_row", sep: str = ";") -> str:
        df = self.frame(raw, row_col)
        buf = io.StringIO()
        w = csv.writer(buf, delimiter=sep, lineterminator="\n")
        w.writerow([safe_cell(c) for c in df.columns])
        for rec in df.itertuples(index=False):
            w.writerow([safe_cell(v) for v in rec])
        return buf.getvalue()

    def summary(self, received: int, limit: Optional[int] = None) -> Dict[str, object]:
        by_rule: Dict[str, int] = {}
        for reasons in self._reasons.values():
            for r in reasons:
                by_rule[r] = by_rule.get(r, 0) + 1
        return {"rows": len(self), "share": round(len(self) / received, 4) if received else 0.0,
                "by_rule": dict(sorted(by_rule.items())), "stored": min(len(self), limit or MAX_ROWS),
                "truncated": len(self) > (limit or MAX_ROWS)}

"""M05-L08-B §2.3 : délai CONDITIONNEL avant qu'une procédure à état (LightGBM, ensemble) puisse être étalonnée par la
seule accumulation de ses prévisions émises. Aucune donnée, aucun entraînement : règles lues dans le code
(`protection.Thresholds`), décompte de `faisabilite_m05_l08a_bis.counts`.

Hypothèses (toutes nécessaires ; une seule rompue annule l'estimation) : une émission par semaine sans interruption,
même procédure et même version de données compatible, aucune réinitialisation du journal, portée groupée de 8 séries,
fenêtres disjointes par série. Le délai est un MINIMUM théorique, jamais une date de qualification promise : la
qualification exige aussi la couverture de contrôle et l'homogénéité, qui ne se prédisent pas."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests" / "performance"), str(ROOT)]

import faisabilite_m05_l08a_bis as F  # noqa: E402
from src.inventory import protection as PR  # noqa: E402

OUT = ROOT / "docs" / "module_05" / "benchmark" / "l08b" / "accumulation.json"


def minimum_days(d: int, level: float, group: int) -> int | None:
    th = PR.Thresholds()
    need = th.n_min(level)
    for days in range(F.CONTROL, 6 * 366):
        n_cal, n_ctl = F.counts(days, d)
        if group * n_cal >= need and group * n_ctl >= need and n_cal >= th.min_origins:
            return days
    return None


def main():
    rows = []
    for d in F.DURATIONS:
        for lv in F.LEVELS:
            g = minimum_days(d, lv, F.GROUP)
            s = minimum_days(d, lv, 1)
            rows.append({"duree": d, "niveau": lv, "n_min": PR.Thresholds().n_min(lv),
                         "jours_min_portee_groupe_8": g, "jours_min_portee_serie": s,
                         "semaines_min_portee_groupe_8": None if g is None else -(-g // 7)})
    out = {"protocole": "PROTOCOLE_L08_B.md §2", "hypotheses": __doc__, "lignes": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()

"""Backtest à origine glissante, commun à tous les modèles.

Pour chaque origine o : le modèle reçoit l'historique (ventes <= o) et les
jours à prévoir o+1..o+H dont la cible est EFFACÉE ; seules les colonnes
autorisées (date, identifiants, variables connues à l'avance) sont transmises.
Il est donc matériellement impossible qu'une vente future soit utilisée.

M04-L02 (ML-02) : les variables connues à l'avance des jours prévus suivent le scénario d'information
de `src.forecasting.availability`, le même qu'en production : prix et variables reportées = dernière
valeur connue à l'origine ; promotions = plan disponible à l'origine, sinon aucune (scénario par
défaut « sans_plan »). Les valeurs réellement observées après l'origine ne sont transmises que dans le
scénario « oracle », réservé à la mesure (jamais à la sélection).

M04-L05 (ML-05) : chaque ligne porte la méthode déclarée par le modèle (`fallback_method`, `fallback_source`,
`fallback_motif`, voir `src.forecasting.fallback`) ; une abstention garde sa ligne (prévision NaN, vérité
conservée) et est comptée dans `résultat.attrs["fallback"]`. Une prévision manquante NON déclarée comme
abstention reste une erreur : aucune ligne difficile n'est retirée en silence.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.data.split import forecast_window
from src.features.build import FeatureSpec
from src.models.base import Forecaster
from src.data.keys import join_key
from src.forecasting import fallback as fb
from src.forecasting.availability import ORACLE, SANS_PLAN, future_frame, merge_info, planned_columns
from src.forecasting.target import EVAL_TARGET


def allowed_future_columns(spec: FeatureSpec) -> list:
    return [spec.date_col, *spec.series_cols, spec.target, *spec.known_future]


def backtest(model: Forecaster, panel: pd.DataFrame, origins, horizon: int,
             period_end, spec: FeatureSpec, scenario: str = SANS_PLAN,
             plan: Optional[pd.DataFrame] = None, predictor=None, calendar=None) -> pd.DataFrame:
    """Prévisions par origine. `scenario` : information transmise pour les jours prévus (voir
    `src.forecasting.availability`) ; décrite, comptée, dans `résultat.attrs["availability"]`.

    `predictor(history, future)` (M04-L08) : chemin de prévision à évaluer, par défaut `model.predict` ; pour un
    horizon au-delà de l'horizon d'entraînement, `src.inference.predict.predict_path` (chemin de production).

    `calendar` (consolidation métier, ML-55) : calendrier d'activité déclaré ; par défaut celui que porte le modèle
    (`model.calendar`, posé par `make_model`). À chaque origine, seules les entrées connues à cette date mettent
    une prévision à 0 (`fermeture`). La colonne `closed` des résultats signale les jours fermés confirmés (vérité),
    exclus des erreurs quotidiennes et comptés pour un réel nul dans les semaines."""
    from src.forecasting import calendar as cal_mod
    cal = calendar if calendar is not None else getattr(model, "calendar", None)
    s = spec
    cols = allowed_future_columns(s)
    # M04-L01 : vérité = valeur d'évaluation (masque d'évaluation) si la cible a été préparée ; le modèle ne
    # voit jamais cette colonne.
    truth_col = EVAL_TARGET if EVAL_TARGET in panel.columns else s.target
    hidden = {"split", EVAL_TARGET, cal_mod.CLOSED_COL}
    out, infos = [], []
    # ML-17 : une série n'est prévue à l'origine o que si elle existe dans les données au plus tard à o
    first_seen = panel.groupby(join_key(panel, s.series_cols), sort=False)[s.date_col].min()
    for o in origins:
        first, last = forecast_window(o, horizon, period_end)
        history = panel[panel[s.date_col] <= o]
        mask = (panel[s.date_col] >= first) & (panel[s.date_col] <= last)
        truth = panel.loc[mask]
        known = join_key(truth, s.series_cols).map(first_seen) <= o
        unknown_rows = int((~known).sum())
        truth = truth[known.to_numpy()]
        if truth.empty:
            continue
        oracle = truth[[c for c in planned_columns(s) if c in truth.columns]] if scenario == ORACLE else None
        future, info = future_frame(history, truth[[s.date_col, *s.series_cols]], s, o, scenario,
                                    plan=plan, oracle=oracle)
        future = future[cols]
        info["series_unknown_at_origin_rows"] = unknown_rows
        infos.append(info)
        yhat = (predictor or model.predict)(history[[c for c in panel.columns if c not in hidden]], future)
        rule = getattr(model, "zero_rule", None)            # M04-L12 (Z1) : même règle qu'en production
        if rule or cal:
            from src.forecasting import zero_rule
            tr0 = getattr(model, "last_fallback", None)
            tr0 = tr0.reindex(future.index) if tr0 is not None else None
            yhat = yhat.reindex(future.index).astype(float)
            if rule:
                yhat, tr0, _ = zero_rule.apply(rule, history, future, yhat, tr0, s.series_cols, s.date_col,
                                               s.target, origin=o)
            # ML-55 : fermeture déclarée et connue à l'origine → 0, après Z1, pour tout modèle et tout repli
            yhat, tr0, _ = cal_mod.apply(cal, future, yhat, tr0, s.date_col, s.series_cols, origin=o)
            if tr0 is not None:
                model.last_fallback = tr0
        res = truth[[s.date_col, *s.series_cols, *s.known_future]].copy()
        res["series_key"] = join_key(truth, s.series_cols)
        res["origin"] = o
        res["h"] = (truth[s.date_col] - o).dt.days
        res["y_true"] = truth[truth_col].to_numpy(float)
        res["y_pred"] = yhat.reindex(truth.index).to_numpy(float)
        if cal_mod.CLOSED_COL in truth.columns:
            res["closed"] = truth[cal_mod.CLOSED_COL].fillna(False).to_numpy(bool)
        trace = getattr(model, "last_fallback", None)
        if trace is not None:
            trace = trace.reindex(future.index).reindex(truth.index)
            for c in fb.COLUMNS:
                res[c] = trace[c].to_numpy(object)
        else:                                    # modèle qui ne déclare pas de repli (ex. XGBoost historique)
            res["fallback_method"], res["fallback_source"], res["fallback_motif"] = "non_declare", None, None
            cm = cal_mod.closed_mask(cal, truth, s.date_col, s.series_cols, as_of=o)
            if cm.any():                         # ML-55 : la fermeture reste tracée même sans trace du modèle
                res.loc[cm, list(fb.COLUMNS)] = [cal_mod.METHOD, "calendrier d'activité", cal_mod.MOTIF]
        out.append(res)
    df = pd.concat(out, ignore_index=True)
    undeclared = df["y_pred"].isna() & (df["fallback_method"] != fb.ABSTAIN)
    if undeclared.any():
        raise RuntimeError(f"{model.name} : {int(undeclared.sum())} prévision(s) manquante(s) non déclarée(s)")
    bad = df["y_pred"].notna() & ~np.isfinite(df["y_pred"].to_numpy(float))
    if bad.any() or (df["y_pred"] < 0).any():
        raise RuntimeError(f"{model.name} : prévision(s) non finie(s) ou négative(s)")
    df.attrs["availability"] = merge_info(infos)
    df.attrs["fallback"] = {**fb.counts(df), "non_declare": int((df["fallback_method"] == "non_declare").sum())}
    return df


class ProductionDefaults:
    """Enveloppe d'un modèle : les variables connues à l'avance des jours prévus sont remplacées
    par ce que la production suppose SANS plan de l'entreprise (src.inference.predict) : dernier
    prix connu, aucune promotion. Sert à mesurer ce que coûte l'absence de plan, sur les mêmes
    origines et les mêmes lignes que le test.

    M04-L02 : équivalent au scénario `sans_plan` (défaut du backtest) ; conservé pour le banc L00
    et pour rejouer la référence L00 (`PLAN_VALIDATION.md` §4.2). Le moteur ne l'utilise plus."""

    def __init__(self, model: Forecaster, spec: FeatureSpec):
        self.model, self.spec = model, spec
        self.name = getattr(model, "name", "modèle") + " (sans plan)"

    @property
    def last_fallback(self):
        return getattr(self.model, "last_fallback", None)

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
        s, f = self.spec, future.copy()
        carried = set(getattr(s, "carried_forward", []))
        for c in s.known_future:
            if c in carried or c not in f:
                continue                      # déjà remplacée par le backtest
            if c == "price":
                last = history.dropna(subset=[c]).sort_values(s.date_col).groupby(s.series_cols)[c].last()
                k = pd.MultiIndex.from_frame(f[s.series_cols]) if len(s.series_cols) > 1 else f[s.series_cols[0]]
                f[c] = last.reindex(k).to_numpy()
            else:
                f[c] = 0.0
        return self.model.predict(history, f)

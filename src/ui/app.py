"""Interface unique (Streamlit) : lit les artefacts du run versionné et prévoit
via le même code que l'API (`src.inference.predict.forecast`).

    streamlit run src/ui/app.py

Onglets : Données · Validation & sélection · Évaluation test · Prévision.
Aucune métrique n'est recalculée ici : tout vient de models/runs/<run> et
reports/<run>, produits par le pipeline.
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data.load import DataValidationError, load_sales  # noqa: E402
from src.models.registry import list_runs, load_json  # noqa: E402

st.set_page_config(page_title="Prévision des ventes", layout="wide")
cfg = load_config()
D = cfg.data
API_URL = os.environ.get("API_URL", "http://localhost:8000")


def pct(x):
    return "—" if x is None or pd.isna(x) else f"{100 * x:.1f} %"


@st.cache_data(show_spinner=False)
def official_history() -> pd.DataFrame:
    df = load_sales(cfg).df
    return df[[D.date_col, *D.series_cols, D.target, *D.known_future]]


def metrics_table(d: dict) -> pd.DataFrame:
    rows = []
    for name, m in d.items():
        o = m.get("overall", m) if m else {}
        rows.append({"modèle": name, "WAPE": pct(o.get("WAPE")), "WAPE hebdo": pct(o.get("weekly_WAPE")),
                     "MAE": round(o.get("MAE", float("nan")), 2), "RMSE": round(o.get("RMSE", float("nan")), 2),
                     "biais": pct(o.get("bias_pct")), "MASE": round(o.get("MASE", float("nan")), 3)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
runs = list_runs(cfg)
if not runs:
    st.error("Aucun modèle entraîné. Lancez : `python -m src.pipeline`")
    st.stop()
run_dir = st.sidebar.selectbox("Run", runs[::-1], format_func=lambda p: p.name)
run = load_json(run_dir / "run.json")
report_dir = cfg.reports_dir / run["run_id"]
test = load_json(report_dir / "metrics_test.json") if (report_dir / "metrics_test.json").exists() else None
st.sidebar.markdown(
    f"**Modèle retenu :** `{run['selected']}`  \n**Étape :** {run.get('stage')}  \n"
    f"**Horizon évalué :** {run['spec']['horizon']} jours  \n**Cible :** {run['spec']['target']} (unités)")
if run_dir != runs[-1]:
    st.sidebar.warning("Run ancien : la prévision utilise ce run, pas le plus récent.")

st.title("Prévision des ventes quotidiennes par magasin × produit")
tab_data, tab_val, tab_test, tab_fc = st.tabs(["Données", "Validation & sélection", "Évaluation test", "Prévision"])

# --- Données ---------------------------------------------------------------
with tab_data:
    q = load_json(run_dir / "data_quality.json")
    c1, c2, c3 = st.columns(3)
    c1.metric("Séries (entraînement)", q["n_series"])
    c2.metric("Séries en quarantaine", len(q["excluded"]))
    c3.metric("Séries inactives (> %d j sans vente)" % cfg.raw["quality"]["inactive_days"], len(q["inactive"]))
    st.caption("Périodes : " + " · ".join(f"**{k}** {a} → {b}" for k, (a, b) in run["periods"].items())
               + (f" · **test** {run['test_origins'][0]} → (origines)" if run.get("test_origins") else ""))
    if run.get("excluded_series"):
        reasons = {" / ".join(str(e[c]) for c in D.series_cols): e.get("reason", "")
                   for e in D.excluded_series}
        st.warning("Exclues de l'entraînement et des métriques : "
                   + "; ".join(f"{k} — {reasons.get(k, '')}" for k in run["excluded_series"]))
    st.subheader("Audit qualité (période d'entraînement uniquement)")
    st.dataframe(pd.DataFrame(q["series"]), width="stretch", hide_index=True)
    st.subheader("Ventes totales quotidiennes (séries retenues)")
    h = official_history()
    st.line_chart(h.groupby(D.date_col)[D.target].sum())

# --- Validation ------------------------------------------------------------
with tab_val:
    val = load_json(run_dir / "validation_metrics.json")
    sel = load_json(run_dir / "selection.json")
    st.markdown(f"**Règle fixée avant l'expérience :** {sel['metric']} de validation minimale ; "
                f"à moins de {sel['tolerance']:.2f} près, le modèle le plus simple l'emporte.")
    st.info(sel["reason"])
    st.caption(f"{len(run['validation_origins'])} origines hebdomadaires de prévision "
               f"({run['validation_origins'][0]} → {run['validation_origins'][-1]}), horizon "
               f"{run['spec']['horizon']} jours, mêmes données pour tous les modèles.")
    st.dataframe(metrics_table(val), width="stretch", hide_index=True)
    st.subheader("WAPE par horizon (validation)")
    bh = pd.DataFrame({n: pd.DataFrame(m["by_horizon"]).set_index("h")["WAPE"] for n, m in val.items()})
    st.line_chart(bh)
    st.subheader(f"Par série — {run['selected']}")
    st.dataframe(pd.DataFrame(val[run["selected"]]["by_series"]), width="stretch", hide_index=True)

# --- Test ------------------------------------------------------------------
with tab_test:
    if not test:
        st.warning("Ce run n'a pas encore été évalué sur le test : `python -m src.evaluation.report`")
    else:
        st.markdown("Évaluation **unique** sur la période de test scellée, avec les candidats "
                    "ré-entraînés sur train + validation. Le modèle retenu l'a été sur la validation.")
        st.dataframe(metrics_table(test["results"]), width="stretch", hide_index=True)
        figs = sorted((report_dir / "figures").glob("*.png"))
        for a, b in zip(figs[::2], figs[1::2] + [None]):
            cols = st.columns(2)
            cols[0].image(str(a))
            if b:
                cols[1].image(str(b))
        md = report_dir / "evaluation.md"
        if md.exists():
            with st.expander("Rapport complet (evaluation.md)"):
                st.markdown(md.read_text(encoding="utf-8"))

# --- Prévision -------------------------------------------------------------
with tab_fc:
    src = st.radio("Historique", ["Données officielles", "Fichier CSV"], horizontal=True)
    hist = None
    if src == "Données officielles":
        hist = official_history()
    else:
        up = st.file_uploader("CSV de ventes quotidiennes", type="csv")
        if up is not None:
            raw = pd.read_csv(up, dtype=str)
            st.caption("Associez chaque colonne attendue à une colonne du fichier.")
            need = [D.date_col, *D.series_cols, D.target, *D.known_future]
            cols = st.columns(len(need))
            mapping = {}
            for c, w in zip(need, cols):
                opts = list(raw.columns)
                mapping[c] = w.selectbox(c, opts, index=opts.index(c) if c in opts else 0, key=f"map_{c}")
            if len(set(mapping.values())) < len(mapping):
                st.error("Une même colonne du fichier est associée à plusieurs champs.")
            else:
                hist = pd.DataFrame({c: raw[s] for c, s in mapping.items()})

    if hist is not None:
        keys = hist[D.series_cols].astype(str).drop_duplicates().agg(" / ".join, axis=1).tolist()
        c1, c2, c3 = st.columns([3, 1, 1])
        chosen = c1.multiselect("Séries", keys, default=keys)
        horizon = c2.number_input("Horizon (jours)", 1, 90, int(run["spec"]["horizon"]))
        mode = c3.radio("Calcul", ["Local", "API"], help=f"API : {API_URL}")
        last = pd.to_datetime(hist[D.date_col]).max()
        days = pd.date_range(last + pd.Timedelta(days=1), periods=int(horizon), freq="D")
        promo_days = st.multiselect("Jours de promotion prévus (séries sélectionnées)", list(days.date))
        new_price = st.number_input("Nouveau prix (0 = dernier prix connu)", min_value=0.0, value=0.0)

        if st.button("Prévoir", type="primary") and chosen:
            h = hist[hist[D.series_cols].astype(str).agg(" / ".join, axis=1).isin(chosen)].copy()
            fut = h[D.series_cols].astype(str).drop_duplicates().merge(
                pd.DataFrame({D.date_col: days}), how="cross")
            fut["on_promo"] = fut[D.date_col].dt.date.isin(promo_days).astype(float)
            if new_price > 0:
                fut["price"] = new_price
            try:
                if mode == "Local":
                    from src.inference.predict import forecast
                    res = forecast(h, int(horizon), fut, run_id=run["run_id"], cfg=cfg)
                    per, total, warns = res.per_series, res.total, res.warnings
                    per = per.rename(columns={f"{D.target}_pred": "quantity_pred"})
                    total = total.rename(columns={f"{D.target}_pred": "quantity_pred"})
                else:
                    import requests
                    rec = h.assign(**{D.date_col: pd.to_datetime(h[D.date_col]).dt.strftime("%Y-%m-%d")})
                    rec = rec.rename(columns={D.target: "quantity"}).astype(object)
                    rec = rec.where(rec.notna(), None)
                    body = {"horizon": int(horizon), "records": rec.to_dict("records"),
                            "future": fut.assign(**{D.date_col: fut[D.date_col].dt.strftime("%Y-%m-%d")})
                                         .to_dict("records")}
                    r = requests.post(f"{API_URL}/predict", json=body, timeout=300)
                    if r.status_code != 200:
                        raise ValueError(f"API {r.status_code} : {r.text[:500]}")
                    j = r.json()
                    per, total, warns = pd.DataFrame(j["per_series"]), pd.DataFrame(j["total"]), j["warnings"]
            except (DataValidationError, ValueError) as e:
                st.error(str(e))
            else:
                for w in warns:
                    st.warning(w)
                total[D.date_col] = pd.to_datetime(total[D.date_col])
                hh = h.assign(**{D.date_col: pd.to_datetime(h[D.date_col])})
                past = hh[hh[D.date_col] > last - pd.Timedelta(days=56)].groupby(D.date_col)[D.target].sum()
                chart = pd.concat([past.rename("historique"),
                                   total.set_index(D.date_col)["quantity_pred"].rename("prévision")], axis=1)
                st.line_chart(chart)
                m1, m2 = st.columns(2)
                m1.metric("Unités prévues", f"{total['quantity_pred'].sum():,.0f}".replace(",", " "))
                if "revenue_pred" in total:
                    m2.metric("CA prévu", f"{total['revenue_pred'].sum():,.0f}".replace(",", " "))
                st.dataframe(per, width="stretch", hide_index=True)
                buf = io.StringIO()
                per.to_csv(buf, index=False)
                st.download_button("Télécharger (CSV)", buf.getvalue(), "prevision.csv", "text/csv")
                if test:
                    o = test["results"][run["selected"]]["overall"]
                    st.caption(f"Erreur mesurée au test (J+1 à J+{run['spec']['horizon']}) : "
                               f"WAPE {pct(o['WAPE'])} au jour, {pct(o['weekly_WAPE'])} à la semaine.")

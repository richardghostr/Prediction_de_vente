"""Interface unique (Streamlit).

    streamlit run src/ui/app.py

Un « espace » = une entreprise : ses données, ses modèles, ses rapports.
L'espace « Démo » est le jeu de données de référence du projet.

Onglets : 1. Données (import guidé, qualité, quarantaine) · 2. Entraînement
(tâche de fond) · 3. Résultats (validation, sélection, test) · 4. Prévision.
Aucune métrique n'est recalculée ici : tout vient des runs et rapports produits
par le pipeline ; la prévision passe par `src.inference.predict.forecast`.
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
from src.workspace.ingest import FIELDS, ingest, set_exclusions, suggest_mapping  # noqa: E402
from src.workspace.jobs import job_status, start_job  # noqa: E402
from src.workspace.store import create_workspace, list_workspaces  # noqa: E402

st.set_page_config(page_title="Prévision des ventes", layout="wide")
API_URL = os.environ.get("API_URL", "http://localhost:8000")
DEMO = "__demo__"
NONE = "— aucune —"


def pct(x):
    return "—" if x is None or pd.isna(x) else f"{100 * x:.1f} %"


def metrics_table(d: dict) -> pd.DataFrame:
    rows = []
    for name, m in d.items():
        o = m.get("overall", m) if m else {}
        rows.append({"modèle": name, "WAPE": pct(o.get("WAPE")), "WAPE hebdo": pct(o.get("weekly_WAPE")),
                     "MAE": round(o.get("MAE", float("nan")), 2), "RMSE": round(o.get("RMSE", float("nan")), 2),
                     "biais": pct(o.get("bias_pct")), "MASE": round(o.get("MASE", float("nan")), 3)})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Chargement de l'historique…")
def history(config_path: str, _stamp: float) -> pd.DataFrame:
    cfg = load_config(config_path)
    D = cfg.data
    df = load_sales(cfg).df
    cols = [D.date_col, *D.series_cols, D.target, *D.known_future] + ([D.stock_col] if D.stock_col else [])
    return df[[c for c in cols if c in df.columns]]


# ---------------------------------------------------------------------------
# Espace courant
# ---------------------------------------------------------------------------
spaces = {DEMO: "Démo — données de référence", **{w.slug: w.name for w in list_workspaces()}}
if "space" not in st.session_state or st.session_state.space not in spaces:
    st.session_state.space = DEMO
st.sidebar.selectbox("Espace (entreprise)", list(spaces), format_func=spaces.get, key="space")
with st.sidebar.expander("➕ Nouvel espace"):
    new_name = st.text_input("Nom de l'entreprise")
    if st.button("Créer", disabled=not new_name.strip()):
        st.session_state.space = create_workspace(new_name).slug
        st.rerun()

ws = None
if st.session_state.space == DEMO:
    cfg = load_config()
else:
    ws = next(w for w in list_workspaces() if w.slug == st.session_state.space)
    cfg = ws.config() if ws.has_data else None
config_path = cfg.source_file if cfg else None
runs = list_runs(cfg) if cfg else []

st.title(f"Prévision des ventes — {spaces[st.session_state.space]}")
tab_data, tab_train, tab_res, tab_fc = st.tabs(["1. Données", "2. Entraînement", "3. Résultats", "4. Prévision"])

# ---------------------------------------------------------------------------
# 1. Données
# ---------------------------------------------------------------------------
with tab_data:
    if ws is not None:
        with st.expander("Importer un historique de ventes", expanded=not ws.has_data):
            st.markdown("Fichier CSV quotidien : **une ligne par jour et par produit** (ou par ticket : les "
                        "lignes d'un même jour sont additionnées). Au moins 20 semaines ; idéalement 2 à 3 ans.")
            up = st.file_uploader("Fichier CSV", type=["csv", "txt"])
            if up is not None:
                content = up.getvalue()
                try:
                    raw = pd.read_csv(io.BytesIO(content), sep=None, engine="python", dtype=str)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Lecture impossible : {e}")
                    raw = None
                if raw is not None:
                    st.caption(f"{len(raw):,} lignes · {len(raw.columns)} colonnes".replace(",", " "))
                    st.dataframe(raw.head(5), hide_index=True)
                    guess = suggest_mapping(list(raw.columns))
                    st.markdown("**Correspondance des colonnes** (vérifiez chaque champ)")
                    mapping, cols = {}, st.columns(4)
                    for i, (field, (label, required, _)) in enumerate(FIELDS.items()):
                        opts = ([] if required else [NONE]) + list(raw.columns)
                        default = guess.get(field)
                        idx = opts.index(default) if default in opts else 0
                        choice = cols[i % 4].selectbox(label, opts, index=idx, key=f"map_{field}")
                        mapping[field] = None if choice == NONE else choice
                    c1, c2 = st.columns(2)
                    missing = c1.radio(
                        "Jours absents du fichier pour un produit", ["zero", "unknown"],
                        format_func={"zero": "aucune vente ce jour-là (export des seules ventes)",
                                     "unknown": "information manquante (ne pas les utiliser)"}.get)
                    holidays = c2.radio("Jours fériés pris en compte", ["FR", "none"],
                                        format_func={"FR": "France", "none": "aucun"}.get)
                    if st.button("Importer et analyser", type="primary"):
                        try:
                            with st.spinner("Normalisation, découpage, audit qualité…"):
                                ingest(ws, raw, mapping, missing_days=missing, holidays=holidays,
                                       upload_name=up.name, upload_bytes=content)
                            st.cache_data.clear()
                            st.success("Historique importé.")
                            st.rerun()
                        except (DataValidationError, ValueError) as e:
                            st.error(str(e))

    if cfg is None:
        st.info("Commencez par importer un historique de ventes.")
    else:
        meta = ws.meta if ws else None
        if meta and "stats" in meta:
            s, plan = meta["stats"], meta["plan"]
            c = st.columns(5)
            c[0].metric("Historique", f"{s['days']} jours")
            c[1].metric("Séries (magasin × produit)", s["n_series"])
            c[2].metric("Magasins", s["n_stores"])
            c[3].metric("Produits", s["n_products"])
            c[4].metric("Jours sans vente", pct(s["zero_share"]))
            st.caption(f"Profil **{plan['profile']}** · entraînement {plan['train'][0]} → {plan['train'][1]} · "
                       f"validation {plan['validation'][0]} → {plan['validation'][1]} · "
                       f"test {plan['test'][0]} → {plan['test'][1]}")
            for n in meta.get("notes", []):
                st.markdown(f"- {n}")
        qpath = (ws.path / "quality.json") if ws else None
        q = load_json(qpath) if qpath and qpath.exists() else (
            load_json(runs[-1] / "data_quality.json") if runs else None)
        if q:
            st.subheader("Audit qualité (période d'entraînement)")
            st.dataframe(pd.DataFrame(q["series"]), width="stretch", hide_index=True)
            if ws is not None:
                current = [" / ".join(k) for k in cfg.data.excluded_keys()]
                proposed = meta.get("proposed_exclusions", [])
                st.markdown(f"Séries suspectes détectées : **{', '.join(proposed) or 'aucune'}** "
                            "(niveau > 20× les autres magasins, ou croissance > 50× en un an).")
                keys = [" / ".join([str(r["store_id"]), str(r["product_id"])]) for r in q["series"]]
                excl = st.multiselect("Séries à exclure (quarantaine : ni entraînement ni métriques)", keys,
                                      default=current or proposed)
                if st.button("Enregistrer la quarantaine"):
                    set_exclusions(ws, excl)
                    st.cache_data.clear()
                    st.success("Enregistré. Relancez l'entraînement pour en tenir compte.")
        if ws is None or cfg is not None:
            try:
                h = history(str(config_path), config_path.stat().st_mtime)
                st.subheader("Ventes totales quotidiennes (hors quarantaine)")
                st.line_chart(h.groupby(cfg.data.date_col)[cfg.data.target].sum())
            except Exception as e:  # noqa: BLE001
                st.warning(f"Historique non chargé : {e}")

# ---------------------------------------------------------------------------
# 2. Entraînement
# ---------------------------------------------------------------------------
with tab_train:
    if cfg is None:
        st.info("Importez d'abord des données.")
    else:
        st.markdown("L'entraînement complet compare 6 modèles sur la validation, retient le meilleur selon "
                    "une règle fixée d'avance, l'évalue **une fois** sur le test, puis le réentraîne sur tout "
                    "l'historique. Il tourne en arrière-plan : vous pouvez changer d'onglet.")

        @st.fragment(run_every=3)
        def job_panel():
            stt = job_status(config_path)
            running = bool(stt and stt["state"] in ("queued", "running"))
            if st.button("Lancer l'entraînement", type="primary", disabled=running):
                try:
                    start_job(config_path)
                    st.rerun()
                except RuntimeError as e:
                    st.error(str(e))
            if stt:
                label = {"queued": "en attente", "running": "en cours", "done": "terminé", "failed": "échec",
                         "stale": "interrompu (plus de signe de vie)"}[stt["state"]]
                st.markdown(f"**Dernière tâche** `{stt['id']}` — {label} — étape : *{stt['step']}*")
                if stt["state"] == "failed":
                    st.error(stt.get("error"))
                if stt["state"] == "done":
                    st.success(f"Run {stt.get('run_id')} prêt : voir les onglets Résultats et Prévision.")
                with st.expander("Journal"):
                    st.code("\n".join(stt.get("log_tail", [])) or "—")
        job_panel()

# ---------------------------------------------------------------------------
# 3. Résultats
# ---------------------------------------------------------------------------
run = run_dir = None
if runs:
    run_dir = st.sidebar.selectbox("Run", runs[::-1], format_func=lambda p: p.name)
    run = load_json(run_dir / "run.json")
    st.sidebar.markdown(f"**Modèle retenu :** `{run['selected']}`  \n**Étape :** {run.get('stage')}  \n"
                        f"**Horizon évalué :** {run['spec']['horizon']} jours")
    if run_dir != runs[-1]:
        st.sidebar.warning("Run ancien : la prévision utilise ce run.")

with tab_res:
    if not run:
        st.info("Aucun modèle entraîné pour cet espace.")
    else:
        report_dir = cfg.reports_dir / run["run_id"]
        test = load_json(report_dir / "metrics_test.json") if (report_dir / "metrics_test.json").exists() else None
        val = load_json(run_dir / "validation_metrics.json")
        sel = load_json(run_dir / "selection.json")
        st.subheader("Validation et sélection")
        st.markdown(f"Règle fixée avant l'expérience : {sel['metric']} de validation minimale ; à moins de "
                    f"{sel['tolerance']:.2f} près, le modèle le plus simple l'emporte.")
        st.info(sel["reason"])
        st.dataframe(metrics_table(val), width="stretch", hide_index=True)
        bh = pd.DataFrame({n: pd.DataFrame(m["by_horizon"]).set_index("h")["WAPE"] for n, m in val.items()})
        st.caption("WAPE par horizon (validation)")
        st.line_chart(bh)
        st.subheader("Évaluation finale (test, une seule fois)")
        if not test:
            st.warning("Ce run n'a pas encore été évalué sur le test.")
        else:
            st.dataframe(metrics_table(test["results"]), width="stretch", hide_index=True)
            figs = sorted((report_dir / "figures").glob("*.png"))
            for a, b in zip(figs[::2], figs[1::2] + [None]):
                cols = st.columns(2)
                cols[0].image(str(a))
                if b:
                    cols[1].image(str(b))
            md = report_dir / "evaluation.md"
            if md.exists():
                with st.expander("Rapport complet"):
                    st.markdown(md.read_text(encoding="utf-8"))

# ---------------------------------------------------------------------------
# 4. Prévision
# ---------------------------------------------------------------------------
with tab_fc:
    if not run:
        st.info("Entraînez d'abord un modèle.")
    else:
        D = cfg.data
        h = history(str(config_path), config_path.stat().st_mtime)
        keys_df = h[D.series_cols].astype(str).drop_duplicates()
        c1, c2 = st.columns(2)
        stores = c1.multiselect("Magasins", sorted(keys_df[D.series_cols[0]].unique()), placeholder="tous")
        prods = c2.multiselect("Produits", sorted(keys_df[D.series_cols[-1]].unique()), placeholder="tous")
        c1, c2, c3 = st.columns(3)
        horizon = c1.number_input("Horizon (jours)", 1, 90, int(run["spec"]["horizon"]))
        weekly = c2.radio("Affichage", ["jour", "semaine"], horizontal=True) == "semaine"
        mode = c3.radio("Calcul", ["Local", "API"], horizontal=True, disabled=ws is not None,
                        help="L'API sert l'espace Démo ; les espaces entreprise sont calculés localement.")
        last = pd.to_datetime(h[D.date_col]).max()
        days = pd.date_range(last + pd.Timedelta(days=1), periods=int(horizon), freq="D")
        promo_days, new_price = [], 0.0
        if "on_promo" in D.known_future:
            promo_days = st.multiselect("Jours de promotion prévus (séries sélectionnées)", list(days.date))
        if "price" in D.known_future:
            new_price = st.number_input("Nouveau prix (0 = dernier prix connu)", min_value=0.0, value=0.0)

        if st.button("Prévoir", type="primary"):
            sel_h = h
            if stores:
                sel_h = sel_h[sel_h[D.series_cols[0]].astype(str).isin(stores)]
            if prods:
                sel_h = sel_h[sel_h[D.series_cols[-1]].astype(str).isin(prods)]
            fut = sel_h[D.series_cols].astype(str).drop_duplicates().merge(
                pd.DataFrame({D.date_col: days}), how="cross")
            if "on_promo" in D.known_future:
                # niveau de promo prévu : 1 si la promo est binaire, sinon le niveau médian observé en promo
                pos = sel_h.loc[sel_h["on_promo"] > 0, "on_promo"]
                level = 1.0 if pos.empty or pos.max() <= 1 else float(pos.median())
                fut["on_promo"] = fut[D.date_col].dt.date.isin(promo_days).astype(float) * level
            if new_price > 0:
                fut["price"] = new_price
            try:
                if mode == "Local" or ws is not None:
                    from src.inference.predict import forecast
                    with st.spinner("Calcul…"):
                        res = forecast(sel_h, int(horizon), fut, run_id=run["run_id"], cfg=cfg)
                    per, total, warns = res.per_series, res.total, res.warnings
                    per = per.rename(columns={f"{D.target}_pred": "quantity_pred"})
                    total = total.rename(columns={f"{D.target}_pred": "quantity_pred"})
                else:
                    import requests
                    rec = sel_h.assign(**{D.date_col: pd.to_datetime(sel_h[D.date_col]).dt.strftime("%Y-%m-%d")})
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
                per[D.date_col] = pd.to_datetime(per[D.date_col])
                hh = sel_h.assign(**{D.date_col: pd.to_datetime(sel_h[D.date_col])})
                past = hh[hh[D.date_col] > last - pd.Timedelta(days=56)].groupby(D.date_col)[D.target].sum()
                chart = pd.concat([past.rename("historique"),
                                   total.set_index(D.date_col)["quantity_pred"].rename("prévision")], axis=1)
                if weekly:
                    chart = chart.resample("W-SUN").sum(min_count=1)
                    per = (per.groupby([*D.series_cols, pd.Grouper(key=D.date_col, freq="W-SUN")])
                           [[c for c in ("quantity_pred", "revenue_pred") if c in per]].sum().reset_index()
                           .rename(columns={D.date_col: "semaine (fin)"}))
                st.line_chart(chart)
                m1, m2 = st.columns(2)
                m1.metric("Unités prévues", f"{total['quantity_pred'].sum():,.0f}".replace(",", " "))
                if "revenue_pred" in total:
                    m2.metric("CA prévu", f"{total['revenue_pred'].sum():,.0f}".replace(",", " "))
                st.dataframe(per, width="stretch", hide_index=True)
                buf = io.StringIO()
                per.to_csv(buf, index=False)
                st.download_button("Télécharger (CSV)", buf.getvalue(), "prevision.csv", "text/csv")
                rep = cfg.reports_dir / run["run_id"] / "metrics_test.json"
                if rep.exists():
                    o = load_json(rep)["results"][run["selected"]]["overall"]
                    st.caption(f"Erreur mesurée au test (J+1 à J+{run['spec']['horizon']}) : "
                               f"WAPE {pct(o['WAPE'])} au jour, {pct(o['weekly_WAPE'])} à la semaine.")

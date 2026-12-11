"""
Interface Streamlit avancee pour la prediction.

Supporte la prediction hors-ligne (modele local XGBoost) et en ligne (API).
Fournit des graphiques interactifs, des metriques, un resume de prevision
et des options d'export.

Usage:
    # En tant que composant du dashboard
    from src.ui.predict_ui import render_predict_ui
    render_predict_ui()

    # En standalone
    streamlit run src/ui/predict_ui.py
"""
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import io

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.models import predict as predict_module
except Exception:
    predict_module = None

from src.ui.forecast_helpers import (
    TOTAL_LABEL,
    build_series_payloads,
    combine_forecasts,
    detect_series_cols,
    filter_series,
    forecast_api,
    forecast_local,
    history_total,
    series_labels,
)

try:
    from src.serve.schemas import SeriesRequest, ForecastResponse
except Exception:
    SeriesRequest = None
    ForecastResponse = None

try:
    from src.data.clean import clean_dataframe
except Exception:
    clean_dataframe = None

PALETTE = {
    "primary": "#0F4C75",
    "primary_light": "#3282B8",
    "secondary": "#E77728",
    "success": "#2ECC71",
    "danger": "#E74C3C",
    "warning": "#F39C12",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run_forecast(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    horizon: int,
    mode: str,
    model_name: str = "Auto",
    use_model: bool = True,
    api_base: Optional[str] = None,
) -> Dict[str, Any]:
    """Forecast every (store, product) series of `df` separately and sum them."""
    payloads = build_series_payloads(df, date_col=date_col, value_col=value_col)
    if mode == "Hors-ligne":
        if use_model and predict_module is None:
            st.warning("Module de prediction indisponible : repli vers la prediction naive.")
            use_model = False
        try:
            results = forecast_local(payloads, horizon, model_name=model_name, use_model=use_model)
        except Exception as e:
            msg = str(e)
            if "libgomp" in msg:
                st.warning(
                    "Modèle natif indisponible sur ce système (erreur libgomp). "
                    "Décochez « Utiliser le modèle entraîné » pour éviter cette tentative."
                )
            else:
                st.warning(f"Modele local indisponible ({e}), repli vers la prediction naive.")
            results = forecast_local(payloads, horizon, use_model=False)
    else:
        results = forecast_api(payloads, horizon, api_base=api_base, model_name=model_name)
    return combine_forecasts(results)


def display_forecast_results(
    forecast_result: Dict[str, Any],
    hist_df: Optional[pd.DataFrame] = None,
) -> None:
    """Display forecast results with rich interactive visualizations."""
    fc = pd.DataFrame(forecast_result.get("forecast", []))
    if fc.empty:
        st.warning("La prediction n'a retourne aucun resultat.")
        return

    fc["ds"] = pd.to_datetime(fc["ds"])

    # Method and warning (why forecast might be flat)
    model_info = forecast_result.get("model_info") or {}
    method = forecast_result.get("method") or model_info.get("method", "unknown")
    warning = forecast_result.get("warning") or model_info.get("warning")
    if method == "naive":
        st.warning(
            "**Prediction naive (valeur repetee)** : aucun modele entraine utilise. "
            "Executez : `python -m src.models.train` pour des previsions variables."
        )
    elif warning:
        st.warning(warning)
    n_series = (model_info or {}).get("n_series") or len(forecast_result.get("per_series") or {})
    if method and method != "naive":
        st.caption(f"Modele utilise : {method}" + (f" — {n_series} series prevues puis additionnees" if n_series > 1 else ""))

    # Metrics
    if forecast_result.get("metrics"):
        st.subheader("Metriques du modele")
        metrics = forecast_result["metrics"]
        cols = st.columns(min(len(metrics), 4))
        for i, (k, v) in enumerate(metrics.items()):
            with cols[i % len(cols)]:
                if isinstance(v, (int, float)):
                    st.metric(k, f"{v:.4f}")
                else:
                    st.metric(k, str(v))

    # Summary KPIs
    st.subheader("Resume de la prevision")
    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        st.metric("Jours prevus", len(fc))
    with kpi_cols[1]:
        st.metric("Moyenne", f"{fc['yhat'].mean():.2f}")
    with kpi_cols[2]:
        st.metric("Min", f"{fc['yhat'].min():.2f}")
    with kpi_cols[3]:
        st.metric("Max", f"{fc['yhat'].max():.2f}")

    # Trend indicator
    if hist_df is not None and not hist_df.empty:
        last_hist_val = hist_df["y"].iloc[-1]
        avg_fc = fc["yhat"].mean()
        if last_hist_val != 0:
            pct_change = ((avg_fc - last_hist_val) / last_hist_val) * 100
            trend = "hausse" if pct_change > 0 else "baisse"
            st.markdown(
                f"<div style='background: {'#EAFAF1' if pct_change > 0 else '#FDEDEC'}; "
                f"border-left: 4px solid {PALETTE['success'] if pct_change > 0 else PALETTE['danger']}; "
                f"padding: 0.6rem 1rem; border-radius: 0 0.5rem 0.5rem 0; margin: 0.5rem 0;'>"
                f"<strong>Tendance :</strong> {pct_change:+.1f}% en {trend} par rapport a la derniere valeur historique"
                f"</div>",
                unsafe_allow_html=True,
            )

    # Main chart
    st.subheader("Graphique de prevision")
    fig = go.Figure()

    if hist_df is not None and not hist_df.empty:
        fig.add_trace(go.Scatter(
            x=hist_df["ds"], y=hist_df["y"],
            mode="lines", name="Historique",
            line=dict(color=PALETTE["primary"], width=2),
            hovertemplate="Date: %{x}<br>Historique: %{y:,.2f}<extra></extra>",
        ))

    fig.add_trace(go.Scatter(
        x=fc["ds"], y=fc["yhat"],
        mode="lines+markers", name="Prediction",
        line=dict(color=PALETTE["secondary"], width=2.5, dash="dash"),
        marker=dict(size=5),
        hovertemplate="Date: %{x}<br>Prediction: %{y:,.2f}<extra></extra>",
    ))

    if "yhat_upper" in fc.columns and "yhat_lower" in fc.columns:
        upper = pd.to_numeric(fc["yhat_upper"], errors="coerce")
        lower = pd.to_numeric(fc["yhat_lower"], errors="coerce")
        if upper.notna().any() and lower.notna().any():
            fig.add_trace(go.Scatter(
                x=fc["ds"], y=upper, mode="lines", line=dict(width=0), showlegend=False,
            ))
            fig.add_trace(go.Scatter(
                x=fc["ds"], y=lower, mode="lines", line=dict(width=0),
                fill="tonexty", fillcolor="rgba(231, 119, 40, 0.15)",
                name="Intervalle de confiance",
            ))

    # Transition line
    if hist_df is not None and not hist_df.empty:
        last_date = hist_df["ds"].iloc[-1]
        last_val = hist_df["y"].iloc[-1]
        first_fc_date = fc["ds"].iloc[0]
        first_fc_val = fc["yhat"].iloc[0]
        fig.add_trace(go.Scatter(
            x=[last_date, first_fc_date],
            y=[last_val, first_fc_val],
            mode="lines",
            line=dict(color="#95A5A6", width=1.5, dash="dot"),
            showlegend=False,
        ))

    fig.update_layout(
        height=500,
        xaxis_title="Date",
        yaxis_title="Valeur",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Weekly breakdown
    if len(fc) > 7:
        st.divider()
        st.subheader("Prevision par semaine")
        fc_weekly = fc.set_index("ds").resample("W")["yhat"].agg(["sum", "mean", "count"]).reset_index()
        fc_weekly.columns = ["Semaine", "Total", "Moyenne", "Nb jours"]

        c1, c2 = st.columns(2)
        with c1:
            fig_weekly = px.bar(
                fc_weekly, x="Semaine", y="Total",
                color_discrete_sequence=[PALETTE["secondary"]],
            )
            fig_weekly.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_weekly, use_container_width=True)
        with c2:
            st.dataframe(fc_weekly.round(2), use_container_width=True, hide_index=True, height=350)

    # Deviation analysis
    if hist_df is not None and not hist_df.empty:
        combined = pd.merge(hist_df, fc, on="ds", how="inner")
        if not combined.empty and "y" in combined.columns and "yhat" in combined.columns:
            st.divider()
            st.subheader("Analyse des ecarts (zone de recouvrement)")
            combined["ecart_abs"] = (combined["y"] - combined["yhat"]).abs().round(2)
            combined["ecart_pct"] = (
                (combined["y"] - combined["yhat"]) / combined["y"].replace(0, float("nan")) * 100
            ).round(2)
            st.dataframe(
                combined[["ds", "y", "yhat", "ecart_abs", "ecart_pct"]].rename(
                    columns={"y": "Reel", "yhat": "Predit", "ecart_abs": "Ecart abs.", "ecart_pct": "Ecart (%)"}
                ),
                use_container_width=True,
                hide_index=True,
            )

    # Per-series detail
    per_series = forecast_result.get("per_series") or {}
    if len(per_series) > 1:
        st.divider()
        st.subheader("Detail par serie")
        detail = pd.DataFrame({
            label: {p["ds"][:10] if isinstance(p["ds"], str) else str(p["ds"])[:10]: p["yhat"] for p in pts}
            for label, pts in per_series.items()
        })
        st.dataframe(detail.round(2), use_container_width=True)

    # Data table & download
    st.divider()
    st.subheader("Donnees de prevision")
    st.dataframe(fc, use_container_width=True, hide_index=True)

    csv = fc.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Telecharger les previsions (CSV)",
        data=csv, file_name="forecast.csv", mime="text/csv",
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Main render function
# ---------------------------------------------------------------------------

def render_predict_ui() -> None:
    """Render the full prediction UI panel."""
    st.header("Prediction avancee")
    st.markdown(
        "Selectionnez un fichier source ou chargez un CSV "
        "pour lancer une prediction en mode hors-ligne (modele local) ou en ligne (API)."
    )

    # Source selection
    source_option = st.radio(
        "Source des donnees",
        options=["Fichiers du pipeline", "Charger un CSV"],
        horizontal=True,
        key="predict_source_opt",
    )

    df = None
    date_col = "date"
    value_col = "value"

    if source_option == "Fichiers du pipeline":
        interim_dir = Path("data/interim")
        processed_dir = Path("data/processed")
        candidates = []
        if processed_dir.exists():
            candidates += sorted(processed_dir.glob("*.csv"), reverse=True)
        if interim_dir.exists():
            candidates += sorted(interim_dir.glob("*.csv"), reverse=True)

        if not candidates:
            st.info(
                "Aucun fichier trouve dans `data/interim` ou `data/processed`. "
                "Executez les etapes d'ingestion et de nettoyage, ou chargez un CSV manuellement."
            )
            return

        selected = st.selectbox(
            "Fichier source",
            options=[str(p) for p in candidates],
            key="predict_file_sel",
        )
        try:
            df = pd.read_csv(selected)
        except Exception as e:
            st.error(f"Erreur de lecture : {e}")
            return
    else:
        uploaded = st.file_uploader("Charger un CSV", type=["csv"], key="predict_csv_upload")

        # Try to restore uploaded from dashboard_state cache
        try:
            if uploaded is None and "dashboard_state" in st.session_state:
                ufiles = st.session_state["dashboard_state"].get("uploaded_files", {})
                if ufiles and ufiles.get("predict"):
                    data = ufiles["predict"].get("data")
                    name = ufiles["predict"].get("name")
                    if data:
                        uploaded = io.BytesIO(data)
                        uploaded.name = name or "restored_predict.csv"
        except Exception:
            pass

        if uploaded is not None:
            try:
                try:
                    uploaded.seek(0)
                except Exception:
                    pass
                data_bytes = uploaded.read()
                # Persist to dashboard_state
                try:
                    st.session_state.setdefault("dashboard_state", {}).setdefault("uploaded_files", {})["predict"] = {
                        "name": getattr(uploaded, "name", "predict.csv"),
                        "data": data_bytes,
                    }
                except Exception:
                    pass
                # durable copy
                try:
                    cache_dir = PROJECT_ROOT / "data" / "interim" / ".dashboard_cache"
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    if data_bytes is not None:
                        with open(cache_dir / "predict_uploaded.csv", "wb") as _f:
                            _f.write(data_bytes)
                except Exception:
                    pass
                # Load dataframe from bytes
                df = pd.read_csv(io.BytesIO(data_bytes))
            except Exception as e:
                st.error(f"Erreur de lecture : {e}")
                return

    # Fallback: restore previously cached parsed dataframe if available
    if df is None:
        try:
            last = st.session_state.get("dashboard_state", {}).get("last_results", {})
            p = last.get("predict_df")
            if p:
                try:
                    df = pd.read_pickle(p)
                except Exception:
                    try:
                        df = pd.read_csv(p)
                    except Exception:
                        df = None
        except Exception:
            df = None

    if df is None:
        return

    # Column detection
    date_candidates = [c for c in df.columns if any(k in c.lower() for k in ("date", "time", "ds"))]
    value_candidates = df.select_dtypes(include=["number"]).columns.tolist()

    c1, c2 = st.columns(2)
    with c1:
        date_col = st.selectbox(
            "Colonne de date",
            options=date_candidates if date_candidates else df.columns.tolist(),
            key="predict_date_col",
        )
    with c2:
        value_col = st.selectbox(
            "Colonne de valeur",
            options=value_candidates if value_candidates else df.columns.tolist(),
            key="predict_value_col",
        )

    # Preview
    st.subheader("Apercu des donnees")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Lignes", f"{len(df):,}")
    with c2:
        st.metric("Colonnes", f"{len(df.columns)}")
    with c3:
        if value_col in df.columns:
            st.metric(f"Moy. {value_col}", f"{df[value_col].mean():.2f}")
    st.dataframe(df.head(10), use_container_width=True, hide_index=True)

    # Prediction config
    st.divider()
    st.subheader("Configuration de la prediction")
    c1, c2 = st.columns(2)
    with c1:
        horizon = st.slider("Horizon de prediction (jours)", 1, 365, 30, key="predict_horizon")
    with c2:
        mode = st.radio("Mode", options=["Hors-ligne", "En ligne (API)"], horizontal=True, key="predict_mode")

    # Series selection: the model is trained per (store, product) series
    series_cols = detect_series_cols(df)
    selected_series = TOTAL_LABEL
    if series_cols:
        labels = series_labels(df, series_cols)
        if len(labels) > 1:
            selected_series = st.selectbox(
                f"Serie a prevoir ({' / '.join(series_cols)})",
                options=[TOTAL_LABEL] + labels,
                key="predict_series_sel",
                help="Chaque serie est prevue separement ; l'option 'Toutes' additionne leurs previsions.",
            )

    # Backend selection
    model_backend = st.selectbox(
        "Modele",
        options=["Auto", "LightGBM", "XGBoost"],
        index=0,
        key="predict_model_backend",
        help="Auto : meilleur modele disponible (MAE de test la plus faible).",
    )

    # Model status for the selected backend
    try:
        mp = predict_module.get_model_path(model_backend) if predict_module is not None else None
        if mp:
            st.markdown(
                f"<div style='background: #EAFAF1; border-left: 4px solid {PALETTE['success']}; "
                f"padding: 0.5rem 1rem; border-radius: 0 0.5rem 0.5rem 0;'>"
                f"<strong>Modele ({model_backend}) :</strong> {Path(mp).name}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.warning(
                f"Aucun modele entraine trouve pour '{model_backend}'. La prediction naive sera utilisee "
                "(lancez `python -m src.models.train`)."
            )
    except Exception:
        st.warning("Impossible de verifier le statut du modele.")

    allow_native = st.checkbox(
        "Utiliser le modèle entraîné (XGBoost/LightGBM)",
        value=True,
        key="predict_allow_native",
        help="Décocher uniquement si le modèle natif échoue sur votre système",
    )

    debug_show = st.checkbox(
        "Afficher diagnostics bruts", value=False, key="predict_debug_raw"
    )

    # API settings
    api_base = None
    if mode == "En ligne (API)":
        api_base = st.text_input(
            "URL de l'API",
            value=os.getenv("API_URL", "http://api:8000"),
            key="predict_api_url",
        )

    # Run prediction
    if st.button("Lancer la prediction", type="primary", use_container_width=True, key="predict_run"):
        with st.spinner("Preparation et prediction en cours..."):
            try:
                df_sel = filter_series(df, series_cols, selected_series)
                n_series = df_sel[series_cols].drop_duplicates().shape[0] if series_cols else 1
                st.caption(f"Donnees : {len(df_sel)} lignes, {n_series} serie(s)")

                hist_df = history_total(df_sel, date_col, value_col)
                result = run_forecast(
                    df_sel, date_col=date_col, value_col=value_col, horizon=horizon,
                    mode=mode, model_name=model_backend, use_model=allow_native, api_base=api_base,
                )

                st.success("Prediction terminee !")
                display_forecast_results(result, hist_df=hist_df)

                if debug_show:
                    st.divider()
                    st.subheader("Diagnostics bruts")
                    st.json({k: v for k, v in result.items() if k not in ("forecast", "per_series")})

            except Exception as e:
                st.error(f"Erreur : {e}")


# ---------------------------------------------------------------------------
# Standalone mode
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    st.set_page_config(page_title="Prediction", layout="wide")
    st.markdown("""
    <style>
        .block-container { padding-top: 1rem; }
        h1 { color: #0F4C75; font-weight: 700; }
        h2 { color: #1B2631; font-weight: 600; border-bottom: 2px solid #0F4C75; padding-bottom: 0.3rem; }
        div[data-testid="stMetric"] {
            background: #FFFFFF; padding: 1rem; border-radius: 0.75rem;
            border-left: 4px solid #0F4C75; box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        }
    </style>
    """, unsafe_allow_html=True)
    render_predict_ui()

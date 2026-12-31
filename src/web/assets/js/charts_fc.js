// M06-L07 : graphique signature de l'univers Prévoir (chargé à la demande avec la vue Prévisions).
// Lecture en un coup d'œil : passé observé (trait plein --obs) | origine | futur prévu (tirets --fc), fourchette
// SEULEMENT si le serveur la publie, zone « non évaluée » au-delà de l'horizon mesuré, même période l'an dernier
// (--cmp, masquable), jours de promotion déclarés (--sim). Un seul axe Y ; légende cliquable = séries masquables ;
// info-bulle avec la date réelle et J+n ; le tableau équivalent est construit par `chartAlt` sur les mêmes valeurs.
import { alpha, axisCommon, base, cssVar, mount, row, valueAxis } from "./charts.js";
import { dateShort, dateWeek, esc, num } from "./ui.js";

export const LEGEND = { obs: "Observé", fc: "Prévision", band: "Fourchette 80 % (nominal)", ly: "Même période l'an dernier",
  promo: "Promotion déclarée" };

/** `m` = `signatureModel(...)` (fc_logic.js). `fmt(v)` met en forme une valeur (unité comprise). */
export function signatureChart(el, m, { fmt = (v) => num(v), showLy = true, compact = false } = {}) {
  const nH = m.hist.length;
  const dates = [...m.hist.map((x) => x.date), ...m.fc.map((x) => x.date)];
  const lastY = nH ? m.hist[nH - 1].y : null;
  // la prévision part du dernier point observé (lecture continue) ; sans historique, de son premier jour
  const pad = (arr) => (nH > 0 ? [...Array(nH - 1).fill(null), ...arr] : arr.slice(1));
  const hist = [...m.hist.map((x) => x.y), ...Array(m.fc.length).fill(null)];
  const fc = pad([lastY, ...m.fc.map((x) => x.y)]);
  const band = m.hasBand;
  const lo = band ? pad([null, ...m.fc.map((x) => (x.lo != null && x.hi != null ? x.lo : null))]) : [];
  const width = band ? pad([null, ...m.fc.map((x) => (x.lo != null && x.hi != null ? x.hi - x.lo : null))]) : [];
  const ly = m.ly ? [...Array(nH).fill(null), ...m.fc.map((x) => m.ly[x.date] ?? null)] : null;
  const fcBy = Object.fromEntries(m.fc.map((x) => [x.date, x]));
  const promoDates = Object.keys(m.ev || {});
  const lastDate = dates[dates.length - 1];

  return mount(el, (t) => {
    const c = { obs: cssVar("--obs") || t.s1, fc: cssVar("--fc") || t.s2, cmp: cssVar("--cmp") || t.ink3,
      sim: cssVar("--sim") || t.s3 };
    const areas = [];
    if (m.fc.length && nH) areas.push([{ xAxis: dates[nH - 1], itemStyle: { color: alpha(c.fc, 0.04) } }, { xAxis: lastDate }]);
    if (m.lastEval) {
      areas.push([{ xAxis: m.lastEval, name: "Non évalué", itemStyle: { color: alpha(c.cmp, 0.16) },
        label: { show: !compact, position: "insideTop", color: t.ink2, fontSize: 11, formatter: "non évalué" } },
      { xAxis: lastDate }]);
    }
    const series = [
      { name: LEGEND.obs, type: "line", data: hist, showSymbol: false, symbolSize: 8, connectNulls: false,
        lineStyle: { width: 2, color: c.obs }, itemStyle: { color: c.obs }, areaStyle: { color: alpha(c.obs, 0.08) },
        emphasis: { disabled: true },
        markArea: areas.length ? { silent: true, data: areas } : undefined,
        markLine: nH && m.fc.length ? { silent: true, symbol: "none", lineStyle: { color: t.ink3, type: "solid", width: 1 },
          label: { show: !compact, position: "end", color: t.ink3, fontSize: 11, formatter: "dernière donnée" },
          data: [{ xAxis: dates[nH - 1] }] } : undefined },
    ];
    if (band) {
      series.push({ name: "_lo", type: "line", data: lo, stack: "band", showSymbol: false, lineStyle: { opacity: 0 },
        silent: true, tooltip: { show: false }, emphasis: { disabled: true } });
      series.push({ name: LEGEND.band, type: "line", data: width, stack: "band", showSymbol: false, lineStyle: { opacity: 0 },
        itemStyle: { color: alpha(c.fc, 0.35) }, areaStyle: { color: alpha(c.fc, 0.16) }, silent: true, emphasis: { disabled: true } });
    }
    series.push({ name: LEGEND.fc, type: "line", data: fc, showSymbol: false, symbolSize: 8,
      lineStyle: { width: 2, color: c.fc, type: [6, 4] }, itemStyle: { color: c.fc }, emphasis: { disabled: true } });
    if (ly) {
      series.push({ name: LEGEND.ly, type: "line", data: ly, showSymbol: false, symbolSize: 6,
        lineStyle: { width: 1.5, color: c.cmp, type: [2, 3] }, itemStyle: { color: c.cmp }, emphasis: { disabled: true } });
    }
    if (promoDates.length) {
      // un repère vertical par jour de promotion déclarée (une zone d'un seul jour aurait une largeur nulle sur un
      // axe de catégories) ; masquable par la légende comme les autres séries
      series.push({ name: LEGEND.promo, type: "line", data: [], itemStyle: { color: c.sim }, lineStyle: { color: c.sim, type: [3, 3] },
        markLine: { silent: true, symbol: "none", label: { show: false },
          lineStyle: { color: c.sim, type: [3, 3], width: 1.5 }, data: promoDates.map((d) => ({ xAxis: d })) } });
    }
    const legendData = [LEGEND.obs, LEGEND.fc, ...(band ? [LEGEND.band] : []), ...(ly ? [LEGEND.ly] : []),
      ...(promoDates.length ? [LEGEND.promo] : [])];
    return {
      ...base(t),
      grid: { left: 8, right: 16, top: 40, bottom: 8, containLabel: true },
      legend: { type: "scroll", top: 0, left: 0, data: legendData, itemWidth: 18, itemHeight: 8, itemGap: 14,
        textStyle: { color: t.ink2, fontSize: 12 }, inactiveColor: t.ink3,   // texte inactif lisible (contraste ≥ 4,5:1) ; l'icône grisée porte l'état
        selected: ly ? { [LEGEND.ly]: !!showLy } : {} },
      tooltip: {
        ...base(t).tooltip,
        formatter: (ps) => {
          const i = ps[0].dataIndex;
          const d = dates[i];
          const f = fcBy[d];
          let html = `<div style="font-weight:600;margin-bottom:2px">${esc(dateWeek(d))}${f ? ` · J+${f.h}` : ""}</div>`;
          if (i < nH) html += row(c.obs, LEGEND.obs, hist[i] == null ? "non disponible" : esc(fmt(hist[i])));
          if (f) {
            html += row(c.fc, LEGEND.fc, f.y == null ? "non disponible" : esc(fmt(f.y)));
            if (band) html += row(c.fc, LEGEND.band, f.lo != null && f.hi != null ? `${esc(fmt(f.lo))} – ${esc(fmt(f.hi))}` : "non publiée", true);
            if (ly) html += row(c.cmp, LEGEND.ly, ly[i] == null ? "non disponible" : esc(fmt(ly[i])));
            if (m.ev[d]) html += row(c.sim, LEGEND.promo, `${m.ev[d]} série${m.ev[d] >= 2 ? "s" : ""}`, true);
            if (m.cl[d]) html += row(t.ink3, "Fermeture déclarée", `${m.cl[d]} série${m.cl[d] >= 2 ? "s" : ""}`, true);
            if (m.lastEval && d > m.lastEval) html += `<div style="margin-top:4px;color:${t.ink2}">Erreur non mesurée à cette échéance.</div>`;
          }
          return html;
        },
      },
      xAxis: { type: "category", data: dates, boundaryGap: false, ...axisCommon(t),
        axisLabel: { color: t.ink3, hideOverlap: true, formatter: (v) => dateShort(v) } },
      yAxis: valueAxis(t, (v) => num(v)),
      series,
    };
  });
}

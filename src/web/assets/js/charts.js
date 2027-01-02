// Graphiques ECharts lus depuis les jetons CSS (clair/sombre sélectionnés).
// Règles : traits 2 px, voile 10 %, grille fine pleine, un seul axe Y,
// textes dans les encres (jamais la couleur de la série), info-bulle au survol.
import { dateShort, dateWeek, esc, num } from "./ui.js";

const live = new Set();

export function tokens() {
  const cs = getComputedStyle(document.documentElement);
  const v = (n) => cs.getPropertyValue(n).trim();
  return {
    s1: v("--series-1"), s2: v("--series-2"), s3: v("--series-3"),
    ink: v("--ink"), ink2: v("--ink-2"), ink3: v("--ink-3"), grid: v("--grid"),
    surface: v("--surface"), surface2: v("--surface-2"), border: v("--border"), font: v("--font"),
  };
}

export const alpha = (hex, a) => {
  const h = hex.replace("#", "");
  const n = parseInt(h.length === 3 ? h.replace(/./g, "$&$&") : h, 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
};

// M06-L03 (UX-29) : ECharts (≈ 1 Mo) n'est téléchargé qu'au premier graphique, jamais par l'écran de connexion.
// Même origine : la CSP `script-src 'self'` reste inchangée.
const ECHARTS_SRC = "/assets/vendor/echarts.min.js";
let echartsLoad = null;
export function loadCharts() {
  if (window.echarts) return Promise.resolve(window.echarts);
  if (!echartsLoad) {
    echartsLoad = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = ECHARTS_SRC; s.async = true;
      s.onload = () => (window.echarts ? resolve(window.echarts) : reject(new Error("echarts")));
      s.onerror = () => { echartsLoad = null; s.remove(); reject(new Error("echarts")); };
      document.head.appendChild(s);
    });
  }
  return echartsLoad;
}

/** Monte un graphique ; `build(tokens)` renvoie l'option ECharts. `after(chart)` reçoit l'instance (immédiate ou
 *  différée au chargement de la bibliothèque). Sans bibliothèque disponible, l'élément garde son contenu (le
 *  tableau équivalent reste accessible) et un message sobre le remplace en cas d'échec. */
export function mount(el, build, after) {
  if (!el) return null;
  if (!window.echarts) {
    el.setAttribute("aria-busy", "true");
    loadCharts().then(() => {
      el.removeAttribute("aria-busy");
      if (document.body.contains(el)) { const c = mount(el, build); if (c && after) after(c); }
    }, () => {
      el.removeAttribute("aria-busy");
      if (document.body.contains(el)) el.innerHTML = '<p class="chart-fail">Graphique indisponible : la bibliothèque de tracé n’a pas pu être chargée. Le tableau reste disponible.</p>';
    });
    return null;
  }
  // Redessin dans le même élément (simulation, changement de période) : ECharts renverrait
  // l'ancienne instance, dont le dessin a pu être retiré du DOM → graphe vide. On la détruit d'abord.
  for (const e of live) {
    if (e.el === el) { e.ro.disconnect(); e.chart.dispose(); live.delete(e); }
  }
  window.echarts.getInstanceByDom(el)?.dispose();
  el.innerHTML = "";
  const chart = window.echarts.init(el, null, { renderer: "svg" });
  const entry = { el, chart, build };
  const render = () => chart.setOption({ ...build(tokens()), ...motion() }, true);
  entry.render = render;
  render();
  entry.ro = new ResizeObserver(() => chart.resize());
  entry.ro.observe(el);
  live.add(entry);
  return chart;
}

/** M06-L04 (UX-13) : tableau équivalent d'un graphique, construit sur les MÊMES valeurs et les mêmes formats que le
 *  tracé (aucun recalcul). Une valeur absente est écrite « non disponible », jamais 0. */
export const NA = "non disponible";
export function altTableHtml(caption, head, rows, { summary = "Voir en tableau" } = {}) {
  return `<summary>${esc(summary)}</summary><div class="table-wrap"><table class="t"><caption class="sr-only">${esc(caption)}</caption>
    <thead><tr>${head.map((h, i) => `<th scope="col"${i ? ' class="r"' : ""}>${esc(h)}</th>`).join("")}</tr></thead>
    <tbody>${rows.map((r) => `<tr>${r.map((c, i) => (i ? `<td class="r num">${esc(c ?? NA)}</td>` : `<th scope="row" class="nowrap">${esc(c)}</th>`)).join("")}</tr>`).join("")}</tbody></table></div>`;
}
/** Nom accessible du graphique + tableau équivalent placé juste après lui (conservé ouvert d'un redessin à l'autre). */
export function chartAlt(el, { title, head, rows }) {
  if (!el) return;
  el.setAttribute("role", "img");
  el.setAttribute("aria-label", `${title}. Les valeurs sont dans le tableau « Voir en tableau » qui suit.`);
  let box = el.nextElementSibling?.matches?.("details.chart-alt") ? el.nextElementSibling : null;
  if (!box) { box = document.createElement("details"); box.className = "chart-alt"; el.insertAdjacentElement("afterend", box); }
  const open = box.open;
  box.innerHTML = altTableHtml(title, head, rows);
  box.open = open;
}

/** Détruit les graphiques dont l'élément a quitté le document. */
export function sweep(all = false) {
  for (const e of live) {
    if (all || !document.body.contains(e.el)) { e.ro.disconnect(); e.chart.dispose(); live.delete(e); }
  }
}
export const rerenderAll = () => { sweep(); live.forEach((e) => e.render()); };
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", rerenderAll);

// Mouvement (L03-E) : 260 ms maximum pour un graphique, aucun en mouvement réduit.
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
export const motion = () => (reduced.matches ? { animation: false } : { animationDuration: 260, animationDurationUpdate: 200 });

export function base(t) {
  return {
    textStyle: { fontFamily: t.font, color: t.ink3, fontSize: 12 },
    grid: { left: 8, right: 16, top: 16, bottom: 8, containLabel: true },
    tooltip: {
      trigger: "axis", confine: true, backgroundColor: t.surface, borderColor: t.border, borderWidth: 1,
      padding: [8, 10], textStyle: { color: t.ink, fontSize: 12.5 },
      extraCssText: "box-shadow:0 8px 24px rgba(0,0,0,.14);border-radius:8px;",
      axisPointer: { type: "line", lineStyle: { color: t.ink3, width: 1, type: "solid" } },
    },
  };
}
export const axisCommon = (t) => ({
  axisLine: { lineStyle: { color: t.grid } }, axisTick: { show: false },
  axisLabel: { color: t.ink3, hideOverlap: true }, splitLine: { show: false },
});
export const valueAxis = (t, fmt = (v) => num(v)) => ({
  type: "value", axisLabel: { color: t.ink3, formatter: fmt }, splitLine: { lineStyle: { color: t.grid, width: 1 } },
  axisLine: { show: false }, axisTick: { show: false },
});
export const row = (color, label, value, band = false) =>
  `<div style="display:flex;align-items:center;gap:8px;margin-top:3px">
     <span style="width:10px;height:${band ? 8 : 3}px;border-radius:2px;background:${color};${band ? "opacity:.35" : ""}"></span>
     <span style="flex:1">${esc(label)}</span><b style="font-variant-numeric:tabular-nums">${value}</b></div>`;

/**
 * Réel + prévision avec fourchette 80 % (et scénario optionnel).
 * history : [{date, y}] ; forecast : [{date, y, lo, hi}] ; scenario : [{date, y}]
 */
export function forecastChart(el, { history, forecast, scenario = null, unit = "", markToday = true, band = true }) {
  const u = unit ? ` ${unit}` : "";
  const dates = [...history.map((d) => d.date), ...forecast.map((d) => d.date)];
  const nH = history.length;
  // la prévision part du dernier point réel pour une lecture continue ; sans historique (M04-L10, ML-43 : unités
  // mêlées, aucun total commun), elle commence à son premier jour — jamais Array(-1)
  const pad = (arr) => (nH > 0 ? [...Array(nH - 1).fill(null), ...arr] : arr.slice(1));
  const hist = history.map((d) => d.y);
  const lastY = hist.length ? hist[hist.length - 1] : null;
  const fc = pad([lastY, ...forecast.map((d) => d.y)]);
  const lo = pad([lastY, ...forecast.map((d) => d.lo)]);
  const hiMinusLo = pad([0, ...forecast.map((d) => (d.hi ?? d.y) - (d.lo ?? d.y))]);
  const sc = scenario ? pad([lastY, ...scenario.map((d) => d.y)]) : null;
  const byDate = Object.fromEntries(forecast.map((d) => [d.date, d]));
  const scBy = scenario ? Object.fromEntries(scenario.map((d) => [d.date, d])) : {};

  return mount(el, (t) => ({
    ...base(t),
    grid: { left: 8, right: 16, top: 16, bottom: 8, containLabel: true },
    tooltip: {
      ...base(t).tooltip,
      formatter: (ps) => {
        const d = dates[ps[0].dataIndex];
        const i = ps[0].dataIndex;
        let html = `<div style="font-weight:600;margin-bottom:2px">${dateWeek(d)}</div>`;
        if (i < nH) html += row(t.s1, "Observé", num(hist[i]) + esc(u));
        const f = byDate[d];
        if (f) {
          html += row(t.s2, "Prévision", num(f.y) + esc(u));
          if (band && f.lo != null) html += row(t.s2, "Fourchette (80 % nominal)", `${num(f.lo)} – ${num(f.hi)}${esc(u)}`, true);
          if (scBy[d]) html += row(t.s3, "Scénario", num(scBy[d].y) + esc(u));
        }
        return html;
      },
    },
    xAxis: { type: "category", data: dates, boundaryGap: false, ...axisCommon(t),
      axisLabel: { color: t.ink3, hideOverlap: true, formatter: (v) => dateShort(v) } },
    yAxis: valueAxis(t),
    series: [
      { name: "Réel", type: "line", data: [...hist, ...Array(forecast.length).fill(null)], showSymbol: false, symbolSize: 8,
        lineStyle: { width: 2, color: t.s1 }, itemStyle: { color: t.s1 }, areaStyle: { color: alpha(t.s1, 0.1) },
        emphasis: { disabled: true },
        markArea: markToday && forecast.length ? { silent: true, itemStyle: { color: alpha(t.ink3, 0.06) },
          label: { show: true, position: "insideTopRight", color: t.ink3, fontSize: 11, formatter: "Prévision" },
          data: [[{ xAxis: dates[nH - 1] }, { xAxis: dates[dates.length - 1] }]] } : undefined,
        // séparation explicite entre le dernier jour observé et le premier jour prévu
        markLine: markToday && forecast.length && nH ? { silent: true, symbol: "none", lineStyle: { color: t.ink3, type: "dashed", width: 1 },
          label: { show: false }, data: [{ xAxis: dates[nH - 1] }] } : undefined },
      { name: "_lo", type: "line", data: lo, stack: "band", showSymbol: false, lineStyle: { opacity: 0 }, silent: true,
        tooltip: { show: false }, emphasis: { disabled: true } },
      { name: "Fourchette (80 % nominal)", type: "line", data: band ? hiMinusLo : [], stack: "band", showSymbol: false, lineStyle: { opacity: 0 },
        areaStyle: { color: alpha(t.s2, 0.18) }, silent: true, emphasis: { disabled: true } },
      { name: "Prévision", type: "line", data: fc, showSymbol: false, symbolSize: 8,
        lineStyle: { width: 2, color: t.s2 }, itemStyle: { color: t.s2 }, emphasis: { disabled: true } },
      ...(sc ? [{ name: "Scénario", type: "line", data: sc, showSymbol: false, symbolSize: 8,
        lineStyle: { width: 2, color: t.s3 }, itemStyle: { color: t.s3 }, emphasis: { disabled: true } }] : []),
    ],
  }));
}

/** Stock d'un produit (M05-L09) : relevés RÉELS (points, jamais reliés ni reconstitués) distincts du stock
 *  PROJETÉ (ligne pointillée, à partir de la prévision). Repères : date de décision, réceptions, première rupture.
 *  `scenario` (facultatif) = stock projeté sous hypothèses, jamais confondu avec la projection de référence. */
export function stockChart(el, { observed = [], projected = [], scenario = null, decisionDate = null, arrivals = [],
  firstRisk = null, unit = "", minimum = null } = {}) {
  const dates = [...new Set([...observed.map((d) => d.date), ...projected.map((d) => d.date),
    ...(scenario || []).map((d) => d.date)])].sort();
  const at = (arr, k = "y") => { const m = Object.fromEntries(arr.map((d) => [d.date, d[k]])); return dates.map((d) => m[d] ?? null); };
  const obs = at(observed), proj = at(projected), sc = scenario ? at(scenario) : null;
  const u = unit ? ` ${unit}` : "";
  return mount(el, (t) => ({
    ...base(t),
    tooltip: { ...base(t).tooltip, formatter: (ps) => {
      const i = ps[0].dataIndex;
      let h = `<div style="font-weight:600;margin-bottom:2px">${dateWeek(dates[i])}</div>`;
      if (obs[i] != null) h += row(t.s1, "Relevé réel", num(obs[i]) + u);
      if (proj[i] != null) h += row(t.s2, "Stock projeté (fin de journée)", num(proj[i]) + u);
      if (sc && sc[i] != null) h += row(t.s3, "Scénario (hypothèses)", num(sc[i]) + u);
      return h;
    } },
    xAxis: { type: "category", data: dates, boundaryGap: false, ...axisCommon(t),
      axisLabel: { color: t.ink3, hideOverlap: true, formatter: (v) => dateShort(v) } },
    yAxis: valueAxis(t),
    series: [
      { name: "Relevé réel", type: "line", data: obs, connectNulls: false, showSymbol: true, symbol: "circle", symbolSize: 8,
        lineStyle: { width: 0 }, itemStyle: { color: t.s1, borderColor: t.surface, borderWidth: 2 }, emphasis: { disabled: true },
        markLine: { silent: true, symbol: "none", lineStyle: { color: t.ink3, type: "solid", width: 1 },
          label: { color: t.ink3, fontSize: 11, formatter: (p) => p.name },
          data: [
            // L10-C : repères étiquetés à des hauteurs différentes (jamais superposés), libellés en clair ; L10-F : à droite
            // du trait (« …Bottom »), jamais sur les graduations de l'axe quand le repère est au bord gauche (320 px)
            ...(decisionDate && dates.includes(decisionDate) ? [{ name: "Décision", xAxis: decisionDate, label: { position: "insideEndBottom" } }] : []),
            ...arrivals.filter((d) => dates.includes(d)).map((d) => ({ name: "Réception", xAxis: d, lineStyle: { type: "dashed", color: t.ink3 }, label: { position: "insideMiddleBottom" } })),
            ...(firstRisk && dates.includes(firstRisk) ? [{ name: "Rupture projetée", xAxis: firstRisk, lineStyle: { type: "dotted", color: t.ink2, width: 2 }, label: { position: "insideStartBottom" } }] : []),
            { name: "0", yAxis: 0, lineStyle: { color: t.grid }, label: { show: false } },
            ...(minimum != null ? [{ name: "Stock minimal", yAxis: minimum, lineStyle: { type: "dashed", color: t.ink3 }, label: { position: "insideEndTop" } }] : []),
          ] } },
      { name: "Stock projeté", type: "line", data: proj, showSymbol: false, symbolSize: 8,
        lineStyle: { width: 2, type: "dashed", color: t.s2 }, itemStyle: { color: t.s2 }, emphasis: { disabled: true } },
      ...(sc ? [{ name: "Scénario", type: "line", data: sc, showSymbol: false, symbolSize: 8,
        lineStyle: { width: 2, color: t.s3 }, itemStyle: { color: t.s3 }, emphasis: { disabled: true } }] : []),
    ],
  }));
}

/**
 * M06-L05 (L05-F) : projection « signature » d'une référence (prototype S de L01). `days` = lignes fusionnées par
 * date (projection.js) : { date, obs, proj, scen, short, rc, rp, open }. Relevés réels en points, stock actuel
 * marqué, projection en tirets, scénario en trait plein, zone de manque NOMMÉE (ventes perdues ou demande en
 * attente selon le mode du calcul), jours fermés déclarés et projection inconnue en zones distinctes, réceptions
 * confirmées (trait plein) et prévues (tirets), rupture projetée, ligne zéro. Aucune valeur inventée : une case
 * absente reste un trou ; l'axe ne descend sous zéro que si un relevé réel est négatif.
 */
export function projectionChart(el, { days, unit = "", decisionDate = null, firstRisk = null, current = null,
  shortName = "Ventes perdues projetées", minimum = null } = {}, after) {
  const dates = days.map((d) => d.date);
  const u = unit ? `\u00a0${unit}` : "";
  const ranges = (pred) => {
    const out = [];
    let s = null;
    days.forEach((d, i) => {
      if (pred(d) && s == null) s = i;
      if ((!pred(d) || i === days.length - 1) && s != null) { out.push([s, pred(d) ? i : i - 1]); s = null; }
    });
    return out;
  };
  const cs = getComputedStyle(document.documentElement);
  const crit = cs.getPropertyValue("--critical").trim() || "#d23b3c";
  const na = cs.getPropertyValue("--na").trim() || "#8899a9";
  const hasScen = days.some((d) => d.scen != null);
  // valeurs toutes entières (pièces…) : graduations entières ; tout à 0 : axe 0 → 1 sans décimales inventées
  const vals = days.flatMap((d) => [d.obs, d.proj, d.scen]).filter((x) => typeof x === "number");
  const ints = vals.length > 0 && vals.every(Number.isInteger) && (minimum == null || Number.isInteger(minimum));
  // M06-L11 (§2.3) : un texte n'est écrit dans une zone que si elle est seule de son espèce ; répétées (semaines coupées
  // par les jours fermés), elles sont nommées une fois par la légende. La première rupture est nommée et datée.
  const closed = ranges((d) => d.open === "ferme"), unknown = ranges((d) => d.inProj && d.proj == null);
  const zoneLabel = (list, color) => ({ show: list.length === 1, color, fontSize: 10, position: "insideTop" });
  const riskOnDecision = firstRisk && firstRisk === decisionDate;
  return mount(el, (t) => ({
    ...base(t),
    grid: { left: 8, right: 16, top: 26, bottom: 8, containLabel: true },
    tooltip: { ...base(t).tooltip, formatter: (ps) => {
      const d = days[ps[0].dataIndex];
      let h = `<div style="font-weight:600;margin-bottom:2px">${dateWeek(d.date)}${d.open === "ferme" ? " · fermé (déclaré)" : ""}</div>`;
      if (d.obs != null) h += row(t.s1, "Relevé réel", num(d.obs) + u);
      if (d.proj != null) h += row(t.s2, "Stock projeté (fin de journée)", num(d.proj) + u);
      else if (d.inProj) h += row(na, "Stock projeté", "inconnu");
      if (d.scen != null) h += row(t.s3, "Scénario simulé", num(d.scen) + u);
      if (d.short > 0) h += row(crit, shortName, num(d.short) + u);
      if (d.rc > 0) h += row(t.ink2, "Réception confirmée", num(d.rc) + u);
      if (d.rp > 0) h += row(t.ink3, "Réception prévue", num(d.rp) + u);
      return h;
    } },
    xAxis: { type: "category", data: dates, boundaryGap: false, ...axisCommon(t),
      axisLabel: { color: t.ink3, hideOverlap: true, formatter: (v) => dateShort(v) } },
    yAxis: { ...valueAxis(t), min: (v) => Math.min(0, v.min), ...(ints ? { minInterval: 1 } : {}) },
    series: [
      { name: "Relevé réel", type: "line", data: days.map((d) => d.obs), connectNulls: false, showSymbol: true,
        symbol: "circle", symbolSize: 8, lineStyle: { width: 0 }, itemStyle: { color: t.s1, borderColor: t.surface, borderWidth: 2 },
        emphasis: { disabled: true },
        // stock actuel : point agrandi, nommé dans la légende (aucune étiquette superposée aux repères)
        markPoint: current ? { silent: true, symbol: "circle", symbolSize: 14, itemStyle: { color: t.s1, borderColor: t.surface, borderWidth: 3 },
          label: { show: false }, data: [{ coord: [current.date, current.y] }] } : undefined,
        markArea: { silent: true, data: [
          ...closed.map(([a, b]) => [{ name: "Fermé", xAxis: dates[a], itemStyle: { color: alpha(t.ink3, 0.24), borderColor: alpha(t.ink3, 0.45), borderWidth: 1, borderType: "dashed" },
            label: zoneLabel(closed, t.ink3) }, { xAxis: dates[b] }]),
          ...unknown.map(([a, b]) => [{ name: "Projection inconnue", xAxis: dates[a],
            itemStyle: { color: alpha(na, 0.14) }, label: zoneLabel(unknown, t.ink3) }, { xAxis: dates[b] }]),
        ] },
        markLine: { silent: true, symbol: "none", label: { color: t.ink3, fontSize: 11, formatter: (p) => p.name },
          data: [
            // étiquettes horizontales au-dessus du tracé ; la rupture projetée (pointillés) est nommée dans la légende
            ...(decisionDate && dates.includes(decisionDate) ? [{ name: riskOnDecision ? "Décision · rupture projetée" : "Décision", xAxis: decisionDate, lineStyle: { color: riskOnDecision ? crit : t.ink3, type: riskOnDecision ? "dotted" : "solid", width: riskOnDecision ? 2 : 1 }, label: { position: "end", rotate: 0 } }] : []),
            ...days.filter((d) => d.rc > 0).map((d) => ({ name: "Réception", xAxis: d.date, lineStyle: { color: t.ink2, type: "solid", width: 1 }, label: { show: false } })),
            ...days.filter((d) => d.rp > 0 && !(d.rc > 0)).map((d) => ({ name: "Réception prévue", xAxis: d.date, lineStyle: { color: t.ink3, type: "dashed", width: 1 }, label: { show: false } })),
            ...(firstRisk && dates.includes(firstRisk) && !riskOnDecision ? [{ name: `1re rupture · ${dateShort(firstRisk)}`, xAxis: firstRisk, lineStyle: { type: "dotted", color: crit, width: 2 }, label: { position: "end", rotate: 0, color: t.ink, fontWeight: 600 } }] : []),   // texte en encre (UX-134) ; la ligne porte la couleur critique
            { name: "0", yAxis: 0, lineStyle: { color: t.ink3, width: 1 }, label: { show: false } },
            ...(minimum != null ? [{ name: "Stock minimal (hypothèse)", yAxis: minimum, lineStyle: { type: "dashed", color: t.ink3 }, label: { position: "insideEndTop" } }] : []),
          ] } },
      { name: "Stock projeté", type: "line", data: days.map((d) => d.proj), showSymbol: false, symbolSize: 8, connectNulls: false,
        lineStyle: { width: 2, type: "dashed", color: t.s2 }, itemStyle: { color: t.s2 }, emphasis: { disabled: true },
        markArea: { silent: true, data: ranges((d) => d.short > 0).map(([a, b]) => [{ name: shortName, xAxis: dates[a],
          itemStyle: { color: alpha(crit, 0.13), borderColor: alpha(crit, 0.5), borderWidth: 1 },
          label: { show: false } }, { xAxis: dates[b] }]) } },
      ...(hasScen ? [{ name: "Scénario", type: "line", data: days.map((d) => d.scen), showSymbol: false, symbolSize: 8,
        lineStyle: { width: 2, color: t.s3 }, itemStyle: { color: t.s3 }, emphasis: { disabled: true } }] : []),
    ],
  }), after);
}

/** Barres horizontales groupées : période précédente (réel) vs prévision. */
export function compareBars(el, rows, { onClick } = {}) {
  const r = [...rows].reverse();
  const bind = (c) => { if (onClick) c.on("click", (p) => onClick(r[p.dataIndex])); };
  const chart = mount(el, (t) => ({
    ...base(t),
    grid: { left: 8, right: 24, top: 8, bottom: 8, containLabel: true },
    tooltip: { ...base(t).tooltip, axisPointer: { type: "shadow", shadowStyle: { color: alpha(t.ink3, 0.08) } },
      formatter: (ps) => {
        const x = r[ps[0].dataIndex];
        return `<div style="font-weight:600;margin-bottom:2px">${esc(x.name)}</div>` +
          row(t.s1, "Période précédente", num(x.previous)) + row(t.s2, "Prévision", num(x.forecast)) +
          (x.delta_pct != null ? `<div style="margin-top:4px;color:${t.ink3}">Variation ${(x.delta_pct > 0 ? "+" : "") + (x.delta_pct * 100).toFixed(1).replace(".", ",")} %</div>` : "");
      } },
    xAxis: valueAxis(t),
    yAxis: { type: "category", data: r.map((x) => x.name), ...axisCommon(t), axisLabel: { color: t.ink2, width: 120, overflow: "truncate" } },
    series: [
      { name: "Période précédente", type: "bar", data: r.map((x) => x.previous), barGap: "12%", barCategoryGap: "32%",
        itemStyle: { color: t.s1, borderRadius: [0, 4, 4, 0] } },
      { name: "Prévision", type: "bar", data: r.map((x) => x.forecast),
        itemStyle: { color: t.s2, borderRadius: [0, 4, 4, 0] } },
    ],
  }), bind);
  if (chart) bind(chart);
  return chart;
}

/** Courbes (≤ 3) sur catégories ; `series` = [{name, data, slot}] */
export function lines(el, categories, series, { yFmt = (v) => num(v), xFmt = (v) => v, valueFmt = yFmt, title = "", xName = "" } = {}) {
  if (title) chartAlt(el, { title, head: [xName, ...series.map((s) => s.name)],
    rows: categories.map((c, i) => [xFmt(c), ...series.map((s) => (s.data[i] == null ? NA : valueFmt(s.data[i])))]) });
  return mount(el, (t) => {
    const col = [t.s1, t.s2, t.s3];
    return {
      ...base(t),
      tooltip: { ...base(t).tooltip, formatter: (ps) =>
        `<div style="font-weight:600;margin-bottom:2px">${esc(xFmt(categories[ps[0].dataIndex]))}</div>` +
        ps.map((p) => row(col[series[p.seriesIndex].slot ?? p.seriesIndex], p.seriesName, valueFmt(p.value))).join("") },
      xAxis: { type: "category", data: categories, boundaryGap: false, ...axisCommon(t), axisLabel: { color: t.ink3, formatter: xFmt } },
      yAxis: valueAxis(t, yFmt),
      series: series.map((s, i) => ({
        name: s.name, type: "line", data: s.data, symbol: "circle", symbolSize: 8, showSymbol: true,
        lineStyle: { width: 2, color: col[s.slot ?? i] }, itemStyle: { color: col[s.slot ?? i], borderColor: t.surface, borderWidth: 2 },
        emphasis: { disabled: true },
      })),
    };
  });
}

/** Colonnes simples (une série) ; valeurs étiquetées. */
export function columns(el, categories, values, { yFmt = (v) => num(v), name = "", slot = 0, labelFmt = yFmt, title = "", xName = "" } = {}) {
  if (title) chartAlt(el, { title, head: [xName, name], rows: categories.map((c, i) => [c, values[i] == null ? NA : labelFmt(values[i])]) });
  return mount(el, (t) => {
    const c = [t.s1, t.s2, t.s3][slot];
    return {
      ...base(t),
      grid: { left: 8, right: 8, top: 22, bottom: 8, containLabel: true },
      tooltip: { ...base(t).tooltip, axisPointer: { type: "shadow", shadowStyle: { color: alpha(t.ink3, 0.08) } },
        formatter: (ps) => `<div style="font-weight:600;margin-bottom:2px">${esc(categories[ps[0].dataIndex])}</div>` + row(c, name, labelFmt(ps[0].value)) },
      xAxis: { type: "category", data: categories, ...axisCommon(t) },
      yAxis: valueAxis(t, yFmt),
      series: [{ name, type: "bar", data: values, barCategoryGap: "38%", itemStyle: { color: c, borderRadius: [4, 4, 0, 0] },
        label: { show: true, position: "top", color: t.ink2, fontSize: 11, formatter: (p) => labelFmt(p.value) } }],
    };
  });
}

/**
 * Suivi : erreur de chaque semaine vendue depuis la mise en service (barres), comparée à ce que
 * le test promettait (zone grise = de la meilleure à la pire semaine du test, trait = moyenne).
 */
export function trackingChart(el, weeks, ref, { yFmt = (v) => num(v), labelFmt = yFmt, name = "" } = {}) {
  const cats = weeks.map((w) => `${dateShort(w.start)}`);
  return mount(el, (t) => ({
    ...base(t),
    grid: { left: 8, right: 8, top: 22, bottom: 8, containLabel: true },
    tooltip: { ...base(t).tooltip, axisPointer: { type: "shadow", shadowStyle: { color: alpha(t.ink3, 0.08) } },
      formatter: (ps) => {
        const w = weeks[ps[0].dataIndex];
        return `<div style="font-weight:600;margin-bottom:2px">Semaine du ${esc(dateWeek(w.start))}</div>` + row(t.s1, name, labelFmt(w.weekly_WAPE)) +
          (ref ? row(t.ink3, "Test : moyenne", labelFmt(ref.weekly_WAPE_mean)) + row(t.ink3, "Test : pire semaine", labelFmt(ref.weekly_WAPE_max)) : "");
      } },
    xAxis: { type: "category", data: cats, ...axisCommon(t) },
    yAxis: { ...valueAxis(t, yFmt), max: (v) => Math.max(v.max, ref ? ref.weekly_WAPE_max : 0) * 1.15 },
    series: [{
      name, type: "bar", data: weeks.map((w) => w.weekly_WAPE), barMaxWidth: 36, itemStyle: { color: t.s1, borderRadius: [4, 4, 0, 0] },
      label: { show: weeks.length <= 16, position: "top", color: t.ink2, fontSize: 11, formatter: (p) => labelFmt(p.value) },
      markArea: ref ? { silent: true, itemStyle: { color: alpha(t.ink3, 0.12) }, data: [[{ yAxis: ref.weekly_WAPE_min }, { yAxis: ref.weekly_WAPE_max }]] } : undefined,
      markLine: ref ? { silent: true, symbol: "none", lineStyle: { color: t.ink3, type: "dashed", width: 1 }, label: { show: false },
        data: [{ yAxis: ref.weekly_WAPE_mean }] } : undefined,
    }],
  }));
}

// ---------------------------------------------------------------- M06-L06 : analyses des ventes
// Couleurs : période = bleu des observations ; référence = gris de contexte en tirets (deux encodages, jamais la
// couleur seule) ; l'orange reste réservé aux prévisions. Aucun lissage, aucune jonction à travers une absence
// (`connectNulls: false`) ; un point partiel est creux. Validation : `docs/module_06/CONTRAT_ANALYSES_COMMERCIALES.md`.
export const cssVar = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

/**
 * Deux périodes alignées par position (ou par date N-1). `cur` / `ref` : [{start, end, value, status}] ; `ref` peut
 * contenir null (aucun homologue). `fmt` met en forme une valeur, `period(x)` un intervalle de dates.
 */
export function periodLines(el, { cur, ref = null, fmt = (v) => num(v), period = (x) => x.start, curName = "Période", refName = "Référence", onReset } = {}) {
  const pt = (x) => (x && x.value != null ? { value: x.value, symbol: x.status === "complet" ? "circle" : "emptyCircle" } : null);
  return mount(el, (t) => {
    const obs = cssVar("--obs"), cmp = cssVar("--cmp");
    return {
      ...base(t),
      grid: { left: 8, right: 40, top: 16, bottom: 30, containLabel: true },
      tooltip: { ...base(t).tooltip, formatter: (ps) => {
        const i = ps[0].dataIndex, c = cur[i], r = ref ? ref[i] : null;
        const val = (x) => (!x ? "aucun homologue" : x.value == null ? (x.status === "hors_historique" ? "hors historique" : "inconnu") : `${fmt(x.value)}${x.status === "partiel" ? " (partiel)" : ""}`);
        return `<div style="font-weight:600;margin-bottom:2px">${esc(curName)} : ${esc(period(c))}</div>${row(obs, curName, esc(val(c)))}` +
          (ref ? `<div style="margin-top:6px;color:${t.ink3}">${esc(refName)} : ${esc(r ? period(r) : "—")}</div>${row(cmp, refName, esc(val(r)))}` : "");
      } },
      legend: { show: false },
      xAxis: { type: "category", data: cur.map((x) => period(x)), boundaryGap: false, ...axisCommon(t) },
      yAxis: valueAxis(t, fmt),
      dataZoom: cur.length > 60 ? [{ type: "inside" }, { type: "slider", height: 14, bottom: 4, brushSelect: false }] : [],
      series: [
        ...(ref ? [{ name: refName, type: "line", data: ref.map(pt), connectNulls: false, smooth: false, symbolSize: 7,
          lineStyle: { width: 2, color: cmp, type: "dashed" }, itemStyle: { color: cmp, borderColor: t.surface, borderWidth: 1 }, emphasis: { disabled: true } }] : []),
        { name: curName, type: "line", data: cur.map(pt), connectNulls: false, smooth: false, symbolSize: 8,
          lineStyle: { width: 2, color: obs }, itemStyle: { color: obs, borderColor: t.surface, borderWidth: 1 }, emphasis: { disabled: true } },
      ],
    };
  }, (c) => { if (onReset) c.on("dataZoom", () => onReset(true)); });
}

/** Barres divergentes horizontales (contributions) : `rows` = [{name, value}] ; hausse et baisse en deux teintes. */
export function divergingBars(el, rows, { fmt = (v) => num(v), onClick } = {}) {
  const r = [...rows].reverse();
  const bind = (c) => { if (onClick) c.on("click", (p) => onClick(r[p.dataIndex])); };
  const chart = mount(el, (t) => {
    const up = cssVar("--div-up") || cssVar("--obs"), down = cssVar("--div-down") || cssVar("--cmp");
    return {
      ...base(t),
      grid: { left: 8, right: 56, top: 8, bottom: 8, containLabel: true },
      tooltip: { ...base(t).tooltip, axisPointer: { type: "shadow", shadowStyle: { color: alpha(t.ink3, 0.08) } },
        formatter: (ps) => { const x = r[ps[0].dataIndex]; return `<div style="font-weight:600">${esc(x.name)}</div>${row(x.value >= 0 ? up : down, x.value >= 0 ? "Hausse" : "Baisse", esc(fmt(x.value)))}`; } },
      // M06-L07 : en largeur étroite, graduations masquées (elles se chevauchaient) : chaque barre porte sa valeur
      xAxis: { ...valueAxis(t, fmt), splitNumber: el.clientWidth < 520 ? 2 : 5, axisLabel: { show: el.clientWidth >= 520, color: t.ink3, formatter: fmt, hideOverlap: true }, splitLine: { lineStyle: { color: t.grid } } },
      yAxis: { type: "category", data: r.map((x) => x.name), ...axisCommon(t), axisLabel: { color: t.ink2, width: 140, overflow: "truncate" } },
      series: [{ type: "bar", barMaxWidth: 18, data: r.map((x) => ({ value: x.value, itemStyle: { color: x.value >= 0 ? up : down,
        borderRadius: x.value >= 0 ? [0, 4, 4, 0] : [4, 0, 0, 4] } })),
        label: { show: true, position: "right", color: t.ink2, fontSize: 11, formatter: (p) => fmt(p.value) } }],
    };
  }, bind);
  if (chart) bind(chart);
  return chart;
}

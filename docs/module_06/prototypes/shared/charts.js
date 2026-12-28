// Graphiques SVG/HTML sans dépendance, communs aux prototypes. Règles (méthode dataviz validée) :
// réel = série 1 (trait plein), prévision = série 2 (tirets), simulation = encre neutre (pointillés) ; fourchette
// seulement si elle existe, sinon la légende le dit ; étiquettes directes + tableau équivalent (contraste < 3:1 de la
// série 2 sur fond clair) ; réticule + infobulle à la souris ET au clavier (flèches) ; un seul axe vertical.
(function () {
  "use strict";
  const C = window.HZC, H = window.HZ;
  const NS = "http://www.w3.org/2000/svg";
  const niceMax = (v) => { if (v <= 0) return 1; const p = 10 ** Math.floor(Math.log10(v)); const n = v / p; return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * p; };

  function lineChart(host, o) {
    const past = o.past || [], fut = o.fut || [], sim = o.sim || null, unit = o.unit;
    let band = o.band || null;
    if (Array.isArray(band)) band = { lo: band.slice(0, fut.length).map((b) => b[0]), hi: band.slice(0, fut.length).map((b) => b[1]) };
    const n = past.length + Math.max(fut.length, sim ? sim.length : 0), k0 = -past.length;
    const W = Math.max(280, host.clientWidth || 640), Hh = o.height || 240;
    const m = { t: 18, r: o.compact ? 12 : 74, b: 26, l: 44 };
    const all = [...past, ...fut, ...(band ? band.hi : []), ...(sim || [])];
    const ymax = niceMax(Math.max(...all, 1) * 1.05);
    const x = (i) => m.l + (i / Math.max(1, n - 1)) * (W - m.l - m.r);
    const y = (v) => m.t + (1 - v / ymax) * (Hh - m.t - m.b);
    const path = (vals, off) => vals.map((v, i) => `${i ? "L" : "M"}${x(i + off).toFixed(1)},${y(v).toFixed(1)}`).join("");
    let svg = `<svg class="hzc-svg" viewBox="0 0 ${W} ${Hh}" width="100%" height="${Hh}" aria-hidden="true" focusable="false">`;
    for (let t = 0; t <= 4; t++) {
      const v = (ymax * t) / 4, yy = y(v);
      svg += `<line class="hzc-grid" x1="${m.l}" x2="${W - m.r}" y1="${yy}" y2="${yy}"/><text class="hzc-tick" x="${m.l - 6}" y="${yy + 4}" text-anchor="end">${C.nf(ymax < 10 ? 1 : 0).format(v)}</text>`;
    }
    const step = Math.max(1, Math.round(n / (W < 480 ? 4 : 7)));
    for (let i = 0; i < n; i += step) svg += `<text class="hzc-tick" x="${x(i)}" y="${Hh - 6}" text-anchor="middle">${C.dfmt(k0 + i)}</text>`;
    const split = past.length - 0.5;
    if (fut.length) {
      svg += `<rect class="hzc-future" x="${x(split)}" y="${m.t}" width="${W - m.r - x(split)}" height="${Hh - m.t - m.b}"/>`;
      svg += `<line class="hzc-today" x1="${x(split)}" x2="${x(split)}" y1="${m.t - 6}" y2="${Hh - m.b}"/><text class="hzc-today-l" x="${x(split) + 4}" y="${m.t - 6}">Aujourd'hui</text>`;
    }
    if (band) {
      const up = band.hi.map((v, i) => `${i ? "L" : "M"}${x(past.length + i)},${y(v)}`).join("");
      const dn = band.lo.map((v, i) => `L${x(past.length + band.lo.length - 1 - i)},${y(band.lo[band.lo.length - 1 - i])}`).join("");
      svg += `<path class="hzc-band" d="${up}${dn}Z"/>`;
    }
    if (past.length) svg += `<path class="hzc-l1" d="${path(past, 0)}"/>`;
    if (fut.length) svg += `<path class="hzc-l2" d="${path([past[past.length - 1] ?? fut[0], ...fut], past.length - 1)}"/>`;
    if (sim) svg += `<path class="hzc-sim" d="${path(sim, past.length)}"/>`;
    if (!o.compact) {
      if (past.length) svg += `<text class="hzc-end" x="${x(past.length - 1) - 4}" y="${y(past[past.length - 1]) - 8}" text-anchor="end">${o.labels?.past || "Ventes réelles"}</text>`;
      if (fut.length) svg += `<text class="hzc-end" x="${x(n - 1) + 6}" y="${y(fut[fut.length - 1]) + 4}">${o.labels?.fut || "Prévision"}</text>`;
      if (sim) svg += `<text class="hzc-end" x="${x(n - 1) + 6}" y="${y(sim[sim.length - 1]) + 4}">${o.labels?.sim || "Simulation"}</text>`;
    }
    svg += `<line class="hzc-cross" x1="0" x2="0" y1="${m.t}" y2="${Hh - m.b}" visibility="hidden"/></svg>`;
    const label = o.title || "Graphique";
    const summary = `${label}. ${past.length} jours de ventes réelles${fut.length ? `, ${fut.length} jours de prévision` : ""}${band ? ", avec fourchette" : ", sans fourchette disponible"}${sim ? ", et une simulation" : ""}. Unité : ${C.unitLabel(unit)}. Utilisez les flèches pour parcourir les jours, ou affichez le tableau.`;
    host.innerHTML = `<div class="hzc"><div class="hzc-plot" tabindex="0" role="img" aria-label="${C.esc(summary)}">${svg}<div class="hzc-tip" hidden></div></div>
      <div class="hzc-legend">${past.length ? `<span><i class="k1"></i>Ventes réelles</span>` : ""}${fut.length ? `<span><i class="k2"></i>Prévision</span>` : ""}
      ${fut.length ? (band ? `<span><i class="kb"></i>Fourchette habituelle</span>` : `<span class="hzc-none">Fourchette non disponible pour cette sélection</span>`) : ""}
      ${sim ? `<span><i class="ks"></i>Stock simulé</span>` : ""}
      <button type="button" class="hzc-tbtn" aria-expanded="false">Afficher le tableau</button></div><div class="hzc-table" hidden></div></div>`;
    const plot = host.querySelector(".hzc-plot"), tip = host.querySelector(".hzc-tip"), cross = host.querySelector(".hzc-cross");
    let cur = null;
    const show = (i) => {
      cur = Math.max(0, Math.min(n - 1, i));
      const isPast = cur < past.length, fi = cur - past.length;
      const svgEl = plot.querySelector("svg"); const sc = svgEl.getBoundingClientRect().width / W;
      cross.setAttribute("x1", x(cur)); cross.setAttribute("x2", x(cur)); cross.setAttribute("visibility", "visible");
      tip.innerHTML = `<b>${C.dfmt(k0 + cur, { weekday: "short", day: "numeric", month: "short" })}</b>`
        + (isPast ? `<div>Ventes réelles : ${C.fmt(past[cur], unit)}</div>` : `<div>Prévision : ${C.fmt(fut[fi], unit)}</div>`
        + (band ? `<div>Fourchette : ${C.fmt(band.lo[fi], unit)} – ${C.fmt(band.hi[fi], unit)}</div>` : "")
        + (sim ? `<div>Stock simulé : ${C.fmt(sim[fi], unit)}</div>` : ""));
      tip.hidden = false;
      const px = x(cur) * sc; tip.style.left = `${Math.min(px + 12, plot.clientWidth - 190)}px`; tip.style.top = "8px";
    };
    const hide = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
    plot.addEventListener("pointermove", (e) => { const r = plot.querySelector("svg").getBoundingClientRect(); const px = (e.clientX - r.left) * (W / r.width); show(Math.round(((px - m.l) / (W - m.l - m.r)) * (n - 1))); });
    plot.addEventListener("pointerleave", hide); plot.addEventListener("blur", hide);
    plot.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); show((cur ?? past.length - 1) + (e.key === "ArrowRight" ? 1 : -1)); }
      if (e.key === "Escape") hide();
    });
    const tb = host.querySelector(".hzc-tbtn"), tw = host.querySelector(".hzc-table");
    tb.addEventListener("click", () => {
      const open = tw.hidden; tw.hidden = !open; tb.setAttribute("aria-expanded", open); tb.textContent = open ? "Masquer le tableau" : "Afficher le tableau";
      if (open && !tw.innerHTML) {
        let rows = ""; for (let i = Math.max(0, past.length - 14); i < n; i++) {
          const fi = i - past.length;
          rows += `<tr><th scope="row">${C.dfmt(k0 + i, { weekday: "short", day: "numeric", month: "short" })}</th><td>${i < past.length ? C.fmt(past[i], unit) : "—"}</td><td>${fi >= 0 ? C.fmt(fut[fi], unit) : "—"}</td>${band ? `<td>${fi >= 0 ? `${C.fmt(band.lo[fi], unit)} – ${C.fmt(band.hi[fi], unit)}` : "—"}</td>` : ""}${sim ? `<td>${fi >= 0 ? C.fmt(sim[fi], unit) : "—"}</td>` : ""}</tr>`;
        }
        tw.innerHTML = `<table class="hzc-t"><caption>${C.esc(label)} (14 derniers jours et prévision)</caption><thead><tr><th scope="col">Jour</th><th scope="col">Réel</th><th scope="col">Prévision</th>${band ? '<th scope="col">Fourchette</th>' : ""}${sim ? '<th scope="col">Stock simulé</th>' : ""}</tr></thead><tbody>${rows}</tbody></table>`;
      }
    });
  }

  // Barres horizontales appariées (période passée / période à venir), une ligne = un bouton (filtre ou détail).
  function pairBars(host, o) {
    // Échelle PAR UNITÉ : une barre en kg n'est jamais comparée en longueur à une barre en pièces.
    const maxU = {}; for (const i of o.items) maxU[i.unit] = Math.max(maxU[i.unit] || 1, i.a, i.b);
    const units = Object.keys(maxU);
    host.innerHTML = `<div class="hzc-bars" role="list" aria-label="${C.esc(o.title || "")}">${o.items.map((i) => `
      <button type="button" class="hzc-bar" role="listitem" data-key="${C.esc(i.key)}" aria-label="${C.esc(`${i.label} : ${o.aLabel} ${C.fmt(i.a, i.unit)}, ${o.bLabel} ${C.fmt(i.b, i.unit)}`)}">
        <span class="hzc-bl">${C.esc(i.label)}</span>
        <span class="hzc-bt"><span class="hzc-ba" style="width:${(i.a / maxU[i.unit]) * 100}%"></span><span class="hzc-bb" style="width:${(i.b / maxU[i.unit]) * 100}%"></span></span>
        <span class="hzc-bv">${C.fmt(i.a, i.unit)}<br><span>${C.fmt(i.b, i.unit)}</span></span></button>`).join("")}</div>
      <div class="hzc-legend"><span><i class="k1"></i>${C.esc(o.aLabel)}</span><span><i class="kp"></i>${C.esc(o.bLabel)}</span>${units.length > 1 ? `<span>Longueurs comparables seulement entre produits de même unité (${units.map((u) => C.unitLabel(u)).join(", ")}).</span>` : ""}</div>`;
    if (o.onSelect) host.querySelectorAll(".hzc-bar").forEach((b) => b.addEventListener("click", () => o.onSelect(b.dataset.key)));
  }

  function spark(vals, splitAt, w = 96, h = 26) {
    const max = Math.max(...vals, 1);
    const pts = (a, off) => a.map((v, i) => `${((i + off) / (vals.length - 1)) * w},${h - 2 - (v / max) * (h - 4)}`).join(" ");
    return `<svg class="hzc-spark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true"><polyline class="s1" points="${pts(vals.slice(0, splitAt), 0)}"/><polyline class="s2" points="${pts(vals.slice(splitAt - 1), splitAt - 1)}"/></svg>`;
  }
  window.HZCharts = { lineChart, pairBars, spark };
})();

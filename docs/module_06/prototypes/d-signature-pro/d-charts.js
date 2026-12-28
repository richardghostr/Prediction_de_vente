// Graphiques du prototype D (SVG natif, sans dépendance). Historique en bleu, prévision en orange pointillé,
// période précédente en gris, simulation en vert ; la fourchette n'est tracée que si elle existe.
// Interactions : réticule et infobulle au survol et au toucher, flèches du clavier, légende cliquable.
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs = {}, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v != null) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  };
  const niceMax = (v) => {
    if (!(v > 0)) return 1;
    const p = 10 ** Math.floor(Math.log10(v)), m = v / p;
    return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
  };

  /**
   * o = { n, series: [{ id, label, cls, sw, values[n] }], band: { lo[n], hi[n] } | null, today: index,
   *       xLabel(i), xTick(i) -> texte | null, fmt(v), height, title }
   */
  function line(host, o) {
    host.innerHTML = "";
    host.classList.add("chart");
    const hidden = new Set(o.hidden || []);
    const H = o.height || 260, PADL = 44, PADR = 12, PADT = 12, PADB = 26;
    const wrap = document.createElement("div");
    wrap.style.position = "relative";
    host.appendChild(wrap);
    const tip = document.createElement("div");
    tip.className = "tip"; tip.hidden = true; tip.setAttribute("role", "status"); tip.setAttribute("aria-live", "polite");
    let svg, W, x, y, cur = null;

    const draw = () => {
      W = Math.max(280, host.clientWidth || 600);
      wrap.innerHTML = "";
      svg = el("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": o.title || "Graphique", tabindex: 0 }, wrap);
      wrap.appendChild(tip);
      const vis = o.series.filter((s) => !hidden.has(s.id));
      let max = 0;
      for (const s of vis) for (const v of s.values) if (v != null && v > max) max = v;
      if (o.band && !hidden.has("band")) for (const v of o.band.hi) if (v != null && v > max) max = v;
      const ym = niceMax(max * 1.05);
      x = (i) => PADL + (i / Math.max(1, o.n - 1)) * (W - PADL - PADR);
      y = (v) => PADT + (1 - v / ym) * (H - PADT - PADB);
      for (let k = 0; k <= 4; k++) {
        const v = (ym * k) / 4;
        el("line", { x1: PADL, x2: W - PADR, y1: y(v), y2: y(v), class: "gl" }, svg);
        el("text", { x: PADL - 6, y: y(v) + 4, "text-anchor": "end", class: "ax" }, svg).textContent = o.fmtAxis ? o.fmtAxis(v) : Math.round(v);
      }
      let lastTick = -1e9;
      for (let i = 0; i < o.n; i++) {
        const t = o.xTick?.(i);
        if (t && x(i) - lastTick > 54) {
          el("text", { x: x(i), y: H - 6, "text-anchor": "middle", class: "ax" }, svg).textContent = t;
          lastTick = x(i);
        }
      }
      if (o.band && !hidden.has("band")) {
        const pts = [], back = [];
        for (let i = 0; i < o.n; i++) {
          if (o.band.lo[i] == null || o.band.hi[i] == null) continue;
          pts.push(`${x(i)},${y(o.band.hi[i])}`); back.unshift(`${x(i)},${y(o.band.lo[i])}`);
        }
        if (pts.length > 1) el("polygon", { points: pts.concat(back).join(" "), class: "band" }, svg);
      }
      if (o.today != null) {
        el("line", { x1: x(o.today), x2: x(o.today), y1: PADT, y2: H - PADB, class: "today" }, svg);
        el("text", { x: x(o.today) + 4, y: PADT + 10, class: "ax" }, svg).textContent = "aujourd'hui";
      }
      for (const s of vis) {
        let d = "", pen = false;
        s.values.forEach((v, i) => {
          if (v == null) { pen = false; return; }
          d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`; pen = true;
        });
        if (d) el("path", { d, class: s.cls }, svg);
      }
      el("line", { x1: 0, x2: 0, y1: PADT, y2: H - PADB, class: "cross", visibility: "hidden" }, svg);
      bind();
      if (cur != null) show(cur);
    };

    const show = (i) => {
      cur = Math.max(0, Math.min(o.n - 1, i));
      const cross = svg.querySelector(".cross");
      cross.setAttribute("x1", x(cur)); cross.setAttribute("x2", x(cur)); cross.setAttribute("visibility", "visible");
      svg.querySelectorAll(".pt").forEach((p) => p.remove());
      let rows = "";
      for (const s of o.series) {
        if (hidden.has(s.id)) continue;
        const v = s.values[cur];
        if (v == null) continue;
        el("circle", { cx: x(cur), cy: y(v), r: 4, class: "pt", style: `fill:var(--${s.sw === "grey" ? "ctx" : s.sw})` }, svg);
        rows += `<div class="row"><span><i class="sw ${s.sw}"></i>${s.label}</span><b>${o.fmt(v)}</b></div>`;
      }
      if (o.band && !hidden.has("band") && o.band.lo[cur] != null) {
        rows += `<div class="row"><span><i class="sw band"></i>${o.bandLabel || "Fourchette"}</span><span>${o.fmt(o.band.lo[cur])} – ${o.fmt(o.band.hi[cur])}</span></div>`;
      }
      tip.innerHTML = `<b>${o.xLabel(cur)}</b>${rows || '<span class="muted">aucune valeur ce jour</span>'}`;
      tip.hidden = false;
      const left = x(cur) / W * wrap.clientWidth;
      tip.style.left = `${Math.min(Math.max(0, left + 12), wrap.clientWidth - 190)}px`;
      tip.style.top = "6px";
    };
    const hide = () => { cur = null; tip.hidden = true; svg.querySelector(".cross")?.setAttribute("visibility", "hidden"); svg.querySelectorAll(".pt").forEach((p) => p.remove()); };
    const idxAt = (clientX) => {
      const r = svg.getBoundingClientRect();
      const px = ((clientX - r.left) / r.width) * W;
      return Math.round(((px - PADL) / (W - PADL - PADR)) * (o.n - 1));
    };
    function bind() {
      svg.addEventListener("pointermove", (e) => show(idxAt(e.clientX)));
      svg.addEventListener("pointerdown", (e) => show(idxAt(e.clientX)));
      svg.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") hide(); });
      svg.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); show((cur ?? o.today ?? 0) + (e.key === "ArrowRight" ? 1 : -1)); }
        if (e.key === "Home") { e.preventDefault(); show(0); }
        if (e.key === "End") { e.preventDefault(); show(o.n - 1); }
        if (e.key === "Escape") hide();
      });
      svg.addEventListener("blur", hide);
    }

    // légende interactive (masquer / afficher une série)
    if (o.legend !== false) {
      const lg = document.createElement("div");
      lg.className = "legend";
      const items = o.series.map((s) => [s.id, s.label, s.sw]);
      if (o.band) items.push(["band", o.bandLabel || "Fourchette", "band"]);
      lg.innerHTML = items.map(([id, l, sw]) => `<button type="button" data-k="${id}" aria-pressed="${!hidden.has(id)}"><i class="sw ${sw}"></i>${l}</button>`).join("")
        + (o.legendNote ? `<span class="muted">${o.legendNote}</span>` : "");
      lg.addEventListener("click", (e) => {
        const b = e.target.closest("[data-k]"); if (!b) return;
        const k = b.dataset.k;
        if (hidden.has(k)) hidden.delete(k); else hidden.add(k);
        b.setAttribute("aria-pressed", String(!hidden.has(k)));
        draw();
      });
      host.appendChild(lg);
    }
    draw();
    const ro = new ResizeObserver(() => { if (Math.abs((host.clientWidth || 0) - W) > 4) draw(); });
    ro.observe(host);
    host._dispose = () => ro.disconnect();
  }

  window.HZD = { line, niceMax };
})();

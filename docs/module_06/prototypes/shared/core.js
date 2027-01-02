// Outils communs : formats français, filtres partagés, agrégats PAR UNITÉ (jamais de somme entre pièces et kg),
// simulation d'une commande, routage par ancre. Aucune dépendance.
(function () {
  "use strict";
  const H = window.HZ;
  const nf = (d = 0) => new Intl.NumberFormat("fr-FR", { maximumFractionDigits: d, minimumFractionDigits: 0 });
  const fmt = (v, unit, d) => v == null || Number.isNaN(v) ? "—"
    : `${nf(d ?? (unit === "kg" ? 1 : 0)).format(v)}${unit ? "\u202f" + unitLabel(unit, v) : ""}`;
  const unitLabel = (u, v = 2) => u === "kg" ? "kg" : u === "L" ? "L" : (Math.abs(v) >= 2 ? "pièces" : "pièce");
  const pct = (v, d = 0) => v == null ? "—" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${nf(d).format(Math.abs(v * 100))}\u202f%`;
  const dfmt = (k, opt = { day: "numeric", month: "short" }) => H.dateOf(k).toLocaleDateString("fr-FR", { timeZone: "UTC", ...opt });
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const state = { store: "", cat: "", period: 28, horizon: 14, q: "" };
  const filtered = (f = state) => H.series.filter((x) => (!f.store || x.store.id === f.store) && (!f.cat || x.product.cat === f.cat)
    && (!f.q || (x.product.name + " " + x.product.id + " " + x.store.name).toLowerCase().includes(f.q.toLowerCase())));
  const sum = (a) => a.reduce((s, v) => s + v, 0);
  // Totaux par unité : renvoie { pièce: …, kg: … } ; une interface n'additionne jamais deux unités.
  function totalsByUnit(rows, pick) {
    const out = {};
    for (const x of rows) out[x.product.unit] = (out[x.product.unit] || 0) + pick(x);
    return out;
  }
  // Série journalière agrégée (une unité) : passé (period jours) et prévision (horizon jours)
  function daily(rows, unit, period = state.period, horizon = state.horizon) {
    const r = rows.filter((x) => x.product.unit === unit);
    const past = [], fut = [], lo = [], hi = [];
    for (let i = H.HIST - period; i < H.HIST; i++) past.push(sum(r.map((x) => x.hist[i])));
    let bandOk = r.length > 0 && r.every((x) => x.band);
    for (let k = 0; k < horizon; k++) {
      fut.push(sum(r.map((x) => x.fc[k])));
      if (bandOk) { lo.push(sum(r.map((x) => x.band[k][0]))); hi.push(sum(r.map((x) => x.band[k][1]))); }
    }
    return { past, fut, band: bandOk ? { lo, hi } : null, n: r.length, unit };
  }
  // Comparaison de périodes : derniers N jours vs N jours précédents (l'année précédente n'existe pas : 182 jours)
  function compare(rows, unit, n = 28) {
    const r = rows.filter((x) => x.product.unit === unit);
    const cur = sum(r.map((x) => sum(x.hist.slice(H.HIST - n)))), prev = sum(r.map((x) => sum(x.hist.slice(H.HIST - 2 * n, H.HIST - n))));
    const next = sum(r.map((x) => sum(x.fc.slice(0, Math.min(n, H.FUT)))));
    return { cur, prev, next, delta: prev ? cur / prev - 1 : null, deltaNext: cur ? next / cur - 1 : null };
  }
  const byProduct = (rows, n = 28) => {
    const m = new Map();
    for (const x of rows) {
      const e = m.get(x.product.id) || { product: x.product, cur: 0, prev: 0, next: 0, n: 0 };
      e.cur += sum(x.hist.slice(H.HIST - n)); e.prev += sum(x.hist.slice(H.HIST - 2 * n, H.HIST - n));
      e.next += sum(x.fc.slice(0, Math.min(n, H.FUT))); e.n++; m.set(x.product.id, e);
    }
    return [...m.values()].map((e) => ({ ...e, delta: e.prev ? e.cur / e.prev - 1 : null }));
  };
  const priorities = (rows) => H.PRIORITY.map((s) => ({ situation: s, rows: rows.filter((x) => x.situation === s) }));
  // Simulation : stock projeté jour par jour si l'on commande `qty` aujourd'hui (réception au délai déclaré).
  function simulate(x, qty) {
    if (x.onHand == null) return null;
    let s = x.onHand; const out = []; let firstOut = null;
    for (let k = 0; k < H.FUT; k++) {
      if (k === x.lead) s += qty + x.transit;
      s -= x.fc[k]; if (s < 0 && firstOut == null) firstOut = k; out.push(Math.max(0, s));
    }
    return { stock: out, firstOut };
  }
  const LEVEL = {
    A: { label: "Proposition calculée", help: "Calcul possible avec vos données. À vérifier avant toute commande : ce n'est pas une validation commerciale." },
    B: { label: "Simulation sous hypothèses", help: "La quantité dépend d'hypothèses. Confirmez ou corrigez vous-même." },
    C: { label: "Décision humaine", help: "Horizon ne peut pas proposer de quantité. Complétez l'information manquante ou décidez." },
  };
  function router(routes, fallback) {
    const go = () => {
      const [name, arg] = location.hash.replace(/^#\/?/, "").split("/");
      (routes[name] || routes[fallback])(decodeURIComponent(arg || ""));
    };
    addEventListener("hashchange", go); return go;
  }
  function themeToggle(btn) {
    const root = document.documentElement;
    const set = (t) => { root.dataset.theme = t; try { localStorage.setItem("hz-proto-theme", t); } catch { /* local */ } if (btn) btn.setAttribute("aria-pressed", t === "dark"); };
    let t = "light"; try { t = localStorage.getItem("hz-proto-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"); } catch { /* local */ }
    set(t); btn?.addEventListener("click", () => set(root.dataset.theme === "dark" ? "light" : "dark"));
  }
  function exportCsv(name, head, rows) {
    const cell = (v) => { const s = String(v ?? ""); const safe = /^[=+\-@]/.test(s) ? "'" + s : s; return /[;"\n]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe; };
    const csv = "\ufeff" + [head, ...rows].map((r) => r.map(cell).join(";")).join("\r\n");
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  window.HZC = { nf, fmt, pct, dfmt, esc, unitLabel, state, filtered, totalsByUnit, daily, compare, byProduct, priorities, simulate, LEVEL, router, themeToggle, exportCsv, sum };
})();

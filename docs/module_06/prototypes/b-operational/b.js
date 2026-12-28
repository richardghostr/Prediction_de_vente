// Direction B — Operational Intelligence. Un poste de travail : la file des décisions à gauche, le détail à droite,
// tout au clavier (j / k, Entrée, /, g puis f v p s). Tableaux denses, filtres enregistrés.
(function () {
  "use strict";
  const H = window.HZ, C = window.HZC, G = window.HZCharts, S = C.state;
  const $ = (s, r = document) => r.querySelector(s);
  const main = $("#main");
  C.themeToggle($("#theme"));
  const CRIT = new Set(["Rupture actuelle", "Rupture avant réception"]);
  const sitClass = (s) => CRIT.has(s) ? "crit" : s === "Relevé de stock manquant" || s === "À commander bientôt" ? "warn" : "";
  let qFilter = "todo", sel = null, sortKey = "cur", sortDir = -1;
  // Vues enregistrées : combinaisons de filtres nommées (démonstration, mémorisées dans le navigateur)
  const SAVED = [{ n: "Tout le réseau", f: { store: "", cat: "" } }, { n: "Crèmerie, Nord", f: { store: "N", cat: "Crèmerie" } }, { n: "Frais au poids", f: { store: "", cat: "Fruits et légumes" } }];

  function ctx() {
    const opt = (v, l, cur) => `<option value="${v}"${v === cur ? " selected" : ""}>${C.esc(l)}</option>`;
    $("#ctx").innerHTML = `<select id="f-store" aria-label="Magasin">${opt("", "Tous les magasins", S.store)}${H.STORES.map((s) => opt(s.id, s.name, S.store)).join("")}</select>
      <select id="f-cat" aria-label="Rayon">${opt("", "Tous les rayons", S.cat)}${H.CATS.map((c) => opt(c, c, S.cat)).join("")}</select>`;
    $("#f-store").onchange = (e) => { S.store = e.target.value; go(); };
    $("#f-cat").onchange = (e) => { S.cat = e.target.value; go(); };
  }
  const q = $("#q");
  q.value = S.q; q.oninput = () => { S.q = q.value; go(); };

  // ---------- File de travail ----------
  const GROUPS = { todo: ["Rupture actuelle", "Rupture avant réception", "À commander bientôt"], miss: ["Relevé de stock manquant"], high: ["Stock élevé"], all: H.PRIORITY };
  const queueRows = () => { const rows = C.filtered(); const order = (x) => H.PRIORITY.indexOf(x.situation); return rows.filter((x) => GROUPS[qFilter].includes(x.situation)).sort((a, b) => order(a) - order(b) || (a.cover ?? -1) - (b.cover ?? -1)); };

  function work(key) {
    ctx();
    const rows = C.filtered(), list = queueRows();
    const count = (g) => rows.filter((x) => GROUPS[g].includes(x.situation)).length;
    if (key) sel = key; if (!list.some((x) => x.key === sel)) sel = key || list[0]?.key || null;
    main.innerHTML = `<div class="panes${key ? " detail-open" : ""}">
      <section class="queue" aria-label="File de travail">
        <div class="qtabs" role="group" aria-label="Filtrer la file">${[["todo", "À traiter"], ["miss", "Stock inconnu"], ["high", "Stock élevé"], ["all", "Tout"]].map(([k, l]) => `<button type="button" data-g="${k}" aria-pressed="${qFilter === k}">${l}<b>${count(k)}</b></button>`).join("")}</div>
        <ul class="qlist" id="ql" role="listbox" aria-label="Produits à traiter" tabindex="0">${list.map((x) => `
          <li role="option" id="o-${C.esc(x.key.replace("|", "-"))}" data-k="${C.esc(x.key)}" aria-selected="${x.key === sel}"><span class="bar ${sitClass(x.situation)}"></span>
            <span><div class="t">${C.esc(x.product.name)}</div><div class="s"><span class="sit ${sitClass(x.situation)}">${C.esc(x.situation)}</span> · ${C.esc(x.store.name.replace("Magasin ", ""))}</div></span>
            <span class="r">${x.onHand == null ? "stock ?" : `${x.cover} j / délai ${x.lead} j`}<br><span class="lvl ${x.level}">${x.level === "A" ? C.fmt(x.qty, x.product.unit) : x.level === "B" ? "hypothèses" : "à décider"}</span></span></li>`).join("") || `<li class="s" style="padding:12px">Rien à traiter avec ces filtres.</li>`}</ul>
        <div class="qfoot"><span><kbd>j</kbd> <kbd>k</kbd> parcourir</span><span><kbd>Entrée</kbd> ouvrir</span><span><kbd>/</kbd> rechercher</span></div>
      </section>
      <section class="pane" id="pane" aria-label="Détail" aria-live="polite"></section></div>`;
    document.querySelectorAll("[data-g]").forEach((b) => b.onclick = () => { qFilter = b.dataset.g; sel = null; go(); });
    document.querySelectorAll("#ql li[data-k]").forEach((li) => li.onclick = () => select(li.dataset.k, true));
    const ql = $("#ql"); if (sel) ql.setAttribute("aria-activedescendant", "o-" + sel.replace("|", "-"));
    detail(sel);
  }
  function select(key, open) {
    sel = key;
    document.querySelectorAll("#ql li[data-k]").forEach((li) => li.setAttribute("aria-selected", li.dataset.k === key));
    const li = document.querySelector(`#ql li[data-k="${CSS.escape(key)}"]`); li?.scrollIntoView({ block: "nearest" });
    $("#ql")?.setAttribute("aria-activedescendant", "o-" + key.replace("|", "-"));
    if (open && matchMedia("(max-width: 860px)").matches) { location.hash = `#produit/${encodeURIComponent(key)}`; return; }
    detail(key);
  }

  function detail(key) {
    const pane = $("#pane"); if (!pane) return;
    const x = H.series.find((s) => s.key === key);
    if (!x) { pane.innerHTML = `<p class="sub">Sélectionnez un produit dans la file.</p>`; return; }
    const u = x.product.unit, L = C.LEVEL[x.level];
    pane.innerHTML = `<a class="btn back" href="#file">‹ Retour à la file</a>
      <h1>${C.esc(x.product.name)} <span class="sub" style="font-weight:400">· ${C.esc(x.store.name)} · ${C.esc(x.product.cat)}</span></h1>
      <p class="sub"><span class="sit ${sitClass(x.situation)}">${C.esc(x.situation)}</span> — ${C.esc(x.reason)}</p>
      <div class="kv"><div><span>En stock</span><b>${C.fmt(x.onHand, u)}</b></div><div><span>En commande</span><b>${C.fmt(x.transit, u)}</b></div>
        <div><span>Couverture</span><b>${x.cover == null ? "—" : x.cover + " j"}</b></div><div><span>Délai déclaré</span><b>${x.lead} j</b></div>
        <div><span>Prévu sur 7 j</span><b>${C.fmt(C.sum(x.fc.slice(0, 7)), u)}</b></div><div><span>Écart habituel</span><b>${x.intermittent ? "irrégulier" : "± " + C.nf().format(x.wape * 100) + " %"}</b></div></div>
      <div class="grid2">
        <div class="box"><div class="box-h"><h2>Ventes (8 sem.) et prévision (4 sem.)</h2><p>${x.band ? "Fourchette : écart habituel" : "Fourchette non mesurable (ventes irrégulières)"}</p></div><div id="dc"></div></div>
        <div class="box decide"><div class="box-h"><h2>${C.esc(L.label)}</h2><span class="lvl ${x.level}">Niveau ${x.level}</span></div>
          ${x.level === "A" ? `<div class="q">${C.fmt(x.qty, u)}</div><p class="note">Couvre le délai et 7 jours ; multiple du conditionnement (${x.product.pack || 1}).</p>`
          : x.level === "B" ? `<p class="note">Quantité indicative sous hypothèses : <b>${C.fmt(x.qty, u)}</b>. À confirmer.</p>` : `<p class="note">Aucune quantité proposée : ${C.esc(x.reason)}</p>`}
          <p class="note">${C.esc(L.help)}</p>
          ${x.onHand != null ? `<div class="sim"><label for="sq">Simuler une commande de</label><input id="sq" type="number" min="0" step="${x.product.pack || 1}" value="${x.qty ?? 0}"><span>${C.unitLabel(u)}</span></div><p class="note" id="so"></p><div id="sc"></div>` : ""}
          <p class="note"><b>Horizon ne passe aucune commande.</b> Déclarer la décision : hors périmètre du prototype.</p></div>
      </div>`;
    G.lineChart($("#dc"), { past: x.hist.slice(-56), fut: x.fc, band: x.band, unit: u, height: 220, compact: true, title: `Ventes et prévision de ${x.product.name}` });
    if (x.onHand != null) {
      const upd = () => { const r = C.simulate(x, Math.max(0, +$("#sq").value || 0));
        $("#so").textContent = r.firstOut == null ? "Stock simulé positif sur 4 semaines." : `Stock simulé épuisé vers le ${C.dfmt(r.firstOut, { day: "numeric", month: "long" })}.`;
        G.lineChart($("#sc"), { past: [], fut: [], sim: r.stock, unit: u, height: 130, compact: true, title: "Stock simulé", labels: { sim: "Stock simulé" } }); };
      $("#sq").oninput = upd; upd();
    }
  }

  // ---------- Ventes : tableau dense trié, vues enregistrées ----------
  function sales(pid) {
    ctx();
    const items = C.byProduct(C.filtered(), S.period).map((e) => ({ ...e, name: e.product.name, cat: e.product.cat }));
    items.sort((a, b) => sortDir * ((a[sortKey] ?? -1e9) > (b[sortKey] ?? -1e9) ? 1 : -1));
    const sel2 = pid && items.find((e) => e.product.id === pid);
    main.innerHTML = `<div class="page">
      <div class="views"><span>Vues enregistrées</span>${SAVED.map((v, i) => `<button class="chip" type="button" data-v="${i}" aria-pressed="${S.store === v.f.store && S.cat === v.f.cat}">${C.esc(v.n)}</button>`).join("")}
        <span style="margin-left:12px">Période</span>${[28, 56, 84].map((p) => `<button class="chip" type="button" data-p="${p}" aria-pressed="${S.period === p}">${p / 7} sem.</button>`).join("")}
        <button class="btn" id="exp" type="button" style="margin-left:auto">Exporter (CSV)</button></div>
      ${sel2 ? `<div class="box"><div class="box-h"><h2>${C.esc(sel2.product.name)}</h2><a class="btn" href="#ventes">Fermer</a></div><div id="pc"></div></div>` : ""}
      <div class="tablewrap"><table class="dense"><caption class="sub" style="text-align:left;padding:6px 8px">Ventes par produit, ${S.period / 7} semaines contre les ${S.period / 7} précédentes. Cliquer un en-tête pour trier.</caption>
      <thead><tr>${[["name", "Produit"], ["cat", "Rayon"], ["cur", "Période", 1], ["prev", "Précédente", 1], ["delta", "Variation", 1], ["next", "Prévu 4 sem.", 1]].map(([k, l, r]) => `<th scope="col" class="${r ? "r" : ""}" data-s="${k}" aria-sort="${sortKey === k ? (sortDir > 0 ? "ascending" : "descending") : "none"}">${l}${sortKey === k ? (sortDir > 0 ? " ▲" : " ▼") : ""}</th>`).join("")}</tr></thead>
      <tbody>${items.map((e) => `<tr class="click" data-p="${C.esc(e.product.id)}" tabindex="0"><td>${C.esc(e.product.name)}</td><td>${C.esc(e.product.cat)}</td><td class="r">${C.fmt(e.cur, e.product.unit)}</td><td class="r">${C.fmt(e.prev, e.product.unit)}</td><td class="r ${e.delta >= 0 ? "up" : "down"}">${C.pct(e.delta, 1)}</td><td class="r">${C.fmt(e.next, e.product.unit)}</td></tr>`).join("")}</tbody></table></div></div>`;
    document.querySelectorAll("th[data-s]").forEach((th) => th.onclick = () => { const k = th.dataset.s; if (sortKey === k) sortDir = -sortDir; else { sortKey = k; sortDir = -1; } go(); });
    document.querySelectorAll("tr[data-p]").forEach((tr) => { tr.onclick = () => { location.hash = `#ventes/${encodeURIComponent(tr.dataset.p)}`; }; tr.onkeydown = (ev) => { if (ev.key === "Enter") tr.click(); }; });
    document.querySelectorAll("[data-v]").forEach((b) => b.onclick = () => { Object.assign(S, SAVED[+b.dataset.v].f); go(); });
    document.querySelectorAll("button[data-p]").forEach((b) => b.onclick = () => { S.period = +b.dataset.p; go(); });
    $("#exp").onclick = () => C.exportCsv("horizon-ventes.csv", ["Produit", "Rayon", "Unité", "Période", "Précédente", "Variation"], items.map((e) => [e.product.name, e.product.cat, e.product.unit, C.nf(1).format(e.cur), C.nf(1).format(e.prev), C.pct(e.delta, 1)]));
    if (sel2) { const d = C.daily(C.filtered().filter((x) => x.product.id === pid), sel2.product.unit, S.period, 14); G.lineChart($("#pc"), { past: d.past, fut: d.fut, band: d.band, unit: sel2.product.unit, height: 200, compact: true, title: `Ventes de ${sel2.product.name}` }); }
  }

  // ---------- Prévisions : petits multiples par rayon (une unité par graphique) ----------
  function forecasts() {
    ctx();
    const rows = C.filtered();
    const cells = []; for (const c of H.CATS) for (const u of ["pièce", "kg"]) { const r = rows.filter((x) => x.product.cat === c && x.product.unit === u); if (r.length) cells.push({ c, u, r }); }
    main.innerHTML = `<div class="page"><h1 style="font-size:17px;margin:0 0 2px">Prévisions par rayon, 14 jours</h1>
      <p class="sub">Un graphique par rayon et par unité : les pièces et les kilogrammes ne sont jamais additionnés. Prévision des ventes enregistrées, pas de la demande.</p>
      <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px">${cells.map((k, i) => `<div class="box"><div class="box-h"><h2>${C.esc(k.c)} <span class="sub" style="font-weight:400">· ${k.u === "kg" ? "kilogrammes" : "pièces"} · ${k.r.length} séries</span></h2><p>${C.fmt(C.sum(C.daily(k.r, k.u, 1, 14).fut), k.u)} prévus</p></div><div id="m${i}"></div></div>`).join("")}</div></div>`;
    cells.forEach((k, i) => { const d = C.daily(k.r, k.u, 28, 14); G.lineChart($("#m" + i), { past: d.past, fut: d.fut, band: d.band, unit: k.u, height: 150, compact: true, title: `${k.c}, ${k.u}` }); });
  }

  // ---------- Stocks : matrice situation × magasin ----------
  function stocks() {
    ctx();
    const rows = C.filtered();
    main.innerHTML = `<div class="page"><h1 style="font-size:17px;margin:0 0 2px">Situation des stocks par magasin</h1>
      <p class="sub">Nombre de produits par situation. Cliquer une case ouvre la file filtrée. Une situation inconnue n'est jamais comptée comme couverte.</p>
      <div class="tablewrap" style="max-height:none"><table class="dense"><thead><tr><th scope="col">Situation</th>${H.STORES.map((s) => `<th scope="col" class="r">${C.esc(s.name)}</th>`).join("")}<th scope="col" class="r">Total</th></tr></thead><tbody>
      ${H.PRIORITY.map((p) => `<tr><th scope="row" style="position:static;cursor:default"><span class="sit ${sitClass(p)}">${C.esc(p)}</span></th>${H.STORES.map((s) => { const n = rows.filter((x) => x.situation === p && x.store.id === s.id).length; return `<td class="r">${n ? `<button class="btn" type="button" data-sit="${C.esc(p)}" data-st="${s.id}" aria-label="${n} produits, ${C.esc(p)}, ${C.esc(s.name)}">${n}</button>` : "—"}</td>`; }).join("")}<td class="r"><b>${rows.filter((x) => x.situation === p).length}</b></td></tr>`).join("")}
      </tbody></table></div>
      <p class="note">Niveaux : ${Object.entries(C.LEVEL).map(([k, v]) => `<span class="lvl ${k}">${k}</span> ${C.esc(v.label)}`).join(" · ")}.</p></div>`;
    document.querySelectorAll("[data-sit]").forEach((b) => b.onclick = () => { S.store = b.dataset.st; const s = b.dataset.sit; qFilter = Object.keys(GROUPS).find((g) => g !== "all" && GROUPS[g].includes(s)) || "all"; location.hash = "#file"; });
  }

  const routes = { file: (k) => work(k || null), ventes: sales, previsions: forecasts, stocks, produit: (k) => work(k) };
  const go = C.router(routes, "file");
  function mark() {
    const r = location.hash.replace(/^#\/?/, "").split("/")[0] || "file";
    const top = r === "produit" ? "file" : r;
    document.querySelectorAll(".rail [data-r]").forEach((a) => { if (a.dataset.r === top) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  }
  addEventListener("hashchange", mark);
  // Clavier : j/k dans la file, Entrée pour ouvrir, / pour chercher, g puis lettre pour changer de vue
  let gPending = false;
  addEventListener("keydown", (e) => {
    const typing = /INPUT|SELECT|TEXTAREA/.test(document.activeElement?.tagName || "");
    if (e.key === "/" && !typing) { e.preventDefault(); q.focus(); return; }
    if (e.key === "Escape" && typing) { document.activeElement.blur(); return; }
    if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
    if (gPending) { gPending = false; const m = { f: "file", v: "ventes", p: "previsions", s: "stocks" }[e.key]; if (m) location.hash = "#" + m; return; }
    if (e.key === "g") { gPending = true; setTimeout(() => { gPending = false; }, 900); return; }
    const items = [...document.querySelectorAll("#ql li[data-k]")]; if (!items.length) return;
    const i = items.findIndex((li) => li.dataset.k === sel);
    if (e.key === "j" || e.key === "ArrowDown") { e.preventDefault(); select(items[Math.min(items.length - 1, i + 1)].dataset.k); }
    if (e.key === "k" || e.key === "ArrowUp") { e.preventDefault(); select(items[Math.max(0, i - 1)].dataset.k); }
    if (e.key === "Enter" && document.activeElement?.id === "ql" && sel) select(sel, true);
  });
  mark(); go();
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(go, 200); });
})();

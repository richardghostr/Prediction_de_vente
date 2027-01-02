// Direction A — Executive Intelligence. Une page = une question de direction, une phrase-titre qui y répond.
(function () {
  "use strict";
  const H = window.HZ, C = window.HZC, G = window.HZCharts, S = C.state;
  const $ = (s, r = document) => r.querySelector(s);
  const main = $("#main");
  C.themeToggle($("#theme"));
  const CRIT = new Set(["Rupture actuelle", "Rupture avant réception"]);
  const sitClass = (s) => CRIT.has(s) ? "crit" : s === "Relevé de stock manquant" || s === "À commander bientôt" ? "warn" : "";
  const plural = (n, a, b) => `${n} ${n > 1 ? b : a}`;

  function filters(showPeriod = true) {
    const opt = (v, l, cur) => `<option value="${v}"${v === cur ? " selected" : ""}>${C.esc(l)}</option>`;
    $("#filters").innerHTML = `
      <label>Magasin <select id="f-store">${opt("", "Tous les magasins", S.store)}${H.STORES.map((s) => opt(s.id, s.name, S.store)).join("")}</select></label>
      <label>Rayon <select id="f-cat">${opt("", "Tous les rayons", S.cat)}${H.CATS.map((c) => opt(c, c, S.cat)).join("")}</select></label>
      ${showPeriod ? `<span class="seg" role="group" aria-label="Période comparée">${[28, 56, 84].map((p) => `<button type="button" data-p="${p}" aria-pressed="${S.period === p}">${p / 7} semaines</button>`).join("")}</span>` : ""}`;
    $("#f-store").onchange = (e) => { S.store = e.target.value; render(); };
    $("#f-cat").onchange = (e) => { S.cat = e.target.value; render(); };
    document.querySelectorAll("[data-p]").forEach((b) => b.onclick = () => { S.period = +b.dataset.p; render(); });
  }
  const scope = () => [S.store ? H.STORES.find((s) => s.id === S.store).name : "tous vos magasins", S.cat ? S.cat.toLowerCase() : null].filter(Boolean).join(", rayon ");

  function home() {
    filters();
    const rows = C.filtered();
    const pri = C.priorities(rows), out = pri[0].rows.length, soon = pri[1].rows.length, miss = pri[2].rows.length;
    const cmp = C.compare(rows, "pièce", S.period), cmpKg = C.compare(rows, "kg", S.period);
    const w = rows.filter((x) => x.wape != null && x.product.unit === "pièce");
    const err = w.length ? C.sum(w.map((x) => x.wape * C.sum(x.hist.slice(-56)))) / C.sum(w.map((x) => C.sum(x.hist.slice(-56)))) : null;
    main.innerHTML = `
      <h1>${out || soon ? `Cette semaine, ${plural(out, "produit est", "produits sont")} en rupture et ${plural(soon, "risque", "risquent")} de l'être avant la prochaine livraison.` : "Cette semaine, aucun produit n'est en rupture ni menacé avant sa livraison."}</h1>
      <p class="lede">Situation au ${C.dfmt(0, { weekday: "long", day: "numeric", month: "long" })} pour ${C.esc(scope())}. ${miss ? `${plural(miss, "produit n'a", "produits n'ont")} pas de relevé de stock récent : leur situation est inconnue.` : ""}</p>
      <div class="facts">
        <div class="fact"><div class="k">Ventes des ${S.period / 7} dernières semaines</div><div class="v">${C.nf().format(cmp.cur)} <small>pièces</small></div>
          <div class="d"><span class="${cmp.delta >= 0 ? "up" : "down"}">${C.pct(cmp.delta, 1)}</span> par rapport aux ${S.period / 7} semaines précédentes${cmpKg.cur ? `, et ${C.fmt(cmpKg.cur, "kg")} au poids` : ""}</div></div>
        <div class="fact"><div class="k">Prévues sur les 2 prochaines semaines</div><div class="v">${C.nf().format(C.sum(C.daily(rows, "pièce", 1, 14).fut))} <small>pièces</small></div>
          <div class="d">Les produits vendus au poids sont prévus à part (${C.fmt(C.sum(C.daily(rows, "kg", 1, 14).fut), "kg")}).</div></div>
        <div class="fact"><div class="k">Écart habituel des prévisions</div><div class="v">± ${err == null ? "—" : C.nf().format(err * 100)} <small>%</small></div>
          <div class="d">Mesuré par jour sur 8 semaines passées. Une indication de fiabilité, pas une garantie.</div></div>
      </div>
      <section class="section"><div class="section-h"><h2>Ventes et prévision, en pièces</h2><p>Les ventes au poids ont leur propre courbe dans « Prévisions ».</p></div><div id="hero"></div></section>
      <div class="cols">
        <section class="section"><div class="section-h"><h2>Ce qui a changé</h2><p>Plus fortes variations sur ${S.period / 7} semaines</p></div>
          <ul class="list">${C.byProduct(rows, S.period).filter((e) => e.prev > 20).sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta)).slice(0, 5).map((e) => `
            <li><a href="#ventes/${encodeURIComponent(e.product.id)}"><span class="t">${C.esc(e.product.name)}</span><span class="s">${C.esc(e.product.cat)}, ${C.fmt(e.cur, e.product.unit)} vendus</span><span class="n ${e.delta >= 0 ? "up" : "down"}">${C.pct(e.delta)}</span></a></li>`).join("")}</ul></section>
        <section class="section"><div class="section-h"><h2>Décisions qui vous attendent</h2><a class="btn" href="#stocks">Toutes les priorités</a></div>
          <ul class="list">${[...pri[0].rows, ...pri[1].rows, ...pri[2].rows].slice(0, 6).map((x) => `
            <li><a href="#produit/${encodeURIComponent(x.key)}"><span class="t">${C.esc(x.product.name)}</span><span class="s"><span class="sit ${sitClass(x.situation)}">${C.esc(x.situation)}</span>, ${C.esc(x.store.name)}</span><span class="n"><span class="lvl ${x.level}">${C.LEVEL[x.level].label}</span></span></a></li>`).join("")}</ul></section>
      </div>`;
    const d = C.daily(rows, "pièce", S.period, 14);
    G.lineChart($("#hero"), { past: d.past, fut: d.fut, band: d.band, unit: "pièce", height: 280, title: "Ventes et prévision en pièces" });
  }

  function sales(pid) {
    filters();
    const rows = C.filtered().filter((x) => !pid || x.product.id === pid);
    const items = C.byProduct(C.filtered(), S.period).sort((a, b) => b.cur - a.cur);
    const sel = pid ? items.find((e) => e.product.id === pid) : null;
    main.innerHTML = `
      ${pid ? `<div class="crumb"><a href="#ventes">Ventes</a> › ${C.esc(sel?.product.name || pid)}</div>` : ""}
      <h1>${sel ? `${C.esc(sel.product.name)} : ${C.pct(sel.delta)} sur ${S.period / 7} semaines.` : `Vos ventes des ${S.period / 7} dernières semaines, produit par produit.`}</h1>
      <p class="lede">Comparaison avec les ${S.period / 7} semaines précédentes pour ${C.esc(scope())}. Les quantités ne sont jamais additionnées entre unités différentes. La comparaison avec l'an dernier demande un an d'historique (non disponible ici).</p>
      ${sel ? `<section class="section"><div id="pc"></div></section>` : ""}
      <section class="section"><div class="section-h"><h2>${sel ? "Les autres produits" : "Par produit"}</h2><button class="btn" id="exp" type="button">Exporter cette sélection (CSV)</button></div><div id="bars"></div></section>
      <section class="section"><h2>Par rayon</h2><table class="data"><thead><tr><th scope="col">Rayon</th><th class="r" scope="col">Pièces</th><th class="r" scope="col">Kilogrammes</th><th class="r" scope="col">Variation (pièces)</th></tr></thead><tbody>
        ${H.CATS.filter((c) => !S.cat || c === S.cat).map((c) => { const r = C.filtered({ ...S, cat: c }); const p = C.compare(r, "pièce", S.period), k = C.compare(r, "kg", S.period); return `<tr data-cat="${C.esc(c)}"><td>${C.esc(c)}</td><td class="r">${p.cur ? C.nf().format(p.cur) : "—"}</td><td class="r">${k.cur ? C.fmt(k.cur, null, 1) : "—"}</td><td class="r">${C.pct(p.delta, 1)}</td></tr>`; }).join("")}</tbody></table></section>`;
    if (sel) { const d = C.daily(rows, sel.product.unit, S.period, 14); G.lineChart($("#pc"), { past: d.past, fut: d.fut, band: d.band, unit: sel.product.unit, title: `Ventes de ${sel.product.name}` }); }
    G.pairBars($("#bars"), { title: "Ventes par produit", aLabel: `${S.period / 7} dernières semaines`, bLabel: `${S.period / 7} semaines précédentes`,
      items: items.slice(0, 12).map((e) => ({ key: e.product.id, label: e.product.name, a: e.cur, b: e.prev, unit: e.product.unit })), onSelect: (k) => { location.hash = `#ventes/${encodeURIComponent(k)}`; } });
    document.querySelectorAll("tr[data-cat]").forEach((tr) => tr.onclick = () => { S.cat = tr.dataset.cat; render(); });
    $("#exp").onclick = () => C.exportCsv("horizon-ventes-selection.csv", ["Produit", "Rayon", "Unité", "Période", "Période précédente", "Variation"],
      items.map((e) => [e.product.name, e.product.cat, e.product.unit, C.nf(1).format(e.cur), C.nf(1).format(e.prev), C.pct(e.delta, 1)]));
  }

  function forecasts() {
    filters(false);
    const rows = C.filtered();
    main.innerHTML = `<h1>Ce que nous attendons pour les deux prochaines semaines.</h1>
      <p class="lede">Prévision des ventes enregistrées (pas de la demande : un jour de rupture, la vente est plus basse que l'envie d'acheter). La fourchette indique l'écart habituellement observé ; elle n'apparaît que lorsqu'elle a pu être mesurée.</p>
      <section class="section"><div class="section-h"><h2>En pièces</h2></div><div id="fp"></div></section>
      <section class="section"><div class="section-h"><h2>Au poids</h2></div><div id="fk"></div></section>
      <section class="section"><div class="section-h"><h2>Par produit</h2><input type="search" id="q" placeholder="Rechercher un produit" aria-label="Rechercher un produit" value="${C.esc(S.q)}"></div>
      <table class="data"><thead><tr><th scope="col">Produit</th><th scope="col" class="hide-s">Magasin</th><th scope="col">8 semaines et prévision</th><th class="r" scope="col">Prévu, 14 jours</th><th class="r hide-s" scope="col">Écart habituel</th></tr></thead><tbody id="tb"></tbody></table></section>`;
    const dp = C.daily(rows, "pièce", 56, 14), dk = C.daily(rows, "kg", 56, 14);
    G.lineChart($("#fp"), { past: dp.past, fut: dp.fut, band: dp.band, unit: "pièce", title: "Prévision en pièces" });
    G.lineChart($("#fk"), { past: dk.past, fut: dk.fut, band: dk.band, unit: "kg", title: "Prévision au poids", height: 200 });
    const fill = () => {
      $("#tb").innerHTML = C.filtered().slice(0, 40).map((x) => `<tr data-k="${C.esc(x.key)}" tabindex="0"><td>${C.esc(x.product.name)}</td><td class="hide-s">${C.esc(x.store.name)}</td><td>${G.spark([...x.hist.slice(-56), ...x.fc.slice(0, 14)], 56)}</td><td class="r">${C.fmt(C.sum(x.fc.slice(0, 14)), x.product.unit)}</td><td class="r hide-s">${x.intermittent ? "ventes irrégulières" : "± " + C.nf().format(x.wape * 100) + " %"}</td></tr>`).join("");
      document.querySelectorAll("#tb tr").forEach((tr) => { tr.onclick = () => { location.hash = `#produit/${encodeURIComponent(tr.dataset.k)}`; }; tr.onkeydown = (e) => { if (e.key === "Enter") tr.click(); }; });
    };
    fill(); $("#q").oninput = (e) => { S.q = e.target.value; fill(); };
  }

  function stocks() {
    filters(false);
    const pri = C.priorities(C.filtered());
    const n = (i) => pri[i].rows.length;
    main.innerHTML = `<h1>${n(0) + n(1) ? `${plural(n(0) + n(1), "produit demande", "produits demandent")} une décision avant la prochaine livraison.` : "Aucune rupture n'est attendue avant les prochaines livraisons."}</h1>
      <p class="lede">Horizon ne passe aucune commande. Une quantité n'est proposée que si le calcul est possible (niveau « proposition calculée ») ; elle reste à vérifier par vous.</p>
      ${pri.filter((g) => g.rows.length && g.situation !== "Couvert").map((g) => `<section class="section"><div class="section-h"><h2>${C.esc(g.situation)}</h2><p>${plural(g.rows.length, "produit", "produits")}</p></div>
        <ul class="list">${g.rows.map((x) => `<li><a href="#produit/${encodeURIComponent(x.key)}"><span class="t">${C.esc(x.product.name)}</span>
        <span class="s">${C.esc(x.store.name)}, ${x.onHand == null ? "stock inconnu" : `${C.fmt(x.onHand, x.product.unit)} en stock, couverture ${x.cover} j, livraison sous ${x.lead} j`}</span>
        <span class="n"><span class="lvl ${x.level}">${C.LEVEL[x.level].label}</span>${x.level === "A" ? `<br><b>${C.fmt(x.qty, x.product.unit)}</b>` : ""}</span></a></li>`).join("")}</ul></section>`).join("")}
      <p class="note">${plural(n(5), "produit est couvert", "produits sont couverts")} jusqu'à la livraison suivante et n'apparai${n(5) > 1 ? "ssent" : "t"} pas ici.</p>`;
  }

  function product(key) {
    filters(false); $("#filters").innerHTML = "";
    const x = H.series.find((s) => s.key === key);
    if (!x) { main.innerHTML = `<h1>Produit introuvable.</h1><p><a href="#stocks">Revenir aux priorités</a></p>`; return; }
    const u = x.product.unit, L = C.LEVEL[x.level];
    main.innerHTML = `<div class="crumb"><a href="#stocks">Stocks</a> › ${C.esc(x.product.name)}, ${C.esc(x.store.name)}</div>
      <h1>${C.esc(x.product.name)}</h1>
      <p class="lede"><span class="sit ${sitClass(x.situation)}">${C.esc(x.situation)}</span>. ${x.onHand == null ? "Aucun relevé de stock récent." : `${C.fmt(x.onHand, u)} en stock, ${x.transit ? C.fmt(x.transit, u) + " en commande, " : ""}livraison sous ${x.lead} jours.`}</p>
      <div class="detail"><div>
        <section class="section"><div class="section-h"><h2>Ventes et prévision</h2></div><div id="dc"></div></section>
        ${x.onHand != null ? `<section class="section"><div class="section-h"><h2>Et si je commandais…</h2><p>Simulation sous vos hypothèses, rien n'est enregistré.</p></div>
          <label class="sim">Quantité commandée aujourd'hui : <b id="sv"></b><input type="range" id="sq" min="0" max="${Math.max(10, Math.round((x.qty || C.sum(x.fc.slice(0, 14))) * 2))}" step="${x.product.pack || 1}" value="${x.qty ?? 0}"></label>
          <p class="note" id="so"></p><div id="sc"></div></section>` : ""}
      </div>
      <aside class="aside" aria-label="Décision">
        <h3>${C.esc(L.label)}</h3><p class="note">${C.esc(L.help)}</p>
        ${x.level === "A" ? `<div class="qty">${C.fmt(x.qty, u)}</div><p class="note">Quantité calculée pour couvrir le délai de livraison et une semaine, conditionnement de ${x.product.pack || 1} compris.</p>`
        : x.level === "B" ? `<p class="note">Quantité indicative sous hypothèses : ${C.fmt(x.qty, u)}. À confirmer par vous.</p>` : `<p class="note">Aucune quantité proposée.</p>`}
        <h3>Pourquoi</h3><p class="note">${C.esc(x.reason)}</p>
        <h3>Fiabilité de la prévision</h3><p class="note">${x.intermittent ? "Ventes irrégulières : le total de la semaine est plus fiable que le jour exact." : `Écart habituel : ± ${C.nf().format(x.wape * 100)} % par jour.`}</p>
        <p class="note"><b>Horizon ne passe aucune commande.</b> Votre décision et la commande réelle se déclarent dans « Suivi des décisions » (hors périmètre du prototype).</p>
      </aside></div>`;
    const ch = () => G.lineChart($("#dc"), { past: x.hist.slice(-56), fut: x.fc.slice(0, 28), band: x.band, unit: u, title: `Ventes et prévision de ${x.product.name}` });
    ch();
    if (x.onHand != null) {
      const upd = () => {
        const q = +$("#sq").value, r = C.simulate(x, q);
        $("#sv").textContent = C.fmt(q, u);
        $("#so").textContent = r.firstOut == null ? "Avec cette quantité, le stock simulé couvre les 4 prochaines semaines." : `Avec cette quantité, le stock simulé s'épuise vers le ${C.dfmt(r.firstOut, { day: "numeric", month: "long" })}.`;
        G.lineChart($("#sc"), { past: [], fut: [], sim: r.stock, unit: u, height: 180, title: "Stock simulé sur 4 semaines", labels: { sim: "Stock simulé" } });
      };
      $("#sq").oninput = upd; upd();
    }
  }

  const routes = { accueil: home, ventes: sales, previsions: forecasts, stocks, produit: product };
  function render() { go(); }
  const go = C.router(routes, "accueil");
  addEventListener("hashchange", () => { mark(); main.focus({ preventScroll: true }); scrollTo(0, 0); });
  function mark() {
    const r = location.hash.replace(/^#\/?/, "").split("/")[0] || "accueil";
    const top = r === "produit" ? "stocks" : r;
    document.querySelectorAll("[data-r]").forEach((a) => { if (a.dataset.r === top) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  }
  mark(); go();
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(go, 200); });
})();

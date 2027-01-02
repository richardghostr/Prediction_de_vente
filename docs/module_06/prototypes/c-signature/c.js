// Direction C — Horizon Signature. Le contexte se lit comme une phrase (« Je regarde … »), la ligne d'horizon
// sépare toujours ce qui est observé (bleu) de ce qui est prévu (orange), et la frise des 14 prochains jours
// montre QUAND les ruptures arrivent.
(function () {
  "use strict";
  const H = window.HZ, C = window.HZC, G = window.HZCharts, S = C.state;
  const $ = (s, r = document) => r.querySelector(s);
  const main = $("#main");
  const themeBtn = $("#theme");
  C.themeToggle(themeBtn);
  const syncTheme = () => { themeBtn.textContent = document.documentElement.dataset.theme === "dark" ? "Thème clair" : "Thème sombre"; };
  themeBtn.addEventListener("click", syncTheme); syncTheme();
  const CRIT = new Set(["Rupture actuelle", "Rupture avant réception"]);
  const sitClass = (s) => CRIT.has(s) ? "crit" : s === "Relevé de stock manquant" || s === "À commander bientôt" ? "warn" : "";
  const plural = (n, a, b) => `${n} ${n > 1 ? b : a}`;
  let day = null, unitView = "pièce";

  function ctx(withPeriod = true) {
    const opt = (v, l, cur) => `<option value="${v}"${String(v) === String(cur) ? " selected" : ""}>${C.esc(l)}</option>`;
    $("#ctx").innerHTML = `Je regarde <select id="f-store" aria-label="Magasin">${opt("", "tous les magasins", S.store)}${H.STORES.map((s) => opt(s.id, s.name.replace("Magasin", "le magasin"), S.store)).join("")}</select>,
      <select id="f-cat" aria-label="Rayon">${opt("", "tous les rayons", S.cat)}${H.CATS.map((c) => opt(c, "rayon " + c.toLowerCase(), S.cat)).join("")}</select>${withPeriod ? `, sur les <select id="f-per" aria-label="Période">${[28, 56, 84].map((p) => opt(p, `${p / 7} dernières semaines`, S.period)).join("")}</select>` : ""}.`;
    $("#f-store").onchange = (e) => { S.store = e.target.value; go(); };
    $("#f-cat").onchange = (e) => { S.cat = e.target.value; go(); };
    if (withPeriod) $("#f-per").onchange = (e) => { S.period = +e.target.value; go(); };
  }
  // Jour estimé d'épuisement : la couverture (jours) ; inconnu si pas de relevé.
  const outDay = (x) => x.onHand == null ? null : x.cover;

  function frise(rows, interactive = true) {
    const by = Array.from({ length: 14 }, (_, k) => rows.filter((x) => outDay(x) === k));
    return `<div class="frise" role="group" aria-label="Produits qui s'épuisent, jour par jour, sur 14 jours">${by.map((r, k) => {
      const dt = C.dfmt(k, { weekday: "short", day: "numeric" });
      const wk = H.dateOf(k).getUTCDay() === 1 && k > 0;
      return `<button type="button" class="${wk ? "wk" : ""}" data-d="${k}" aria-pressed="${day === k}" aria-label="${dt} : ${plural(r.length, "produit s'épuise", "produits s'épuisent")}"${interactive ? "" : " tabindex=\"-1\""}><span class="dd">${k === 0 ? "auj." : dt}</span><span class="n${r.length ? "" : " z"}">${r.length}</span></button>`;
    }).join("")}</div>`;
  }

  function home() {
    ctx();
    const rows = C.filtered();
    const cmp = C.compare(rows, "pièce", S.period), kg = C.compare(rows, "kg", S.period);
    const fut14 = C.sum(C.daily(rows, "pièce", 1, 14).fut), fut14kg = C.sum(C.daily(rows, "kg", 1, 14).fut);
    const risk = rows.filter((x) => CRIT.has(x.situation)).length, unk = rows.filter((x) => x.onHand == null).length;
    main.innerHTML = `<h1>Vue d'ensemble</h1>
      <p class="lede">${plural(risk, "produit est ou sera", "produits sont ou seront")} en rupture avant leur prochaine livraison${unk ? ` ; ${plural(unk, "autre n'a", "autres n'ont")} pas de relevé de stock et ne peu${unk > 1 ? "vent" : "t"} pas être évalué${unk > 1 ? "s" : ""}` : ""}.</p>
      <div class="hz" role="group" aria-label="Avant et après aujourd'hui">
        <div class="past"><div class="k">Vendu, ${S.period / 7} dernières semaines</div><div class="num">${C.nf().format(cmp.cur)}<small>pièces</small></div>
          <div class="d"><span class="${cmp.delta >= 0 ? "up" : "down"}">${C.pct(cmp.delta, 1)}</span> contre les ${S.period / 7} semaines précédentes · ${C.fmt(kg.cur, "kg")} au poids</div></div>
        <span class="now" aria-hidden="true">aujourd'hui</span>
        <div class="fut"><div class="k">Prévu, 14 prochains jours</div><div class="num">${C.nf().format(fut14)}<small>pièces</small></div>
          <div class="d">et ${C.fmt(fut14kg, "kg")} au poids · ventes enregistrées, pas la demande</div></div>
      </div>
      <section class="panel"><div class="panel-h"><h2>Quand les stocks s'épuisent</h2><p>Jour estimé où le stock ne couvre plus la prévision. Choisissez un jour pour voir les produits.</p></div>
        ${frise(rows)}<div id="dayl"></div></section>
      <section class="panel"><div class="panel-h"><h2>Ventes et prévision, en pièces</h2><p>Les produits au poids sont suivis à part, dans Prévisions.</p></div><div id="hero"></div></section>`;
    const d = C.daily(rows, "pièce", S.period, 14);
    G.lineChart($("#hero"), { past: d.past, fut: d.fut, band: d.band, unit: "pièce", height: 260, title: "Ventes et prévision en pièces" });
    const showDay = () => {
      const r = day == null ? [] : rows.filter((x) => outDay(x) === day);
      $("#dayl").innerHTML = day == null ? "" : `<div class="cols" style="margin-top:12px">${r.map(card).join("") || `<p class="note">Aucun produit ne s'épuise ce jour-là.</p>`}</div>`;
    };
    document.querySelectorAll("[data-d]").forEach((b) => b.onclick = () => { day = day === +b.dataset.d ? null : +b.dataset.d; document.querySelectorAll("[data-d]").forEach((o) => o.setAttribute("aria-pressed", +o.dataset.d === day)); showDay(); });
    showDay();
  }
  const card = (x) => `<a class="card" href="#produit/${encodeURIComponent(x.key)}"><div class="t">${C.esc(x.product.name)}</div>
    <div class="s">${C.esc(x.store.name)} · ${x.onHand == null ? "stock inconnu" : `${C.fmt(x.onHand, x.product.unit)} en stock, livraison sous ${x.lead} j`}</div>
    <div class="foot"><span class="sit ${sitClass(x.situation)}">${C.esc(x.situation)}</span><span class="lvl ${x.level}" title="${C.esc(C.LEVEL[x.level].help)}">${x.level === "A" ? C.fmt(x.qty, x.product.unit) : C.esc(C.LEVEL[x.level].label)}</span></div></a>`;

  function sales(pid) {
    ctx();
    const rows = C.filtered().filter((x) => x.product.unit === "pièce");
    const weeks = S.period / 7;
    // Carte de chaleur : semaines × jours de semaine, une seule unité (pièces), une seule teinte claire → foncée.
    const cells = []; let max = 0, min = Infinity;
    for (let w = 0; w < weeks; w++) for (let d = 0; d < 7; d++) { const i = H.HIST - S.period + w * 7 + d; const v = C.sum(rows.map((x) => x.hist[i])); cells.push({ w, d, i, v }); max = Math.max(max, v); min = Math.min(min, v); }
    const days = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."];
    const firstWd = (H.dateOf(-S.period).getUTCDay() + 6) % 7;
    const items = C.byProduct(C.filtered(), S.period).sort((a, b) => b.cur - a.cur);
    const sel = pid && items.find((e) => e.product.id === pid);
    main.innerHTML = `<h1>Ventes</h1><p class="lede">Le rythme de la semaine et l'évolution, produit par produit. Les quantités au poids et à la pièce ne sont jamais additionnées.</p>
      <section class="panel"><div class="panel-h"><h2>Pièces vendues, jour par jour</h2><p>Une ligne par jour de la semaine, une colonne par semaine.</p></div>
        <div class="heat" style="--w:${weeks}" role="table" aria-label="Pièces vendues par jour, ${weeks} semaines">${Array.from({ length: 7 }, (_, r) => {
          const wd = (firstWd + r) % 7;
          return `<span role="rowheader">${days[wd]}</span>` + cells.filter((c) => c.d === r).map((c) => `<i role="cell" style="background:color-mix(in oklab, var(--seq5) ${Math.round(((c.v - min) / Math.max(1, max - min)) * 100)}%, var(--seq1))" title="${C.dfmt(c.i - H.HIST, { weekday: "long", day: "numeric", month: "long" })} : ${C.fmt(c.v, "pièce")}" aria-label="${C.dfmt(c.i - H.HIST, { weekday: "long", day: "numeric", month: "long" })} : ${C.fmt(c.v, "pièce")}"></i>`).join("");
        }).join("")}</div>
        <div class="leg">${C.fmt(min, "pièce")}<span class="ramp"></span>${C.fmt(max, "pièce")} par jour</div></section>
      ${sel ? `<section class="panel"><div class="panel-h"><h2>${C.esc(sel.product.name)}</h2><a class="btn" href="#ventes">Fermer</a></div><div id="pc"></div></section>` : ""}
      <section class="panel"><div class="panel-h"><h2>Par produit</h2><button class="btn" id="exp" type="button">Exporter la sélection (CSV)</button></div><div id="bars"></div></section>`;
    G.pairBars($("#bars"), { title: "Ventes par produit", aLabel: `${weeks} dernières semaines`, bLabel: `${weeks} semaines précédentes`,
      items: items.slice(0, 12).map((e) => ({ key: e.product.id, label: e.product.name, a: e.cur, b: e.prev, unit: e.product.unit })), onSelect: (k) => { location.hash = `#ventes/${encodeURIComponent(k)}`; } });
    if (sel) { const d = C.daily(C.filtered().filter((x) => x.product.id === pid), sel.product.unit, S.period, 14); G.lineChart($("#pc"), { past: d.past, fut: d.fut, band: d.band, unit: sel.product.unit, height: 220, title: `Ventes de ${sel.product.name}` }); }
    $("#exp").onclick = () => C.exportCsv("horizon-ventes.csv", ["Produit", "Rayon", "Unité", "Période", "Précédente", "Variation"], items.map((e) => [e.product.name, e.product.cat, e.product.unit, C.nf(1).format(e.cur), C.nf(1).format(e.prev), C.pct(e.delta, 1)]));
  }

  function forecasts() {
    ctx(false);
    const rows = C.filtered();
    const d = C.daily(rows, unitView, 56, 28);
    const moves = rows.filter((x) => x.product.unit === unitView).map((x) => { const a = C.sum(x.hist.slice(-14)), b = C.sum(x.fc.slice(0, 14)); return { x, a, b, d: a ? b / a - 1 : null }; })
      .filter((m) => m.a > 10).sort((p, q) => Math.abs(q.d) - Math.abs(p.d)).slice(0, 8);
    main.innerHTML = `<h1>Prévisions</h1><p class="lede">Prévision des ventes enregistrées sur 4 semaines. La fourchette montre l'écart habituellement observé ; elle n'apparaît que si elle a pu être mesurée pour toute la sélection.</p>
      <section class="panel"><div class="panel-h"><h2>Huit semaines observées, quatre prévues</h2>
        <span class="seg" role="group" aria-label="Unité">${[["pièce", "Pièces"], ["kg", "Kilogrammes"]].map(([u, l]) => `<button type="button" data-u="${u}" aria-pressed="${unitView === u}">${l}</button>`).join("")}</span></div><div id="fc"></div></section>
      <section class="panel"><div class="panel-h"><h2>Les plus fortes évolutions attendues</h2><p>14 prochains jours contre les 14 derniers</p></div>
        <table class="t"><thead><tr><th scope="col">Produit</th><th scope="col" class="hide-s">Magasin</th><th scope="col" class="r">14 derniers jours</th><th scope="col" class="r">14 prochains</th><th scope="col" class="r">Évolution</th></tr></thead>
        <tbody>${moves.map((m) => `<tr class="click" data-k="${C.esc(m.x.key)}" tabindex="0"><td>${C.esc(m.x.product.name)}</td><td class="hide-s">${C.esc(m.x.store.name)}</td><td class="r">${C.fmt(m.a, unitView)}</td><td class="r">${C.fmt(m.b, unitView)}</td><td class="r ${m.d >= 0 ? "up" : "down"}">${C.pct(m.d)}</td></tr>`).join("")}</tbody></table></section>`;
    G.lineChart($("#fc"), { past: d.past, fut: d.fut, band: d.band, unit: unitView, height: 280, title: `Prévision en ${unitView === "kg" ? "kilogrammes" : "pièces"}` });
    document.querySelectorAll("[data-u]").forEach((b) => b.onclick = () => { unitView = b.dataset.u; go(); });
    document.querySelectorAll("tr[data-k]").forEach((tr) => { tr.onclick = () => { location.hash = `#produit/${encodeURIComponent(tr.dataset.k)}`; }; tr.onkeydown = (e) => { if (e.key === "Enter") tr.click(); }; });
  }

  function stocks() {
    ctx(false);
    const rows = C.filtered();
    const col = (title, f, help) => { const r = rows.filter(f).sort((a, b) => (a.cover ?? 99) - (b.cover ?? 99)); return `<section class="col" aria-label="${C.esc(title)}"><h3>${C.esc(title)} <span>${r.length}</span></h3><p class="note">${C.esc(help)}</p>${r.map(card).join("")}</section>`; };
    main.innerHTML = `<h1>Priorités de stock</h1><p class="lede">Horizon ne passe aucune commande. Une quantité n'est affichée que si le calcul est possible ; sinon, le motif est donné et la décision vous revient.</p>
      <section class="panel"><div class="panel-h"><h2>Quand les stocks s'épuisent</h2><p>14 prochains jours</p></div>${frise(rows, false)}</section>
      <div class="cols">
        ${col("Maintenant", (x) => x.situation === "Rupture actuelle", "Stock à zéro aujourd'hui.")}
        ${col("Avant la livraison", (x) => x.situation === "Rupture avant réception", "La livraison arrivera trop tard.")}
        ${col("Bientôt", (x) => x.situation === "À commander bientôt", "À commander dans les prochains jours.")}
        ${col("À vérifier", (x) => x.situation === "Relevé de stock manquant" || x.situation === "Stock élevé", "Stock inconnu ou élevé.")}
      </div>`;
  }

  function product(key) {
    ctx(false);
    const x = H.series.find((s) => s.key === key);
    if (!x) { main.innerHTML = `<h1>Produit introuvable</h1><p><a href="#stocks">Revenir aux priorités</a></p>`; return; }
    const u = x.product.unit, L = C.LEVEL[x.level], pack = x.product.pack || 1;
    let qty = x.qty ?? 0;
    main.innerHTML = `<div class="crumb"><a href="#stocks">Priorités de stock</a> › ${C.esc(x.store.name)}</div>
      <h1>${C.esc(x.product.name)}</h1>
      <p class="lede"><span class="sit ${sitClass(x.situation)}">${C.esc(x.situation)}</span> · ${x.onHand == null ? "aucun relevé de stock récent" : `${C.fmt(x.onHand, u)} en stock${x.transit ? `, ${C.fmt(x.transit, u)} en commande` : ""}, livraison sous ${x.lead} jours`} · ${x.intermittent ? "ventes irrégulières" : `écart habituel ± ${C.nf().format(x.wape * 100)} % par jour`}</p>
      <div class="grid2">
        <section class="panel"><div class="panel-h"><h2>Avant et après aujourd'hui</h2><p>${x.band ? "Fourchette : écart habituel" : "Fourchette non mesurable"}</p></div><div id="dc"></div></section>
        <section class="panel" aria-label="Décision"><div class="panel-h"><h2>${C.esc(L.label)}</h2><span class="lvl ${x.level}">Niveau ${x.level}</span></div>
          <p class="note">${C.esc(L.help)}</p><p class="note"><b>Motif :</b> ${C.esc(x.reason)}</p>
          ${x.onHand != null ? `<p class="note">Simuler une commande passée aujourd'hui :</p>
            <div class="step"><button type="button" id="m" aria-label="Retirer ${pack} ${C.unitLabel(u, pack)}">−</button><output id="qv" aria-live="polite"></output><button type="button" id="p" aria-label="Ajouter ${pack} ${C.unitLabel(u, pack)}">+</button></div>
            <p class="note" id="so"></p><div id="sc"></div>` : `<p class="note">Sans relevé de stock, aucune simulation n'est possible.</p>`}
          <p class="note"><b>Horizon ne passe aucune commande.</b> La déclaration de décision est hors périmètre du prototype.</p></section>
      </div>`;
    G.lineChart($("#dc"), { past: x.hist.slice(-56), fut: x.fc, band: x.band, unit: u, height: 260, title: `Ventes et prévision de ${x.product.name}` });
    if (x.onHand != null) {
      const upd = () => { const r = C.simulate(x, qty); $("#qv").textContent = C.fmt(qty, u);
        $("#so").textContent = r.firstOut == null ? "Le stock simulé reste positif sur 4 semaines." : `Le stock simulé s'épuise vers le ${C.dfmt(r.firstOut, { day: "numeric", month: "long" })}${r.firstOut < x.lead ? ", avant la livraison" : ""}.`;
        G.lineChart($("#sc"), { past: [], fut: [], sim: r.stock, unit: u, height: 140, compact: true, title: "Stock simulé sur 4 semaines", labels: { sim: "Stock simulé" } }); };
      $("#m").onclick = () => { qty = Math.max(0, qty - pack); upd(); }; $("#p").onclick = () => { qty += pack; upd(); }; upd();
    }
  }

  const routes = { accueil: home, ventes: sales, previsions: forecasts, stocks, produit: product };
  const go = C.router(routes, "accueil");
  const side = $("#side"), menu = $("#menu");
  menu.onclick = () => { const o = side.classList.toggle("open"); menu.setAttribute("aria-expanded", o); if (o) side.querySelector("a")?.focus(); };
  addEventListener("keydown", (e) => { if (e.key === "Escape" && side.classList.contains("open")) { side.classList.remove("open"); menu.setAttribute("aria-expanded", "false"); menu.focus(); } });
  function mark() {
    const r = location.hash.replace(/^#\/?/, "").split("/")[0] || "accueil";
    const top = r === "produit" ? "stocks" : r;
    document.querySelectorAll(".side [data-r]").forEach((a) => { if (a.dataset.r === top) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
    side.classList.remove("open"); menu.setAttribute("aria-expanded", "false");
  }
  addEventListener("hashchange", () => { mark(); main.focus({ preventScroll: true }); scrollTo(0, 0); });
  mark(); go();
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(go, 200); });
})();

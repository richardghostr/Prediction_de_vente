// Prototype D « Horizon Signature Pro » (M06-L01) — interactions. Isolé de la production : données synthétiques
// partagées (../shared/data.js), aucun appel réseau, aucune donnée réelle. Les calculs (prévision moyenne par jour
// de semaine, fourchettes, couverture) sont des illustrations, pas le moteur Horizon.
(function () {
  "use strict";
  const H = window.HZ, C = window.HZC, D = window.HZD;
  const { esc, fmt, dfmt, sum } = C;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const ic = (n, cls = "i") => `<svg class="${cls}" aria-hidden="true"><use href="#i-${n}"/></svg>`;
  const st = Object.assign(C.state, { period: 28, horizon: 14, unit: "pièce", compare: true, mode: "simple", view: "chart",
    product: "", demo: "normal", qOpen: false });
  const UNITS = ["pièce", "kg"];
  const UNAME = { "pièce": "pièces", kg: "kg" };
  const relPct = (v) => (v == null ? "—" : C.pct(v, 0));
  const deltaCls = (v) => (v == null || Math.abs(v) < 0.005 ? "flat" : v > 0 ? "up" : "down");
  const deltaWord = (v) => (v == null ? "" : v > 0 ? "en hausse" : v < 0 ? "en baisse" : "stable");
  const dayName = (k) => dfmt(k, { weekday: "long", day: "numeric", month: "long" });
  const median = (a) => { const s = a.filter((v) => v != null).sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : null; };
  const lastDay = dfmt(-1, { day: "numeric", month: "long", year: "numeric" });

  // ------------------------------------------------------------------ navigation
  const NAV = [
    ["Piloter", [["accueil", "Vue d'ensemble", "home"], ["analyse", "Analyses", "chart"], [null, "Performances", "gauge"]]],
    ["Prévoir", [["previsions", "Prévisions", "forecast"], [null, "Scénarios", "branch"], ["fiabilite", "Fiabilité", "target"]]],
    ["Approvisionner", [["stocks", "Inventaire et priorités", "box"], [null, "Fournisseurs", "truck"], [null, "Suivi des décisions", "check"]]],
    ["Données et modèles", [[null, "Importer", "upload"], [null, "Qualité des données", "shield"], [null, "Entraînements", "play"], [null, "Modèles", "layers"]]],
    ["Administration", [[null, "Membres et paramètres", "settings"]]],
  ];
  function renderNav(route) {
    $("#nav").innerHTML = NAV.map(([g, items]) => `<p class="grp">${g}</p>${items.map(([r, l, i]) => r
      ? `<a class="nav" href="#${r}" ${route === r ? 'aria-current="page"' : ""} title="${esc(l)}">${ic(i)}<span class="lbl">${esc(l)}</span></a>`
      : `<span class="nav" aria-disabled="true" title="${esc(l)} : écran non prototypé">${ic(i)}<span class="lbl">${esc(l)}</span><em>non prototypé</em></span>`).join("")}`).join("");
    const bn = [["accueil", "Accueil", "home"], ["analyse", "Analyses", "chart"], ["previsions", "Prévisions", "forecast"], ["stocks", "Stocks", "box"]];
    $("#bnav").innerHTML = bn.map(([r, l, i]) => `<a href="#${r}" ${route === r || (r === "previsions" && route === "fiabilite") ? 'aria-current="page"' : ""}>${ic(i)}${l}</a>`).join("")
      + `<button type="button" id="more" aria-controls="side" aria-expanded="false">${ic("more")}Plus</button>`;
    $("#more").addEventListener("click", () => openMenu(true));
  }
  function openMenu(on) {
    $("#app").classList.toggle("menu-open", on);
    $("#menu").setAttribute("aria-expanded", String(on));
    if (on) $("#side a.nav")?.focus();
  }

  // ------------------------------------------------------------------ filtres communs
  const rows = () => C.filtered(st);
  const units = (r = rows()) => UNITS.filter((u) => r.some((x) => x.product.unit === u));
  function filtersHtml({ period = true, unit = false, horizon = false, compare = false } = {}) {
    const us = units(H.series);
    return `<button class="btn filt-btn" type="button" data-act="filters" aria-expanded="false">${ic("filter")}Filtres</button>
    <div class="filters collapsible" id="filters" role="group" aria-label="Filtres">
      ${period ? `<label class="sr" for="f-period">Période observée</label><select class="sel" id="f-period">
        ${[[28, "28 derniers jours"], [56, "8 dernières semaines"], [91, "13 dernières semaines"]].map(([v, l]) => `<option value="${v}" ${st.period === v ? "selected" : ""}>${l}</option>`).join("")}</select>` : ""}
      <label class="sr" for="f-store">Magasin</label><select class="sel" id="f-store"><option value="">Tous les magasins</option>
        ${H.STORES.map((s) => `<option value="${s.id}" ${st.store === s.id ? "selected" : ""}>${esc(s.name)}</option>`).join("")}</select>
      <label class="sr" for="f-cat">Rayon</label><select class="sel" id="f-cat"><option value="">Tous les rayons</option>
        ${H.CATS.map((c) => `<option ${st.cat === c ? "selected" : ""}>${esc(c)}</option>`).join("")}</select>
      ${horizon ? `<div class="seg" role="group" aria-label="Horizon de prévision">${[7, 14, 28].map((h) => `<button type="button" data-h="${h}" aria-pressed="${st.horizon === h}">${h} j</button>`).join("")}</div>` : ""}
      ${unit ? `<div class="seg" role="group" aria-label="Unité affichée">${us.map((u) => `<button type="button" data-unit="${u}" aria-pressed="${st.unit === u}">${UNAME[u]}</button>`).join("")}</div>` : ""}
      ${compare ? `<div class="seg" role="group" aria-label="Comparaison"><button type="button" data-cmp="1" aria-pressed="${st.compare}">Comparer à la période précédente</button></div>` : ""}
      <button class="btn ghost filt-btn" type="button" data-act="filters-close">Fermer</button>
    </div>`;
  }
  function wireFilters(root) {
    $("#f-period", root)?.addEventListener("change", (e) => { st.period = +e.target.value; render(); });
    $("#f-store", root)?.addEventListener("change", (e) => { st.store = e.target.value; render(); });
    $("#f-cat", root)?.addEventListener("change", (e) => { st.cat = e.target.value; render(); });
    $$("[data-h]", root).forEach((b) => b.addEventListener("click", () => { st.horizon = +b.dataset.h; render(); }));
    $$("[data-unit]", root).forEach((b) => b.addEventListener("click", () => { st.unit = b.dataset.unit; render(); }));
    $$("[data-cmp]", root).forEach((b) => b.addEventListener("click", () => { st.compare = !st.compare; render(); }));
    $$("[data-act=filters]", root).forEach((b) => b.addEventListener("click", () => { const f = $("#filters", root); f.classList.toggle("open"); b.setAttribute("aria-expanded", String(f.classList.contains("open"))); f.querySelector("select,button")?.focus(); }));
    $$("[data-act=filters-close]", root).forEach((b) => b.addEventListener("click", () => { $("#filters", root).classList.remove("open"); $("[data-act=filters]", root)?.focus(); }));
  }
  const scopeText = () => [st.store ? H.STORES.find((s) => s.id === st.store).name : "3 magasins", st.cat || "tous les rayons"].join(" · ");
  const crumb = (items) => `<nav class="crumb" aria-label="Fil d'Ariane">${items.map(([l, h], i) => (h && i < items.length - 1 ? `<a href="${h}">${esc(l)}</a>` : `<span ${i === items.length - 1 ? 'aria-current="page"' : ""}>${esc(l)}</span>`)).join("<span aria-hidden=\"true\">/</span>")}</nav>`;

  // ------------------------------------------------------------------ éléments partagés
  const bandAllowed = () => !["sans-fourchette", "insuffisant"].includes(st.demo);
  function salesChart(host, rs, unit, { title } = {}) {
    const p = st.period, h = st.horizon;
    const d = C.daily(rs, unit, p, h);
    const n = p + h;
    const hist = [...d.past, ...Array(h).fill(null)];
    const fc = Array(n).fill(null);
    fc[p - 1] = d.past[p - 1];
    d.fut.forEach((v, k) => { fc[p + k] = v; });
    const series = [{ id: "hist", label: "Ventes réelles", cls: "hist", sw: "blue", values: hist },
      { id: "fc", label: "Prévision", cls: "fc", sw: "orange", values: fc }];
    if (st.compare) {
      const prev = [];
      for (let i = H.HIST - 2 * p; i < H.HIST - p; i++) prev.push(sum(rs.filter((x) => x.product.unit === unit).map((x) => x.hist[i])));
      series.splice(1, 0, { id: "prev", label: "Période précédente", cls: "prev", sw: "grey", values: [...prev, ...Array(h).fill(null)] });
    }
    const band = d.band && bandAllowed() ? { lo: [...Array(p).fill(null), ...d.band.lo], hi: [...Array(p).fill(null), ...d.band.hi] } : null;
    D.line(host, {
      n, series, band, today: p - 0.5, height: host.dataset.height ? +host.dataset.height : 270, title,
      fmt: (v) => fmt(v, unit, unit === "kg" ? 1 : 0), fmtAxis: (v) => C.nf(0).format(v),
      xLabel: (i) => (i < p ? dayName(i - p) : `${dayName(i - p)} (prévision)`),
      xTick: (i) => (H.dateOf(i - p).getUTCDay() === 1 ? dfmt(i - p) : null),
      bandLabel: "Fourchette illustrative (80 % nominal)",
      legendNote: band ? "" : `<span>${ic("info")} ${bandMotif(rs, unit)}</span>`,
    });
    return { d, band };
  }
  function bandMotif(rs, unit) {
    if (st.demo === "insuffisant") return "Fourchette non disponible : historique trop court pour mesurer l'écart habituel.";
    if (st.demo === "sans-fourchette") return "Fourchette non disponible : le modèle actif n'a pas été étalonné ; la prévision reste affichée seule.";
    const irr = rs.filter((x) => x.product.unit === unit && !x.band).length;
    return irr ? `Fourchette non disponible : ${irr} produit${irr > 1 ? "s ont" : " a"} des ventes irrégulières ; aucune fourchette commune n'est calculée.` : "Fourchette non disponible.";
  }
  function tableOf(d, unit, p) {
    const lines = [];
    for (let i = Math.max(0, p - 14); i < p; i++) lines.push(`<tr><td>${dfmt(i - p, { weekday: "short", day: "numeric", month: "short" })}</td><td class="r">${fmt(d.past[i], unit)}</td><td class="r muted">—</td><td class="r muted">—</td></tr>`);
    d.fut.forEach((v, k) => lines.push(`<tr><td>${dfmt(k, { weekday: "short", day: "numeric", month: "short" })}</td><td class="r muted">—</td><td class="r"><b>${fmt(v, unit)}</b></td><td class="r">${d.band && bandAllowed() ? `${fmt(d.band.lo[k], unit)} – ${fmt(d.band.hi[k], unit)}` : "non disponible"}</td></tr>`));
    return `<div class="tw"><table class="t"><caption class="sr">Ventes et prévision par jour, en ${UNAME[unit]}</caption><thead><tr><th>Jour</th><th class="r">Réel</th><th class="r">Prévision</th><th class="r">Fourchette (80 % nominal)</th></tr></thead><tbody>${lines.join("")}</tbody></table></div>`;
  }
  const SIT = {
    "Rupture actuelle": ["red", "Rupture en ce moment"], "Rupture avant réception": ["red", "Rupture probable avant réception"],
    "Relevé de stock manquant": ["grey", "Stock inconnu"], "À commander bientôt": ["amber", "À commander bientôt"],
    "Stock élevé": ["blue", "Stock élevé"], Couvert: ["green", "Couvert"],
  };
  function queueItem(x) {
    const [col, label] = SIT[x.situation];
    const action = x.level === "C" ? "Relever le stock" : x.qty ? `Commander ${fmt(x.qty, x.product.unit)}` : "Vérifier";
    return `<button class="qi" type="button" data-key="${esc(x.key)}"><i class="bar ${col}" aria-hidden="true"></i>
      <span><b>${esc(x.product.name)}</b><small>${esc(x.store.name)} · ${label}${x.cover != null ? ` · couvert ${x.cover} j, délai ${x.lead} j` : ""}</small></span>
      <span class="r">${esc(action)}<br><span class="lvl" title="${esc(C.LEVEL[x.level].help)}">${esc(C.LEVEL[x.level].label)}</span></span></button>`;
  }
  const urgent = (rs) => rs.filter((x) => H.PRIORITY.indexOf(x.situation) <= 3)
    .sort((a, b) => H.PRIORITY.indexOf(a.situation) - H.PRIORITY.indexOf(b.situation) || (a.cover ?? -1) - (b.cover ?? -1));
  const wireKeys = (root) => $$("[data-key]", root).forEach((n) => n.addEventListener("click", () => { location.hash = `#produit/${encodeURIComponent(n.dataset.key)}`; }));

  // ------------------------------------------------------------------ états (sélecteur de démonstration)
  function stateScreen(page, where) {
    const s = st.demo;
    if (s === "premiere" || s === "vide") {
      page.innerHTML = `${crumb([[where]])}<section class="panel"><div class="state">
        <div class="ill"><svg width="40" height="40" aria-hidden="true"><use href="#logo-line"/></svg></div>
        <h1>${s === "premiere" ? "Bienvenue dans Horizon" : "Aucun jeu de données dans cet espace"}</h1>
        <p>${s === "premiere" ? "Trois étapes pour vos premières prévisions : déposer l'historique de vos ventes (un export de caisse suffit), vérifier ce qu'Horizon a compris, puis lancer la préparation." : "Les prévisions et les priorités de stock apparaîtront après le premier import de ventes. Rien n'est calculé sans données."}</p>
        <div class="progress"><ul><li class="now">${ic("upload")} Déposer l'historique des ventes</li><li>${ic("shield")} Vérifier les colonnes et la qualité</li><li>${ic("play")} Préparer les prévisions</li></ul></div>
        <p class="muted" style="font-size:12.5px">L'import n'est pas prototypé ici.</p>
        <button class="btn pri" type="button" data-demo="normal">Voir l'exemple avec des données synthétiques</button></div></section>`;
      return true;
    }
    if (s === "traitement") {
      page.innerHTML = `${crumb([[where]])}<section class="panel"><div class="state">
        <div class="ill">${ic("play")}</div><h1>Préparation de vos prévisions</h1>
        <p>Horizon compare plusieurs méthodes sur votre historique, comme si elles ne connaissaient pas la suite, et garde la plus fiable. Vous pouvez continuer à naviguer.</p>
        <div class="progress"><ul><li class="done">${ic("check")} Données vérifiées</li><li class="now">${ic("refresh")} Comparaison des méthodes (étape en cours)</li><li>${ic("target")} Mesure de la fiabilité</li><li>${ic("forecast")} Prévisions</li></ul></div>
        <p class="muted" style="font-size:12.5px">Aucune durée ni pourcentage n'est affiché : l'avancement réel n'est pas connu à l'avance.</p></div></section>`;
      return true;
    }
    if (s === "erreur") {
      page.innerHTML = `${crumb([[where]])}<section class="panel"><div class="state" role="alert">
        <div class="ill err">${ic("alert")}</div><h1>Le serveur ne répond pas</h1>
        <p>La connexion a été coupée avant la réponse. Vos données n'ont pas été modifiées. Réessayez ; si cela recommence, transmettez le détail technique depuis le mode expert.</p>
        ${st.mode === "expert" ? '<p class="muted" style="font-family:ui-monospace,monospace;font-size:12px">pas de réponse · délai dépassé</p>' : ""}
        <button class="btn pri" type="button" data-demo="normal">${ic("refresh")}Réessayer</button></div></section>`;
      return true;
    }
    return false;
  }
  function stateBanner() {
    if (st.demo === "insuffisant") return `<div class="note warn">${ic("alert")}<div><b>Informations insuffisantes.</b> 21 jours d'historique seulement : les prévisions sont indicatives, sans fourchette, et aucune quantité n'est proposée. Elles deviendront mesurables après 8 semaines de ventes.</div></div>`;
    if (st.demo === "sans-fourchette") return `<div class="note info">${ic("info")}<div><b>Pas de fourchette pour cette prévision.</b> Le modèle actif n'a pas été étalonné : la prévision est affichée seule, sans zone d'incertitude ni probabilité.</div></div>`;
    if (st.demo === "rupture") {
      const r = rows().filter((x) => x.situation === "Rupture actuelle");
      return `<div class="note err" role="status">${ic("alert")}<div><b>${r.length} produit${r.length > 1 ? "s" : ""} en rupture en ce moment.</b> ${esc(r.slice(0, 3).map((x) => `${x.product.name} (${x.store.name})`).join(", "))}${r.length > 3 ? "…" : ""} <a href="#stocks">Voir les priorités</a></div></div>`;
    }
    if (st.demo === "conditionnelle") return `<div class="note warn">${ic("info")}<div><b>Recommandations conditionnelles.</b> Une partie des quantités dépend d'hypothèses (ventes irrégulières, promotion annoncée) : elles sont présentées comme des simulations à confirmer, jamais comme des commandes.</div></div>`;
    return "";
  }

  // ------------------------------------------------------------------ D1 Accueil
  function accueil(page) {
    if (stateScreen(page, "Vue d'ensemble")) return;
    const rs = rows(), us = units(rs);
    if (!us.includes(st.unit)) st.unit = us[0] || "pièce";
    const cmp = Object.fromEntries(us.map((u) => [u, C.compare(rs, u, st.period)]));
    const nextTot = Object.fromEntries(us.map((u) => [u, sum(C.daily(rs, u, st.period, st.horizon).fut)]));
    const urg = urgent(rs);
    const now = urg.filter((x) => x.situation === "Rupture actuelle" || x.situation === "Rupture avant réception");
    const wape = median(rs.map((x) => x.wape));
    const movers = C.byProduct(rs, st.period).filter((e) => e.prev > 0 && e.cur > 0).sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta)).slice(0, 5);
    const qv = (u, v) => `${C.nf(u === "kg" ? 1 : 0).format(v)}<small>${UNAME[u]}</small>`;
    page.innerHTML = `
      ${crumb([["Piloter", "#accueil"], ["Vue d'ensemble"]])}
      <div class="head"><div><h1>Vue d'ensemble</h1>
        <p>${esc(scopeText())} · ventes jusqu'au ${lastDay} · données synthétiques de démonstration</p></div>
        ${filtersHtml({ compare: true })}</div>
      ${stateBanner()}
      <section class="kpis" aria-label="Indicateurs principaux">
        <a class="kpi main" href="#analyse"><span class="t">${ic("chart")}Ventes des ${st.period} derniers jours</span>
          <span class="v num">${us.map((u) => qv(u, cmp[u].cur)).join('<span class="sep" aria-hidden="true"></span>')}</span>
          <span class="s">${us.map((u) => `<span class="delta ${deltaCls(cmp[u].delta)}">${relPct(cmp[u].delta)}</span> en ${UNAME[u]}`).join(" · ")} vs ${st.period} jours précédents</span>
          <span class="go">Analyser l'activité</span></a>
        <a class="kpi" href="#previsions"><span class="t">${ic("forecast")}Prévu sur ${st.horizon} jours</span>
          <span class="v num">${us.map((u) => qv(u, nextTot[u])).join('<span class="sep" aria-hidden="true"></span>')}</span>
          <span class="s">Unités jamais additionnées entre elles</span><span class="go">Voir les prévisions</span></a>
        <a class="kpi" href="#stocks"><span class="t">${ic("box")}À traiter aujourd'hui</span>
          <span class="v num">${urg.length}<small>produits</small></span>
          <span class="s">${now.length ? `<span class="delta down">${now.length} rupture${now.length > 1 ? "s" : ""}</span> en cours ou avant réception` : "aucune rupture prévue"}</span><span class="go">Ouvrir les priorités</span></a>
        <a class="kpi" href="#fiabilite"><span class="t">${ic("target")}Écart habituel des prévisions</span>
          <span class="v num">${wape == null ? "—" : `± ${C.nf(0).format(wape * 100)}<small>%</small>`}</span>
          <span class="s">médiane par produit, à la journée</span><span class="go">Comprendre la fiabilité</span></a>
      </section>
      <div class="grid g-hero">
        <section class="panel" aria-labelledby="h-trend"><header><div><h2 id="h-trend">Comment évolue mon activité ?</h2>
          <p>Ventes par jour en ${UNAME[st.unit]} : ${st.period} jours observés, ${st.horizon} jours prévus.</p></div>
          <div class="filters">${us.length > 1 ? `<div class="seg" role="group" aria-label="Unité">${us.map((u) => `<button type="button" data-unit="${u}" aria-pressed="${st.unit === u}">${UNAME[u]}</button>`).join("")}</div>` : ""}
          <div class="seg" role="group" aria-label="Affichage"><button type="button" data-view="chart" aria-pressed="${st.view === "chart"}">Graphique</button><button type="button" data-view="table" aria-pressed="${st.view === "table"}">Tableau</button></div></div></header>
          <div class="body"><div id="c-main" ${st.view === "table" ? "hidden" : ""}></div><div id="t-main" ${st.view === "chart" ? "hidden" : ""}></div>
          ${us.length > 1 ? `<p class="muted" style="font-size:12.5px;margin-top:8px">Pièces et kilogrammes ne sont jamais tracés sur un même axe : choisissez l'unité ci-dessus.</p>` : ""}</div></section>
        <section class="panel" aria-labelledby="h-prio"><header><div><h2 id="h-prio">Qu'est-ce qui demande mon attention ?</h2><p>File de travail du jour, la plus urgente en premier</p></div></header>
          <div class="queue">${urg.slice(0, 6).map(queueItem).join("") || '<p class="body muted">Rien à traiter aujourd\'hui.</p>'}</div>
          ${urg.length > 6 ? `<div class="body" style="padding-top:10px"><a class="btn" href="#stocks">Voir les ${urg.length} priorités${ic("right")}</a></div>` : ""}</section>
      </div>
      <div class="grid g-2">
        <section class="panel" aria-labelledby="h-watch"><header><div><h2 id="h-watch">Produits à surveiller</h2><p>Plus fortes variations relatives, ${st.period} jours vs période précédente</p></div></header>
          <div class="body"><div class="tw"><table class="t stack"><thead><tr><th>Produit</th><th class="r">Ventes</th><th class="r">Variation</th></tr></thead><tbody>
          ${movers.map((e) => `<tr class="click" tabindex="0" data-prod="${esc(e.product.id)}"><td>${esc(e.product.name)}<br><span class="muted" style="font-size:12px">${esc(e.product.cat)}</span></td><td class="r">${fmt(e.cur, e.product.unit)}</td><td class="r"><span class="delta ${deltaCls(e.delta)}">${relPct(e.delta)}</span></td></tr>`).join("")}
          </tbody></table></div></div></section>
        <section class="panel" aria-labelledby="h-act"><header><div><h2 id="h-act">Quelle action puis-je entreprendre ?</h2><p>Suggestions tirées de la situation affichée</p></div></header>
          <div class="body" style="display:grid;gap:10px">
            ${now.length ? `<div class="explain"><b>${now.length} produit${now.length > 1 ? "s" : ""} risque${now.length > 1 ? "nt" : ""} la rupture avant la prochaine réception.</b> Commencez par ${esc(now[0].product.name)} (${esc(now[0].store.name)}) : ${now[0].qty ? `une commande de ${fmt(now[0].qty, now[0].product.unit)} couvrirait le délai, à vérifier.` : "relevez d'abord le stock."} <a href="#produit/${encodeURIComponent(now[0].key)}">Ouvrir la fiche</a></div>` : ""}
            ${(() => { const m = urg.filter((x) => x.level === "C"); return m.length ? `<div class="explain"><b>${m.length} relevé${m.length > 1 ? "s" : ""} de stock manquant${m.length > 1 ? "s" : ""}.</b> Sans relevé, Horizon ne calcule aucune quantité : <a href="#stocks">voir la liste</a>.</div>` : ""; })()}
            ${movers[0] ? `<div class="explain"><b>${esc(movers[0].product.name)}</b> est ${deltaWord(movers[0].delta)} de ${relPct(Math.abs(movers[0].delta)).replace("+", "")} : vérifiez si un événement l'explique avant d'ajuster vos commandes. <a href="#produit/${encodeURIComponent(rs.find((x) => x.product.id === movers[0].product.id).key)}">Voir le produit</a></div>` : ""}
            <p class="muted" style="font-size:12.5px">Ces suggestions ne sont pas des commandes : Horizon ne passe aucune commande à votre place.</p>
          </div></section>
      </div>`;
    wireFilters(page);
    $$("[data-view]", page).forEach((b) => b.addEventListener("click", () => { st.view = b.dataset.view; render(); }));
    if (st.view === "chart") salesChart($("#c-main", page), rs, st.unit, { title: `Ventes et prévision en ${UNAME[st.unit]}` });
    else $("#t-main", page).innerHTML = tableOf(C.daily(rs, st.unit, st.period, st.horizon), st.unit, st.period);
    wireKeys(page);
    $$("[data-prod]", page).forEach((tr) => {
      const go = () => { const x = rs.find((s) => s.product.id === tr.dataset.prod); if (x) location.hash = `#produit/${encodeURIComponent(x.key)}`; };
      tr.addEventListener("click", go); tr.addEventListener("keydown", (e) => { if (e.key === "Enter") go(); });
    });
  }

  // ------------------------------------------------------------------ D2 Analyse commerciale
  function analyse(page) {
    if (stateScreen(page, "Analyses")) return;
    const rs = rows(), us = units(rs);
    if (!us.includes(st.unit)) st.unit = us[0] || "pièce";
    const bp = C.byProduct(rs, st.period);
    const groups = us.map((u) => ({ u, items: bp.filter((e) => e.product.unit === u).sort((a, b) => b.cur - a.cur) }));
    // carte thermique : jour de semaine × semaine (unité choisie), 8 dernières semaines
    const ur = rs.filter((x) => x.product.unit === st.unit);
    const W = 8, grid = [];
    let hmax = 0;
    for (let w = W; w >= 1; w--) {
      const col = [];
      for (let d = 0; d < 7; d++) {
        const k = -7 * w + d; // lundi de la semaine w (REF est un lundi)
        const v = sum(ur.map((x) => x.hist[H.HIST + k]));
        col.push({ k, v }); hmax = Math.max(hmax, v);
      }
      grid.push(col);
    }
    const shade = (v) => `color-mix(in srgb, var(--blue) ${Math.round(12 + 78 * (v / (hmax || 1)))}%, var(--surface))`;
    const cats = H.CATS.map((c) => ({ c, by: us.map((u) => ({ u, ...C.compare(rs.filter((x) => x.product.cat === c), u, st.period) })).filter((r) => r.cur || r.prev) }));
    page.innerHTML = `
      ${crumb([["Piloter", "#accueil"], ["Analyses"]])}
      <div class="head"><div><h1>Analyse commerciale</h1><p>${esc(scopeText())} · ${st.period} derniers jours comparés aux ${st.period} jours précédents</p></div>
        ${filtersHtml({ unit: true })}</div>
      ${stateBanner()}
      <div class="grid g-hero">
        <section class="panel" aria-labelledby="h-prod"><header><div><h2 id="h-prod">Ventes par produit</h2><p>Barre pleine : ${st.period} derniers jours · trait gris : période précédente · un groupe par unité</p></div></header>
          <div class="body">${groups.map((g) => {
            const mx = Math.max(1, ...g.items.map((e) => Math.max(e.cur, e.prev)));
            return `<p class="unit-h">En ${UNAME[g.u]}</p>${g.items.map((e) => `<button class="hbar" type="button" data-prod="${esc(e.product.id)}" aria-label="${esc(e.product.name)} : ${fmt(e.cur, g.u)}, ${relPct(e.delta)} vs période précédente">
              <span class="nm">${esc(e.product.name)}</span><span class="track"><span class="b1" style="width:${(e.cur / mx) * 100}%"></span><span class="b0" style="width:${(e.prev / mx) * 100}%"></span></span>
              <span class="num" style="font-size:12.5px">${fmt(e.cur, g.u)} <span class="delta ${deltaCls(e.delta)}">${relPct(e.delta)}</span></span></button>`).join("")}`;
          }).join("")}</div></section>
        <section class="panel" aria-labelledby="h-cat"><header><div><h2 id="h-cat">Tendances par rayon</h2><p>Variation relative ; quantités par unité</p></div></header>
          <div class="body"><div class="tw"><table class="t"><thead><tr><th>Rayon</th><th class="r">Ventes</th><th class="r">Variation</th></tr></thead><tbody>
          ${cats.map((c) => c.by.map((r, i) => `<tr><td>${i ? "" : esc(c.c)}</td><td class="r">${fmt(r.cur, r.u)}</td><td class="r"><span class="delta ${deltaCls(r.delta)}">${relPct(r.delta)}</span></td></tr>`).join("")).join("")}
          </tbody></table></div></div></section>
      </div>
      <div class="grid g-2">
        <section class="panel" aria-labelledby="h-heat"><header><div><h2 id="h-heat">Rythme de la semaine</h2><p>Ventes en ${UNAME[st.unit]} par jour, 8 dernières semaines · plus foncé = plus de ventes</p></div></header>
          <div class="body"><div class="heat" style="grid-template-columns:54px repeat(${W},minmax(0,1fr))" role="table" aria-label="Carte thermique des ventes">
            <span></span>${grid.map((col) => `<span class="lab" style="justify-content:center">${dfmt(col[0].k, { day: "numeric", month: "numeric" })}</span>`).join("")}
            ${["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."].map((dn, d) => `<span class="lab">${dn}</span>${grid.map((col) => `<span class="c" tabindex="0" style="background:${shade(col[d].v)}" title="${esc(dayName(col[d].k))} : ${fmt(col[d].v, st.unit)}">${C.nf(0).format(col[d].v)}</span>`).join("")}`).join("")}
          </div><p class="muted" style="font-size:12.5px;margin-top:8px">Survolez ou parcourez une case au clavier pour sa valeur exacte.</p></div></section>
        <section class="panel" aria-labelledby="h-cmp"><header><div><h2 id="h-cmp">Comparaison de périodes</h2><p>Ventes quotidiennes en ${UNAME[st.unit]}, période courante et précédente superposées</p></div></header>
          <div class="body"><div id="c-cmp"></div></div></section>
      </div>`;
    wireFilters(page);
    const p = st.period, cur = [], prev = [];
    for (let i = H.HIST - p; i < H.HIST; i++) { cur.push(sum(ur.map((x) => x.hist[i]))); prev.push(sum(ur.map((x) => x.hist[i - p]))); }
    D.line($("#c-cmp", page), { n: p, height: 230, title: "Comparaison de périodes",
      series: [{ id: "cur", label: `${p} derniers jours`, cls: "hist", sw: "blue", values: cur }, { id: "prev", label: "Période précédente", cls: "prev", sw: "grey", values: prev }],
      fmt: (v) => fmt(v, st.unit), fmtAxis: (v) => C.nf(0).format(v), xLabel: (i) => `${dayName(i - p)} / ${dfmt(i - 2 * p)}`,
      xTick: (i) => (H.dateOf(i - p).getUTCDay() === 1 ? dfmt(i - p) : null) });
    $$("[data-prod]", page).forEach((b) => b.addEventListener("click", () => {
      const x = rs.find((s) => s.product.id === b.dataset.prod); if (x) location.hash = `#produit/${encodeURIComponent(x.key)}`;
    }));
  }

  // ------------------------------------------------------------------ D3 Prévisions et incertitude
  function previsions(page, focusFiab = false) {
    if (stateScreen(page, "Prévisions")) return;
    const rs = rows(), us = units(rs);
    if (!us.includes(st.unit)) st.unit = us[0] || "pièce";
    const prods = [...new Map(rs.filter((x) => x.product.unit === st.unit).map((x) => [x.product.id, x.product])).values()];
    if (st.product && !prods.some((p) => p.id === st.product)) st.product = "";
    const sel = st.product ? rs.filter((x) => x.product.id === st.product) : rs;
    const fiab = [...new Map(rs.map((x) => [x.product.id, x])).values()].map((x) => {
      const all = rs.filter((s) => s.product.id === x.product.id);
      const w = median(all.map((s) => s.wape));
      return { p: x.product, w, irr: all.some((s) => s.intermittent), key: all[0].key };
    }).sort((a, b) => (a.w ?? 9) - (b.w ?? 9));
    const word = (w) => (w == null ? ["grey", "non mesurée"] : w < 0.15 ? ["green", "bonne"] : w < 0.3 ? ["blue", "correcte"] : w < 0.6 ? ["amber", "faible"] : ["red", "insuffisante"]);
    page.innerHTML = `
      ${crumb([["Prévoir", "#previsions"], [focusFiab ? "Fiabilité" : "Prévisions"]])}
      <div class="head"><div><h1>${focusFiab ? "Fiabilité des prévisions" : "Prévisions et incertitude"}</h1><p>${esc(scopeText())} · prévision du ${dfmt(0)} au ${dfmt(st.horizon - 1)}</p></div>
        ${filtersHtml({ period: true, unit: true, horizon: true })}</div>
      ${stateBanner()}
      <section class="panel" aria-labelledby="h-fc"><header><div><h2 id="h-fc">${st.product ? esc(prods.find((p) => p.id === st.product)?.name || "") : `Tous les produits en ${UNAME[st.unit]}`}</h2>
        <p>Historique en bleu, prévision en orange pointillé${bandAllowed() ? ", zone orange claire quand une fourchette existe" : ""}.</p></div>
        <div class="filters"><label class="sr" for="f-prod">Produit</label><select class="sel" id="f-prod"><option value="">Tous les produits (${UNAME[st.unit]})</option>
          ${prods.map((p) => `<option value="${esc(p.id)}" ${st.product === p.id ? "selected" : ""}>${esc(p.name)}</option>`).join("")}</select>
          <div class="seg" role="group" aria-label="Affichage"><button type="button" data-view="chart" aria-pressed="${st.view === "chart"}">Graphique</button><button type="button" data-view="table" aria-pressed="${st.view === "table"}">Tableau</button></div></div></header>
        <div class="body"><div id="c-fc" data-height="300" ${st.view === "table" ? "hidden" : ""}></div><div id="t-fc" ${st.view === "chart" ? "hidden" : ""}></div>
          <div id="band-note" style="margin-top:12px"></div></div></section>
      <section class="panel" id="fiabilite" aria-labelledby="h-fiab"><header><div><h2 id="h-fiab">Fiabilité par produit</h2><p>Écart habituel entre prévision et ventes, mesuré sur les 8 dernières semaines (illustration)</p></div></header>
        <div class="body"><div class="tw"><table class="t stack"><thead><tr><th>Produit</th><th>Fiabilité</th><th class="r">Écart habituel</th><th>Lecture</th></tr></thead><tbody>
        ${fiab.map((f) => { const [c, w] = word(f.w); return `<tr class="click" tabindex="0" data-key="${esc(f.key)}"><td>${esc(f.p.name)}</td><td><span class="pill ${c}">${w}</span></td><td class="r">${f.w == null ? "—" : `± ${C.nf(0).format(f.w * 100)} %`}</td><td class="muted" style="font-size:12.5px">${f.irr ? "Ventes irrégulières : raisonnez à la semaine." : f.w != null && f.w < 0.3 ? "Utilisable jour par jour." : "Plutôt à la semaine."}</td></tr>`; }).join("")}
        </tbody></table></div>${st.mode === "expert" ? `<p class="muted" style="font-size:12.5px;margin-top:8px">Méthode du prototype : moyenne des 8 derniers mêmes jours de semaine ; écart = WAPE rétrospectif d'une prévision naïve à 7 jours. Ce n'est pas le moteur Horizon.</p>` : ""}</div></section>`;
    wireFilters(page);
    $("#f-prod", page).addEventListener("change", (e) => { st.product = e.target.value; render(); });
    $$("[data-view]", page).forEach((b) => b.addEventListener("click", () => { st.view = b.dataset.view; render(); }));
    const title = `Prévision ${st.product ? "du produit" : "de l'ensemble"} en ${UNAME[st.unit]}`;
    let band = null;
    if (st.view === "chart") band = salesChart($("#c-fc", page), sel, st.unit, { title }).band;
    else { const d = C.daily(sel, st.unit, st.period, st.horizon); band = d.band && bandAllowed(); $("#t-fc", page).innerHTML = tableOf(d, st.unit, st.period); }
    $("#band-note", page).innerHTML = band
      ? `<div class="note info">${ic("info")}<div><b>Lire la fourchette.</b> Niveau nominal 80 % : la zone vise à contenir les ventes 8 jours sur 10. ${st.mode === "expert" ? "Couverture observée au test : non mesurée dans ce prototype (données synthétiques) ; effectif et horizon d'étalonnage s'afficheront ici." : "Ce n'est pas une garantie : la couverture réellement observée est affichée quand elle a été mesurée."}</div></div>`
      : `<div class="note">${ic("info")}<div><b>Pas de fourchette.</b> ${esc(bandMotif(sel, st.unit))} Aucune zone d'incertitude n'est dessinée et aucune probabilité n'est annoncée.</div></div>`;
    wireKeys($("#fiabilite", page));
    $$("#fiabilite tr[data-key]", page).forEach((tr) => tr.addEventListener("keydown", (e) => { if (e.key === "Enter") tr.click(); }));
    if (focusFiab) $("#fiabilite", page).scrollIntoView({ block: "start" });
  }

  // ------------------------------------------------------------------ D4 Stocks et priorités
  function stocks(page) {
    if (stateScreen(page, "Inventaire et priorités")) return;
    const rs = rows();
    const groups = C.priorities(rs).filter((g) => g.rows.length);
    // calendrier des ruptures projetées (14 jours) : premier jour sans stock, sans commande nouvelle
    const days = Array.from({ length: 14 }, (_, k) => ({ k, out: [], rec: [] }));
    for (const x of rs) {
      if (x.onHand == null) continue;
      const s = C.simulate(x, 0);
      if (s.firstOut != null && s.firstOut < 14) days[s.firstOut].out.push(x);
      if (x.transit && x.lead < 14) days[x.lead].rec.push(x);
    }
    const startPad = (H.dateOf(0).getUTCDay() + 6) % 7;
    page.innerHTML = `
      ${crumb([["Approvisionner", "#stocks"], ["Inventaire et priorités"]])}
      <div class="head"><div><h1>Inventaire et priorités</h1><p>${esc(scopeText())} · situation au ${dfmt(0, { day: "numeric", month: "long" })} (stocks synthétiques)</p></div>
        ${filtersHtml({ period: false })}</div>
      ${stateBanner()}
      <div class="grid g-hero">
        <section class="panel" aria-labelledby="h-q"><header><div><h2 id="h-q">File de travail</h2><p>Regroupée par situation, la plus urgente en premier. Chaque ligne ouvre la fiche du produit.</p></div></header>
          ${groups.map((g) => { const [c, l] = SIT[g.situation]; return `<details ${H.PRIORITY.indexOf(g.situation) <= 3 ? "open" : ""} style="border-top:1px solid var(--line)">
            <summary style="padding:10px 18px;cursor:pointer;display:flex;gap:10px;align-items:center"><span class="pill ${c}">${esc(l)}</span><span class="muted">${g.rows.length} produit${g.rows.length > 1 ? "s" : ""}</span></summary>
            <div class="queue">${g.rows.slice(0, 12).map(queueItem).join("")}</div>${g.rows.length > 12 ? `<p class="muted" style="padding:6px 18px 12px;font-size:12.5px">${g.rows.length - 12} autres : affinez avec les filtres ou la recherche.</p>` : ""}</details>`; }).join("")}
        </section>
        <section class="panel" aria-labelledby="h-cal"><header><div><h2 id="h-cal">Calendrier des ruptures</h2><p>Premier jour sans stock projeté si rien n'est commandé ; réceptions déjà prévues en bleu</p></div></header>
          <div class="body"><div class="cal" role="grid" aria-label="Ruptures projetées sur 14 jours">
            ${["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."].map((d) => `<span class="muted" style="font-size:11.5px;text-align:center">${d}</span>`).join("")}
            ${Array(startPad).fill('<span></span>').join("")}
            ${days.map((d) => `<div class="d ${d.k === 0 ? "today" : ""}" role="gridcell" aria-label="${esc(dayName(d.k))} : ${d.out.length} rupture(s), ${d.rec.length} réception(s)"><b>${dfmt(d.k, { day: "numeric" })}</b>
              ${d.out.slice(0, 2).map((x) => `<button class="ev" type="button" data-key="${esc(x.key)}" title="${esc(x.product.name)} — ${esc(x.store.name)}">${esc(x.product.name.split(" ")[0])}</button>`).join("")}
              ${d.out.length > 2 ? `<span class="muted">+${d.out.length - 2}</span>` : ""}${d.rec.length ? `<span class="ev rec">${d.rec.length} récept.</span>` : ""}</div>`).join("")}
          </div><p class="muted" style="font-size:12.5px;margin-top:10px">Projection = stock actuel + réceptions prévues − ventes prévues. Elle ne tient pas compte des commandes que vous passerez.</p></div></section>
      </div>`;
    wireFilters(page);
    wireKeys(page);
  }

  // ------------------------------------------------------------------ D5 Fiche produit et simulation
  function produit(page, key) {
    const x = H.series.find((s) => s.key === key);
    if (!x) {
      page.innerHTML = `${crumb([["Approvisionner", "#stocks"], ["Produit"]])}<section class="panel"><div class="state"><div class="ill err">${ic("alert")}</div>
        <h1>Produit introuvable</h1><p>Ce produit n'existe pas dans cet espace ou n'est plus accessible. Aucune donnée d'un autre espace n'est affichée.</p><a class="btn pri" href="#stocks">Retour aux priorités</a></div></section>`;
      return;
    }
    const u = x.product.unit, pack = x.product.pack || 1;
    const [col, sitLabel] = SIT[x.situation];
    const lvl = C.LEVEL[st.demo === "conditionnelle" && x.level === "A" ? "B" : x.level];
    const lvlKey = st.demo === "conditionnelle" && x.level === "A" ? "B" : x.level;
    const others = H.series.filter((s) => s.product.id === x.product.id && s.key !== x.key);
    const stepMax = Math.max(pack * 10, Math.ceil(((x.qty || 0) * 2.5 || sum(x.fc.slice(0, 14))) / pack) * pack);
    let qty = x.qty || 0;
    page.innerHTML = `
      ${crumb([["Approvisionner", "#stocks"], ["Inventaire et priorités", "#stocks"], [x.product.name]])}
      <div class="head"><div><h1>${esc(x.product.name)}</h1><p>${esc(x.store.name)} · ${esc(x.product.cat)} · vendu en ${UNAME[u]}${pack > 1 ? ` · colis de ${pack}` : ""}</p></div>
        <div class="filters">${others.length ? `<label class="sr" for="f-other">Autre magasin</label><select class="sel" id="f-other"><option value="">Voir dans un autre magasin…</option>${others.map((o) => `<option value="${esc(o.key)}">${esc(o.store.name)}</option>`).join("")}</select>` : ""}
          <a class="btn" href="#previsions">${ic("forecast")}Prévisions</a></div></div>
      ${stateBanner()}
      <dl class="facts" aria-label="Situation">
        <div><dt>Situation</dt><dd><span class="pill ${col}">${esc(sitLabel)}</span></dd></div>
        <div><dt>Stock relevé</dt><dd>${x.onHand == null ? "inconnu" : fmt(x.onHand, u)}</dd></div>
        <div><dt>Couverture</dt><dd>${x.cover == null ? "—" : `${x.cover} jour${x.cover > 1 ? "s" : ""}`}</dd></div>
        <div><dt>Délai de réception</dt><dd>${x.lead} jours</dd></div>
        <div><dt>En transit</dt><dd>${x.transit ? fmt(x.transit, u) : "rien"}</dd></div>
      </dl>
      <div class="grid g-hero">
        <section class="panel" aria-labelledby="h-pfc"><header><div><h2 id="h-pfc">Ventes et prévision</h2><p>${st.period} jours observés, ${st.horizon} jours prévus</p></div></header>
          <div class="body"><div id="c-pfc" data-height="240"></div></div></section>
        <section class="panel" aria-labelledby="h-rec"><header><div><h2 id="h-rec">Recommandation</h2><p><span class="lvl">${esc(lvl.label)}</span></p></div></header>
          <div class="body" style="display:grid;gap:10px">
            <p class="explain">${esc(lvlKey === "B" && x.level === "A" ? "Mode démonstration : cette quantité est présentée comme une simulation à confirmer." : x.reason)}</p>
            <p style="font-size:13px;color:var(--ink-2)">${esc(lvl.help)}</p>
            ${x.qty != null && lvlKey !== "C" ? `<p><b style="font-size:20px">${fmt(x.qty, u)}</b> <span class="muted">${lvlKey === "A" ? "quantité calculée" : "quantité simulée sous hypothèses"} pour couvrir ${x.lead} jours de délai + 7 jours</span></p>` : `<p class="muted">Aucune quantité proposée.</p>`}
            ${st.mode === "expert" ? `<p class="muted" style="font-size:12.5px">Besoin = prévision sur délai + 7 j ; quantité = besoin − stock − transit, arrondie au colis supérieur (${pack || 1}). Illustration, pas le moteur M05.</p>` : ""}
          </div></section>
      </div>
      <section class="panel" aria-labelledby="h-sim"><header><div><h2 id="h-sim">Simuler une commande</h2><p>Stock projeté jour par jour si vous commandez aujourd'hui (réception dans ${x.lead} jours). Simulation : rien n'est commandé.</p></div></header>
        <div class="body">${x.onHand == null ? `<div class="note warn">${ic("alert")}<div><b>Simulation impossible.</b> Le stock actuel est inconnu : relevez-le pour projeter la couverture.</div></div>` : `
          <div class="sim-box"><label for="sim-q"><b>Quantité simulée :</b> <output id="sim-o" for="sim-q"></output></label>
            <input id="sim-q" type="range" min="0" max="${stepMax}" step="${pack || 1}" value="${qty}">
            <p id="sim-r" aria-live="polite" style="font-size:13.5px"></p></div>
          <div id="c-sim" data-height="220" style="margin-top:8px"></div>`}</div></section>`;
    $("#f-other", page)?.addEventListener("change", (e) => { if (e.target.value) location.hash = `#produit/${encodeURIComponent(e.target.value)}`; });
    salesChart($("#c-pfc", page), [x], u, { title: `Ventes et prévision de ${x.product.name}` });
    if (x.onHand != null) {
      const base = C.simulate(x, 0);
      const draw = () => {
        const s = C.simulate(x, qty);
        $("#sim-o", page).textContent = fmt(qty, u);
        const fo = (r) => (r.firstOut == null ? `aucune rupture sur ${H.FUT} jours` : `rupture le ${dayName(r.firstOut)}`);
        $("#sim-r", page).innerHTML = `Sans commande : <b>${fo(base)}</b>. Avec ${fmt(qty, u)} : <b style="color:var(--green)">${fo(s)}</b>. <span class="muted">Projection illustrative fondée sur la prévision, sans marge ni coût.</span>`;
        D.line($("#c-sim", page), { n: H.FUT, height: 220, title: "Stock projeté", today: 0,
          series: [{ id: "base", label: "Stock sans commande", cls: "prev", sw: "grey", values: base.stock },
            { id: "sim", label: `Stock avec ${fmt(qty, u)}`, cls: "sim", sw: "green", values: s.stock }],
          fmt: (v) => fmt(v, u), fmtAxis: (v) => C.nf(0).format(v), xLabel: (i) => dayName(i), xTick: (i) => (H.dateOf(i).getUTCDay() === 1 ? dfmt(i) : null) });
      };
      $("#sim-q", page).addEventListener("input", (e) => { qty = +e.target.value; draw(); });
      draw();
    }
  }

  // ------------------------------------------------------------------ coque : thème, mode, recherche, menus
  function setTheme(t) {
    document.documentElement.dataset.theme = t;
    const b = $("#theme");
    b.setAttribute("aria-pressed", String(t === "dark"));
    b.setAttribute("aria-label", t === "dark" ? "Thème clair" : "Thème sombre");
    b.innerHTML = ic(t === "dark" ? "sun" : "moon");
    try { localStorage.setItem("hz-proto-theme", t); } catch { /* fichier local */ }
  }
  function setMode(m) {
    st.mode = m;
    $$("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === m)));
    render();
  }
  function popover(btn, html) {
    closePops();
    const p = document.createElement("div");
    p.className = "pop"; p.setAttribute("role", "dialog"); p.innerHTML = html;
    btn.parentElement.appendChild(p); btn.setAttribute("aria-expanded", "true");
    p.querySelector("button, a")?.focus();
    p.addEventListener("click", (e) => { if (e.target.closest("a,[data-close]")) closePops(); });
  }
  function closePops() {
    $$(".pop").forEach((p) => p.remove());
    $$("[aria-haspopup][aria-expanded=true]").forEach((b) => b.setAttribute("aria-expanded", "false"));
  }
  function search() {
    const inp = $("#q"), box = $("#results");
    let items = [], sel = -1;
    const draw = () => {
      const q = inp.value.trim().toLowerCase();
      if (!q) { box.hidden = true; inp.setAttribute("aria-expanded", "false"); return; }
      items = H.series.filter((x) => `${x.product.name} ${x.product.id} ${x.store.name} ${x.product.cat}`.toLowerCase().includes(q)).slice(0, 8);
      box.innerHTML = items.length ? items.map((x, i) => `<button type="button" role="option" id="r-${i}" aria-selected="${i === sel}" data-key="${esc(x.key)}">${ic("box")}<span>${esc(x.product.name)}</span><small>${esc(x.store.name)}</small></button>`).join("")
        : `<p class="muted" style="padding:8px 10px">Aucun produit ni magasin ne correspond à « ${esc(inp.value)} ».</p>`;
      box.hidden = false; inp.setAttribute("aria-expanded", "true");
      $$("[data-key]", box).forEach((b) => b.addEventListener("mousedown", (e) => { e.preventDefault(); go(b.dataset.key); }));
    };
    const go = (k) => { inp.value = ""; box.hidden = true; inp.blur(); location.hash = `#produit/${encodeURIComponent(k)}`; };
    inp.addEventListener("input", () => { sel = -1; draw(); });
    inp.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); if (!items.length) return; sel = (sel + (e.key === "ArrowDown" ? 1 : items.length - 1)) % items.length; draw(); inp.setAttribute("aria-activedescendant", `r-${sel}`); }
      if (e.key === "Enter" && items.length) go(items[Math.max(0, sel)].key);
      if (e.key === "Escape") { inp.value = ""; draw(); }
    });
    inp.addEventListener("blur", () => setTimeout(() => { box.hidden = true; }, 120));
  }

  const ROUTES = { accueil, analyse, previsions, fiabilite: (p) => previsions(p, true), stocks, produit };
  function render() {
    const [r0, arg] = location.hash.replace(/^#\/?/, "").split("/");
    const route = ROUTES[r0] ? r0 : "accueil";
    renderNav(route === "produit" ? "stocks" : route);
    openMenu(false);
    const page = $("#page");
    page.querySelectorAll(".chart").forEach((c) => c._dispose?.());
    ROUTES[route](page, decodeURIComponent(arg || ""));
    $$("[data-demo]", page).forEach((b) => b.addEventListener("click", () => { st.demo = b.dataset.demo; $("#demo-state").value = st.demo; render(); }));
    document.title = `${page.querySelector("h1")?.textContent || "Horizon"} — Horizon (prototype D)`;
  }
  let lastRoute = null;
  addEventListener("hashchange", () => {
    render();
    const r = location.hash.split("/")[0];
    if (r !== lastRoute) { scrollTo(0, 0); $("#page").focus({ preventScroll: true }); }
    lastRoute = r;
  });

  // initialisation
  let t = "light";
  try { t = localStorage.getItem("hz-proto-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"); } catch { /* local */ }
  const qs = new URLSearchParams(location.search);
  if (qs.get("theme")) t = qs.get("theme");
  if (qs.get("state")) st.demo = qs.get("state");
  if (qs.get("mode")) st.mode = qs.get("mode");
  setTheme(t);
  $$("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === st.mode)));
  $("#demo-state").value = st.demo;
  $("#theme").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
  $$("[data-mode]").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $("#demo-state").addEventListener("change", (e) => { st.demo = e.target.value; render(); });
  $("#collapse").addEventListener("click", () => {
    const on = $("#app").classList.toggle("collapsed");
    $("#collapse").setAttribute("aria-expanded", String(!on));
    $("#collapse .lbl").textContent = on ? "Déplier le menu" : "Réduire le menu";
  });
  const mq = matchMedia("(max-width: 860px)");
  const syncMenu = () => { $("#menu").hidden = !mq.matches; };
  mq.addEventListener("change", syncMenu); syncMenu();
  $("#menu").addEventListener("click", () => openMenu(!$("#app").classList.contains("menu-open")));
  $("#app").addEventListener("click", (e) => { if ($("#app").classList.contains("menu-open") && !e.target.closest("#side, #menu, #more")) openMenu(false); });
  $("#ctxsw").addEventListener("click", (e) => popover(e.currentTarget, `<h3>Organisation et espace</h3>
    <div class="it">${ic("check")}<div><b>Épicerie Durand</b><br><span class="muted">Espace principal · rôle : analyste</span></div></div>
    <p class="muted" style="padding:6px 8px;font-size:12.5px">Une seule organisation de démonstration. Dans l'application, changer d'organisation vide les filtres, la recherche et les résultats affichés avant de charger le nouvel espace.</p>
    <button class="btn" type="button" data-close style="margin:4px 8px 8px">Fermer</button>`));
  $("#bell").addEventListener("click", (e) => {
    const rs = H.series, r = rs.filter((x) => x.situation === "Rupture actuelle"), m = rs.filter((x) => x.onHand == null);
    popover(e.currentTarget, `<h3>Notifications</h3>
      <a class="it" href="#stocks" style="text-decoration:none;color:inherit">${ic("alert")}<div><b>${r.length} rupture${r.length > 1 ? "s" : ""} en cours</b><br><span class="muted">Priorités de stock</span></div></a>
      <a class="it" href="#stocks" style="text-decoration:none;color:inherit">${ic("box")}<div><b>${m.length} relevé${m.length > 1 ? "s" : ""} de stock manquant${m.length > 1 ? "s" : ""}</b><br><span class="muted">Aucune quantité calculée sans relevé</span></div></a>
      <a class="it" href="#fiabilite" style="text-decoration:none;color:inherit">${ic("target")}<div><b>Fiabilité recalculée</b><br><span class="muted">Ventes jusqu'au ${lastDay}</span></div></a>`);
  });
  $("#me").addEventListener("click", (e) => popover(e.currentTarget, `<h3>Utilisateur de démonstration</h3>
    <div class="it">${ic("shield")}<div>Rôle : <b>analyste</b><br><span class="muted">Peut consulter, simuler et exporter ; ne peut pas supprimer.</span></div></div>
    <button class="it" type="button" data-close id="pp-theme">${ic(document.documentElement.dataset.theme === "dark" ? "sun" : "moon")}Basculer le thème</button>
    <button class="it" type="button" data-close id="pp-mode">${ic("layers")}Passer en mode ${st.mode === "simple" ? "expert" : "simple"}</button>`));
  document.addEventListener("click", (e) => {
    if (e.target.id === "pp-theme" || e.target.closest("#pp-theme")) setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
    if (e.target.id === "pp-mode" || e.target.closest("#pp-mode")) setMode(st.mode === "simple" ? "expert" : "simple");
    if (!e.target.closest(".pop, [aria-haspopup]")) closePops();
  });
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); $("#q").focus(); }
    if (e.key === "Escape") { closePops(); openMenu(false); $("#filters")?.classList.remove("open"); }
  });
  search();
  render();
})();

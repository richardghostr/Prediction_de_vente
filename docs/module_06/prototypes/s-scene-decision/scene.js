// Piste S « scène de décision » (M06-L01) : prototype isolé, données FICTIVES (scene-data.js), aucun calcul de
// projection ici. Le script lit des réponses figées, met en forme, gère le clavier, le focus et l'état d'URL.
(() => {
  "use strict";
  const S = window.SCENE;
  const $ = (id) => document.getElementById(id);
  const WD = ["samedi", "dimanche", "lundi", "mardi", "mercredi", "jeudi", "vendredi"];   // 6 juin 2026 = samedi
  const wd = (d) => WD[(d - 6) % 7];
  const unit = (n) => (Math.abs(n) === 1 ? S.unit[0] : S.unit[1]);
  const DATES = [15, 17, 19];
  const TAG = { 15: "prévu", 17: "+2 jours", 19: "+4 jours" };
  const MAX = 48;

  const ROWS = [
    { id: "lait", name: "Lait demi-écrémé · 1 L", rayon: "Frais", motif: "rupture", why: "Rupture prévue avant la prochaine réception", risk: "15 juin", order: 15 },
    { id: "cafe", name: "Café en grains · 250 g", rayon: "Épicerie", motif: "reception", why: "Réception du 15 non confirmée", risk: "16 juin si retard", order: 16, open: true },
    { id: "eau", name: "Eau gazeuse · pack 6 × 1 L", rayon: "Boissons", motif: "rupture", why: "Rupture prévue avant réception", risk: "18 juin", order: 18 },
    { id: "farine", name: "Farine T55 · 1 kg", rayon: "Épicerie", motif: "donnees", why: "Fourchette indisponible : historique trop court", risk: "aucune date", order: 97 },
    { id: "pommes", name: "Pommes Gala · vrac, kg", rayon: "Fruits et légumes", motif: "surstock", why: "Stock relevé ≈ 9 jours de demande prévue", risk: "aucune rupture prévue", order: 98 },
    { id: "yaourt", name: "Yaourt nature · 4 × 125 g", rayon: "Frais", motif: "donnees", why: "Relevé du 12 absent : stock inconnu", risk: "date inconnue", order: 99 },
  ];

  const st = { screen: "list", rayon: "", motif: "", rec: S.planned, sel: null, focusDay: 12 };

  // ---- Thème (mémorisé localement ; ?theme= pour les captures) ----
  const params = new URLSearchParams(location.search);
  const setTheme = (t) => {
    document.documentElement.dataset.theme = t;
    $("theme").setAttribute("aria-pressed", String(t === "dark"));
    $("theme").textContent = "Thème sombre";   // libellé fixe : l'état est porté par aria-pressed
    try { localStorage.setItem("hz-scene-theme", t); } catch { /* stockage indisponible : thème non mémorisé */ }
  };
  let theme = params.get("theme");
  if (!theme) { try { theme = localStorage.getItem("hz-scene-theme"); } catch { theme = null; } }
  setTheme(theme === "dark" ? "dark" : "light");
  $("theme").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));

  // ---- État d'URL : la liste et ses filtres sont retrouvés à la fermeture ----
  function readHash() {
    const [path, q] = location.hash.replace(/^#\/?/, "").split("?");
    const p = new URLSearchParams(q || "");
    st.rayon = p.get("rayon") || ""; st.motif = p.get("motif") || "";
    st.screen = path === "produit/cafe" ? "product" : "list";
  }
  function writeHash(screen) {
    const p = new URLSearchParams();
    if (st.rayon) p.set("rayon", st.rayon);
    if (st.motif) p.set("motif", st.motif);
    const q = p.toString();
    const h = `#/${screen === "product" ? "produit/cafe" : "liste"}${q ? "?" + q : ""}`;
    if (location.hash !== h) history.pushState(null, "", h);
  }

  // ---- Liste ----
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  function renderList() {
    $("f-rayon").value = st.rayon; $("f-motif").value = st.motif;
    const rows = ROWS.filter((r) => (!st.rayon || r.rayon === st.rayon) && (!st.motif || r.motif === st.motif))
      .sort((a, b) => a.order - b.order);
    $("count").textContent = rows.length ? `${rows.length} produit${rows.length > 1 ? "s" : ""} sur ${ROWS.length}` : "Aucun produit pour ces filtres.";
    $("rows").innerHTML = rows.map((r) => {
      const inner = `<span class="row-name">${esc(r.name)}</span><span class="row-where">${esc(r.rayon)} · Boutique République</span>`
        + `<span class="row-why">${esc(r.why)} · <span class="row-date">${esc(r.risk)}</span></span>`;
      return r.open
        ? `<li><button type="button" class="row" data-id="${r.id}" aria-current="${st.screen === "product"}">${inner}</button></li>`
        : `<li><div class="row off">${inner}<span class="row-proto">Scène non détaillée dans ce prototype</span></div></li>`;
    }).join("");
  }
  const onFilter = () => { st.rayon = $("f-rayon").value; st.motif = $("f-motif").value; writeHash(st.screen); renderList(); };
  $("f-rayon").addEventListener("change", onFilter);
  $("f-motif").addEventListener("change", onFilter);
  $("rows").addEventListener("click", (e) => { const b = e.target.closest("button.row"); if (b) openProduct(true); });

  function openProduct(user) {
    st.screen = "product"; st.rec = S.planned; st.sel = null;
    if (user) writeHash("product");
    show(); if (user) $("close").focus();
  }
  function closeProduct() {
    st.screen = "list"; writeHash("list"); show();
    const row = document.querySelector('button.row[data-id="cafe"]');
    (row || $("f-rayon")).focus();   // focus restauré sur la ligne d'origine, sinon sur les filtres
  }
  $("close").addEventListener("click", closeProduct);

  function show() {
    $("work").dataset.screen = st.screen;
    $("product").hidden = st.screen !== "product";
    $("empty-scene").hidden = st.screen === "product";
    renderList();
    if (st.screen === "product") { renderSeg(); renderScene(); }
  }

  // ---- Commande de scénario : groupe radio, flèches, focus itinérant ----
  function renderSeg() {
    $("seg").innerHTML = DATES.map((d) => `<button type="button" role="radio" data-d="${d}" aria-checked="${d === st.rec}" tabindex="${d === st.rec ? 0 : -1}">`
      + `${d} juin<span class="tag">${TAG[d]}</span></button>`).join("");
  }
  function setRec(d, focus) {
    if (d === st.rec) return;
    st.rec = d;
    for (const b of $("seg").children) { const on = +b.dataset.d === d; b.setAttribute("aria-checked", on); b.tabIndex = on ? 0 : -1; if (on && focus) b.focus(); }
    renderScene();
  }
  $("seg").addEventListener("click", (e) => { const b = e.target.closest("button[data-d]"); if (b) setRec(+b.dataset.d, true); });
  $("seg").addEventListener("keydown", (e) => {
    const i = DATES.indexOf(st.rec);
    const k = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (k) { e.preventDefault(); setRec(DATES[(i + k + DATES.length) % DATES.length], true); }
  });
  $("reset").addEventListener("click", () => { setRec(S.planned, false); $("seg").querySelector('[aria-checked="true"]').focus(); });

  // ---- Scène ----
  const plan = () => S.scenarios[String(S.planned)];
  const cur = () => S.scenarios[String(st.rec)];
  const days = () => [...S.history, ...cur()];
  function geometry() {
    const cs = getComputedStyle(document.querySelector(".plot-wrap"));
    return { up: parseFloat(cs.getPropertyValue("--up")), down: parseFloat(cs.getPropertyValue("--down")) };
  }

  function buildPlot() {
    $("plot").innerHTML = days().map((x) => `<button type="button" class="day" data-d="${x.d}" tabindex="-1" aria-pressed="false">`
      + `<span class="up">${x.d === 13 ? '<span class="today-tag">13 juin · aujourd’hui</span>' : ""}<span class="lbl"></span><span class="fill"></span></span>`
      + `<span class="down"><span class="lost none"></span></span>`
      + `<span class="dlabel">${x.d}<span class="wd">${wd(x.d).slice(0, 3)}</span><span class="chg-dot"></span></span></button>`).join("");
  }

  function renderScene() {
    if (!$("plot").children.length) buildPlot();
    const g = geometry(), perUnit = g.up / MAX, P = plan(), simulating = st.rec !== S.planned;
    const byD = Object.fromEntries(P.map((x) => [x.d, x]));
    for (const x of days()) {
      const el = $("plot").querySelector(`[data-d="${x.d}"]`);
      const proj = x.kind === "projected", p = byD[x.d];
      const changed = proj && simulating && (p.evening !== x.evening || p.lost !== x.lost);
      el.className = "day " + [x.kind, proj ? (simulating ? "proj-sim" : "proj-plan") : "", changed ? "changed ghost-plan" : "",
        proj && x.received ? "rec" : "", x.d === 13 ? "today" : ""].filter(Boolean).join(" ");
      el.tabIndex = x.d === st.focusDay ? 0 : -1;
      el.setAttribute("aria-pressed", String(st.sel === x.d));
      const fill = el.querySelector(".fill"), lost = el.querySelector(".lost"), lbl = el.querySelector(".lbl");
      const h = x.kind === "unknown" ? 0 : x.evening;
      fill.style.setProperty("--h", `${(h / MAX) * 100}%`);
      if (changed) el.style.setProperty("--g", `${(p.evening / MAX) * 100}%`); else el.style.removeProperty("--g");
      const lv = proj ? x.lost : 0;
      lost.classList.toggle("none", !lv);
      lost.style.setProperty("--h", `${Math.min(100, (lv * perUnit / g.down) * 100)}%`);
      let tick = el.querySelector(".zero-tick");
      if (x.evening === 0 && !tick) { tick = document.createElement("span"); tick.className = "zero-tick"; el.querySelector(".up").append(tick); }
      if (x.evening !== 0 && tick) tick.remove();
      const showLbl = x.d === 7 || x.d === 12 || x.d === 22 || x.evening === 0 || (proj && x.received) || x.d === st.sel;
      lbl.textContent = x.kind === "unknown" ? "" : x.kind === "closed" ? "fermé" : String(x.evening);
      lbl.classList.toggle("hide", !showLbl && x.kind !== "closed");
      el.setAttribute("aria-label", ariaDay(x));
    }
    const C = cur(), lostDays = C.filter((x) => x.lost), totalLost = lostDays.reduce((a, x) => a + x.lost, 0);
    const zeroNoLoss = C.filter((x) => x.evening === 0 && !x.lost && x.d < 22);
    const v = $("verdict");
    v.classList.toggle("is-loss", totalLost > 0);
    v.innerHTML = totalLost
      ? `Réception le ${st.rec} juin : <span class="num">${totalLost}</span> ventes potentielles perdues, les ${lostDays.map((x) => x.d).join(" et ")} juin.`
      : zeroNoLoss.length
        ? `Réception le ${st.rec} juin : juste suffisant. Stock à 0 le ${zeroNoLoss[0].d} au soir, sans vente perdue.`
        : `Réception le ${st.rec} juin : aucune vente perdue jusqu’au 22.`;
    const sim = document.querySelector(".simbox");
    sim.classList.toggle("idle", !simulating);
    const end = C[C.length - 1].evening, endP = P[P.length - 1].evening;
    $("sim-text").textContent = !simulating
      ? "Choisissez le 17 ou le 19 juin pour voir l’effet d’un retard. Le passé ne bouge pas."
      : totalLost
        ? `Si les 36 paquets arrivent le ${st.rec} : ${lostDays.map((x) => `${x.lost} le ${x.d}`).join(", ")}. Stock du 22 au soir : ${end} ${unit(end)} au lieu de ${endP}. La réception ne récupère pas les ventes perdues.`
        : `Si les 36 paquets arrivent le ${st.rec} : la demande prévue reste servie, sans aucune marge le ${zeroNoLoss[0]?.d ?? "-"} au soir.`;
    $("reset").hidden = !simulating;
    placeNote(lostDays, zeroNoLoss, simulating);
    if (st.sel !== null) renderDetail(false);
  }

  // Annotation datée : relie l'effet (jours touchés) à sa cause (date de réception)
  function placeNote(lostDays, zeroNoLoss, simulating) {
    const note = $("note");
    const target = lostDays.length ? lostDays : simulating ? zeroNoLoss.slice(0, 1) : [];
    if (!target.length) { note.classList.remove("on"); return; }
    const wrap = document.querySelector(".plot-wrap").getBoundingClientRect();
    const a = $("plot").querySelector(`[data-d="${target[0].d}"]`).getBoundingClientRect();
    const b = $("plot").querySelector(`[data-d="${target[target.length - 1].d}"]`).getBoundingClientRect();
    const g = geometry(), pad = parseFloat(getComputedStyle(document.querySelector(".plot-wrap")).paddingTop);
    note.className = "note on" + (lostDays.length ? "" : " zero");
    note.style.left = `${a.left - wrap.left + 3}px`;
    note.style.width = `${b.right - a.left - 6}px`;
    note.style.top = `${pad + g.up - 46}px`;
    const span = lostDays.length > 1 ? `${lostDays[0].d}–${lostDays[lostDays.length - 1].d} juin` : `${target[0].d} juin`;
    $("note-text").textContent = lostDays.length
      ? `${span} : ${lostDays.reduce((s, x) => s + x.lost, 0)} perdues, car réception le ${st.rec}`
      : `${span} au soir : 0, réception le ${st.rec}`;
    // garde le texte dans le cadre : aligné à droite du crochet, borné aux deux bords du graphique
    const t = $("note-text"), noteLeft = a.left - wrap.left + 3, bracketW = b.right - a.left - 6;
    t.style.right = "auto"; t.style.maxWidth = `${Math.max(120, wrap.width - 8)}px`;
    const tw = t.getBoundingClientRect().width;
    const x = Math.min(Math.max(bracketW - tw, -noteLeft), wrap.width - noteLeft - tw);
    t.style.left = `${x}px`;
  }

  // ---- Jours : flèches, Entrée = détail, Échap = fermer (focus restauré) ----
  function ariaDay(x) {
    const date = `${wd(x.d)} ${x.d} juin`;
    if (x.kind === "unknown") return `${date} : relevé absent, stock inconnu`;
    if (x.kind === "closed") return `${date} : magasin fermé, stock inchangé ${x.evening}`;
    if (x.kind === "observed") return `${date} : stock relevé ${x.evening} ${unit(x.evening)}`;
    return `${date} : stock projeté ${x.evening}${x.lost ? `, ${x.lost} ventes potentielles perdues` : ""}${x.received ? `, réception de ${x.received}` : ""}`;
  }
  $("plot").addEventListener("click", (e) => { const b = e.target.closest(".day"); if (b) toggleDetail(+b.dataset.d); });
  $("plot").addEventListener("keydown", (e) => {
    const ds = days().map((x) => x.d), i = ds.indexOf(st.focusDay);
    const j = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: ds.length - 1 }[e.key];
    if (j === undefined) return;
    e.preventDefault();
    st.focusDay = ds[Math.max(0, Math.min(ds.length - 1, j))];
    for (const b of $("plot").children) b.tabIndex = +b.dataset.d === st.focusDay ? 0 : -1;
    $("plot").querySelector(`[data-d="${st.focusDay}"]`).focus();
    if (st.sel !== null && !mobile()) { st.sel = st.focusDay; renderScene(); }
  });
  const mobile = () => matchMedia("(max-width: 760px)").matches;
  function toggleDetail(d) {
    st.focusDay = d;
    st.sel = st.sel === d ? null : d;
    if (st.sel === null) return closeDetail();
    const wasHidden = $("detail").hidden;
    renderScene(); renderDetail(true, wasHidden);
  }
  function closeDetail() {
    st.sel = null; $("detail").hidden = true; renderScene();
    $("plot").querySelector(`[data-d="${st.focusDay}"]`)?.focus();
  }
  $("dt-close").addEventListener("click", closeDetail);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && st.sel !== null) { e.preventDefault(); closeDetail(); } });

  function renderDetail(opening, hiddenBefore) {
    const x = days().find((y) => y.d === st.sel), pane = $("detail");
    const cell = (k, v, cls = "") => `<div><dt>${k}</dt><dd class="${cls}">${v}</dd></div>`;
    let title = `${wd(x.d)} ${x.d} juin`, rows = "", note = "";
    if (x.kind === "unknown") {
      title += " · relevé absent";
      rows = cell("Stock du soir", "inconnu", "na") + cell("Ventes enregistrées", "inconnues", "na");
      note = "Aucun relevé ce jour-là. Inconnu n’est pas zéro : la valeur n’est ni estimée ni remplacée.";
    } else if (x.kind === "closed") {
      title += " · fermé";
      rows = cell("Stock du soir", x.evening) + cell("Ventes", "magasin fermé", "na");
      note = "Fermeture exceptionnelle déclarée (inventaire). Aucune vente attendue : ce n’est pas une rupture.";
    } else if (x.kind === "observed") {
      title += " · relevé";
      rows = cell("Stock du soir relevé", x.evening) + cell("Ventes enregistrées", x.sold) + cell("Source", "caisse et relevé", "na");
      note = "Valeur observée : elle ne change dans aucun scénario.";
    } else {
      title += st.rec === S.planned ? " · projection prévue" : ` · simulation, réception le ${st.rec}`;
      rows = cell("Stock du matin", x.morning) + cell("Réception", x.received || "aucune", x.received ? "" : "na")
        + cell("Demande prévue", x.demand) + cell("Vendu (projeté)", x.sold)
        + cell("Ventes potentielles perdues", x.lost, x.lost ? "bad" : "") + cell("Stock du soir", x.evening);
      note = "Demande prévue sans fourchette : intervalle indisponible (historique trop court). Réception comptée avant les ventes ; ventes perdues sans report."
        + (x.evening === 0 && !x.lost ? " Stock à 0 le soir, mais toute la demande prévue est servie : zéro n’est pas une vente perdue." : "");
    }
    $("dt-title").textContent = title.charAt(0).toUpperCase() + title.slice(1);
    $("ledger").innerHTML = rows;
    $("dt-note").textContent = note;
    pane.hidden = false;
    if (opening && hiddenBefore && mobile()) pane.focus();
  }

  // ---- Démarrage ----
  window.addEventListener("popstate", () => { readHash(); show(); });
  window.addEventListener("hashchange", () => { readHash(); show(); });
  let rz; window.addEventListener("resize", () => { cancelAnimationFrame(rz); rz = requestAnimationFrame(() => { if (st.screen === "product") renderScene(); }); });
  readHash();
  show();
})();

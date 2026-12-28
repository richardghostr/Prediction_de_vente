// Prévisions par série : recherche, filtres, tri, pagination, export.
import { api } from "../api.js";
import { fillSlot, wireFill } from "./fillfile.js";
import {
  $, $$, dateWeek, delta, esc, exportButton, icon, money, num, pct, PROFILE, profileBadge, reliaBadge, RELIA, sparkline, storeName
} from "../ui.js";
import { formatQty, unitKey, unitLabel } from "../format.js";

// Colonnes de quantité : jamais classées globalement entre unités différentes (UX-04)
const QTY_COLS = new Set(["forecast", "previous", "stock_90", "delta"]);
// Unités au féminin pour l'accord de « prévu » (pièce, unité) ; les autres restent au masculin
const fem = (u) => ["pièce", "unité"].includes(unitLabel(u, 1));

const PAGE = 50;
const COLS = [
  { k: "store", label: "Magasin" },
  { k: "product", label: "Produit" },
  { k: "spark", label: "28 derniers jours → prévision", nosort: true },
  { k: "forecast", label: "Prévu", r: true, title: "Prévision ponctuelle du modèle (ventes, pas la demande)" },
  { k: "previous", label: "Avant", r: true },
  { k: "delta_pct", label: "Variation", r: true },
  { k: "revenue", label: "CA prévu", r: true, opt: "revenue" },
  { k: "stock_90", label: "Quantile 90 % ventes 7 j", r: true, opt: "stock" },
  { k: "profile", label: "Ventes", opt: "profile" },
  { k: "wape_shown", label: "Écart", r: true },
  { k: "rel_shown", label: "Fiabilité" },
];

export async function render(el, c, alive) {
  const s = c.summary;
  if (!s.has_data || !s.run) {
    el.innerHTML = `<div class="card"><div class="empty"><div class="ill">${icon("forecast", "xl")}</div><h2>Pas encore de prévisions</h2>
      <p>${!s.has_data ? "Importez d'abord l'historique des ventes." : "Lancez un entraînement pour obtenir des prévisions."}</p>
      <a class="btn primary" href="${c.href(!s.has_data ? "data" : "models")}">${!s.has_data ? "Importer les données" : "Aller aux modèles"}</a></div></div>`;
    return;
  }
  el.innerHTML = `<div class="card" style="padding:18px"><div class="skel" style="height:34px;width:60%"></div>
    ${'<div class="skel" style="height:36px;margin-top:10px"></div>'.repeat(10)}</div>`;
  const d = await api.forecasts(c.space, c.horizon);
  if (!alive()) return;
  c.setSeriesIndex(d.rows);

  const p = c.params;
  const st = { q: p.q || "", store: p.store || "", product: p.product || "", rel: p.rel || "", prof: p.prof || "",
    sort: p.sort || "forecast", dir: p.dir || "desc", page: 0 };
  const stores = [...new Set(d.rows.map((r) => r.store))].sort(cmp);
  const products = [...new Set(d.rows.map((r) => r.product))].sort(cmp);
  const hasRev = d.rows.some((r) => r.revenue != null);
  const hasStock = d.rows.some((r) => r.stock_90 != null);
  const hasProfile = d.rows.some((r) => r.profile);
  // produits irréguliers : erreur et fiabilité lues sur le total de la semaine
  for (const r of d.rows) {
    const wk = r.read_weekly && r.weekly_wape != null;
    r.wape_shown = wk ? r.weekly_wape : r.wape;
    r.rel_shown = wk ? r.reliability_week : r.reliability;
    r.per_week = wk;
  }
  const cols = COLS.filter((x) => (x.opt !== "revenue" || hasRev) && (x.opt !== "stock" || (hasStock && c.expert)) && (x.opt !== "profile" || hasProfile));
  const profiles = Object.keys(PROFILE).filter((k) => d.rows.some((r) => r.profile === k));
  const end = new Date(d.start + "T00:00:00");
  end.setDate(end.getDate() + d.horizon - 1);

  el.innerHTML = `
    <div class="page-head">
      <div><h1>Prévisions par série</h1>
        <p>Du ${dateWeek(d.start)} au ${dateWeek(end)} · ${d.horizon} jours · ${num(d.rows.length, 0)} séries · cliquez une ligne pour le détail et la simulation</p></div>
      <div class="row wrap">${exportButton(c, api.csvUrl(c.space, c.horizon), `previsions-${c.space}.csv`)}</div>
    </div>
    ${d.horizon > d.evaluated_horizon ? `<div class="banner warning">${icon("warning", "lg")}<div><b>Non évalué au-delà de ${d.evaluated_horizon} jours.</b> <span class="small">Les prévisions des jours suivants sont conservées à titre indicatif : leur erreur n'a pas été mesurée.</span></div></div>` : ""}
    ${fillSlot()}
    <div class="card">
      <div class="toolbar">
        <div class="search grow" style="max-width:320px">${icon("search")}<input class="input" id="f-q" placeholder="Rechercher magasin ou produit…" value="${esc(st.q)}" aria-label="Rechercher"></div>
        <select class="select" id="f-store" aria-label="Magasin"><option value="">Tous les magasins</option>${stores.map((x) => `<option value="${esc(x)}" ${x === st.store ? "selected" : ""}>${esc(storeName(x))}</option>`).join("")}</select>
        <select class="select" id="f-product" aria-label="Produit"><option value="">Tous les produits</option>${products.map((x) => `<option ${x === st.product ? "selected" : ""}>${esc(x)}</option>`).join("")}</select>
        ${profiles.length > 1 ? `<select class="select" id="f-prof" aria-label="Type de ventes"><option value="">Tous les types de ventes</option>${profiles.map((x) => `<option value="${x}" ${x === st.prof ? "selected" : ""}>${PROFILE[x].label}</option>`).join("")}</select>` : ""}
        <div class="chips" id="f-rel" role="group" aria-label="Fiabilité"></div>
        <button class="btn ghost sm" id="f-clear">${icon("x")}Effacer</button>
      </div>
      <div class="row between" style="padding:10px 14px;border-bottom:1px solid var(--border)">
        <span class="small" id="f-sum"></span><span class="xs muted">Écart : de combien nos prévisions se sont trompées sur des mois jamais vus, par jour — ou par semaine (« /sem. ») pour les produits aux ventes irrégulières${c.expert ? " (WAPE test jour ou hebdo)" : ""}.${hasStock && c.expert ? ` Quantile 90 % ventes 7 j : quantile nominal des ventes prévues sur les 7 prochains jours, étalonné en commun sur tous vos produits (bloc d'étalonnage de la validation) ; ni un niveau de service garanti par produit, ni une quantité à commander (stock présent, commandes en cours et délais non pris en compte) ; décisions de commande : onglet Stocks.` : ""}</span>
      </div>
      <div class="table-wrap" style="max-height:calc(100vh - 330px);min-height:320px"><table class="t" id="f-table">
        <thead><tr>${cols.map((x) => `<th class="${x.r ? "r" : ""} ${x.nosort ? "" : "sortable"}" data-k="${x.k}" ${x.title ? `title="${x.title}"` : ""} ${x.nosort ? "" : 'tabindex="0"'}>${x.label}${x.nosort ? "" : '<span class="arrow"></span>'}</th>`).join("")}</tr></thead>
        <tbody></tbody></table></div>
      <div class="pager"><span class="small muted" id="f-pageinfo"></span>
        <div class="row"><button class="btn sm icon" id="f-prev" aria-label="Page précédente">${icon("left")}</button>
        <button class="btn sm icon" id="f-next" aria-label="Page suivante">${icon("right")}</button></div></div>
    </div>`;

  wireFill(el, c);
  const tbody = $("#f-table tbody", el);
  let filtered = [];

  const sync = () => {
    const q = { ...c.params, q: st.q, store: st.store, product: st.product, rel: st.rel, prof: st.prof, sort: st.sort, dir: st.dir };
    for (const k of Object.keys(q)) if (!q[k] || (k === "sort" && q[k] === "forecast") || (k === "dir" && q[k] === "desc")) delete q[k];
    delete q.serie;
    history.replaceState(null, "", c.href("forecasts", q));
    c.params = q;
  };

  const apply = () => {
    const words = st.q.toLowerCase().split(/\s+/).filter(Boolean);
    const base = d.rows.filter((r) => (!st.store || r.store === st.store) && (!st.product || r.product === st.product) &&
      (!st.prof || r.profile === st.prof) && words.every((w) => r.key.toLowerCase().includes(w)));
    const counts = Object.fromEntries(Object.keys(RELIA).map((k) => [k, base.filter((r) => r.rel_shown === k).length]));
    $("#f-rel", el).innerHTML = [["", "Toutes", base.length], ...Object.entries(RELIA).filter(([k]) => counts[k]).map(([k, v]) => [k, v.label, counts[k]])]
      .map(([k, l, n]) => `<button class="chip ${st.rel === k ? "on" : ""}" data-rel="${k}" aria-pressed="${st.rel === k}">${l} <span class="n">${num(n, 0)}</span></button>`).join("");
    filtered = base.filter((r) => !st.rel || r.rel_shown === st.rel);
    const dir = st.dir === "asc" ? 1 : -1;
    const RO = { insuffisante: 0, faible: 1, moyenne: 2, bonne: 3, inconnue: 4 };
    // M06-L01 (UX-04) : avec plusieurs unités, un tri sur une quantité regroupe d'abord par unité (jamais de
    // classement global de quantités de nature différente) ; le regroupement est signalé sous le tableau
    // (de même, un tri sur le CA regroupe d'abord par devise)
    const gk = QTY_COLS.has(st.sort) ? "unit" : st.sort === "revenue" ? "currency" : null;
    const grouped = gk && new Set(filtered.map((r) => r[gk] ?? "")).size > 1;
    filtered.sort((a, b) => {
      if (grouped && (a[gk] ?? "") !== (b[gk] ?? "")) return cmp(a[gk] ?? "", b[gk] ?? "");
      let x = a[st.sort], y = b[st.sort];
      if (st.sort === "rel_shown") { x = RO[x]; y = RO[y]; }
      if (x == null && y == null) return 0;
      if (x == null) return 1;
      if (y == null) return -1;
      return (typeof x === "string" ? cmp(x, y) : x - y) * dir;
    });
    // M04-L10 (ML-41) : une somme par unité et par devise, jamais additionnées entre elles
    const group = (rows, k) => rows.reduce((m, r) => { const g = r[k] ?? ""; (m[g] = m[g] || []).push(r); return m; }, {});
    const byUnit = Object.entries(group(filtered, "unit"));
    const qtyTxt = byUnit.map(([u, rs]) => {
      const tot = rs.reduce((a, r) => a + (r.forecast || 0), 0), prev = rs.reduce((a, r) => a + (r.previous || 0), 0);
      return `<b class="num">${num(tot)}</b> ${esc(unitKey(u) ? unitLabel(u, tot) : "(unité non précisée)")} ${fem(u) ? "prévue" : "prévu"}${Math.abs(tot) >= 2 ? "s" : ""} ${byUnit.length === 1 ? delta(prev ? (tot - prev) / prev : null) : ""}`;
    }).join(" · ") + (byUnit.length > 1 ? ` <span class="muted">(plusieurs unités : jamais additionnées)</span>` : "");
    // M04-L08 (ML-30) : une série sans prix ne compte pas pour 0 : le total est déclaré partiel
    const byCur = Object.entries(group(filtered.filter((r) => r.revenue != null), "currency"));
    const noPrice = filtered.filter((r) => r.revenue == null).length;
    const revAmt = byCur.map(([cur, rs]) => `<b class="num">${money(rs.reduce((a, r) => a + r.revenue, 0), false, cur || null)}</b>`).join(" · ")
      + (byCur.length > 1 ? ` <span class="muted">(plusieurs devises : jamais additionnées)</span>` : "");
    const revTxt = !byCur.length ? (noPrice ? ` · CA prévu inconnu : ${num(noPrice, 0)} série(s) sans prix` : "")
      : noPrice ? ` · CA prévu <b>partiel</b> : ${revAmt} connu, ${num(noPrice, 0)} série(s) sans prix` : ` · ${revAmt} de CA prévu`;
    $("#f-sum", el).innerHTML = `<b>${num(filtered.length, 0)}</b> série(s) · ${qtyTxt}${hasRev ? revTxt : ""}${grouped
      ? ` <span class="muted" data-sort-grouped="${gk}">· tri par ${gk === "unit" ? "unité" : "devise"} puis par valeur : les ${gk === "unit" ? "quantités d'unités" : "montants de devises"} différentes ne sont pas classées ensemble</span>` : ""}`;
    $$("#f-table th", el).forEach((th) => {
      const on = th.dataset.k === st.sort;
      th.classList.toggle("sorted", on);
      th.setAttribute("aria-sort", on ? (st.dir === "asc" ? "ascending" : "descending") : "none");
      const a = th.querySelector(".arrow");
      if (a) a.textContent = on ? (st.dir === "asc" ? " ↑" : " ↓") : " ↕";
    });
    st.page = Math.min(st.page, Math.max(0, Math.ceil(filtered.length / PAGE) - 1));
    draw();
    sync();
  };

  const draw = () => {
    const rows = filtered.slice(st.page * PAGE, st.page * PAGE + PAGE);
    tbody.innerHTML = rows.length ? rows.map((r) => `<tr class="click" tabindex="0" data-s="${esc(r.store)}" data-p="${esc(r.product)}">
      ${cols.map((x) => cell(x.k, r)).join("")}</tr>`).join("")
      : `<tr><td colspan="${cols.length}"><div class="empty" style="padding:32px">${icon("search", "xl")}<h3>Aucune série ne correspond</h3><p>Modifiez la recherche ou les filtres.</p></div></td></tr>`;
    const n = filtered.length;
    $("#f-pageinfo", el).textContent = n ? `${num(st.page * PAGE + 1, 0)}–${num(Math.min(n, (st.page + 1) * PAGE), 0)} sur ${num(n, 0)}` : "";
    $("#f-prev", el).disabled = st.page === 0;
    $("#f-next", el).disabled = (st.page + 1) * PAGE >= n;
  };

  let tq;
  $("#f-q", el).addEventListener("input", (e) => { clearTimeout(tq); tq = setTimeout(() => { st.q = e.target.value.trim(); st.page = 0; apply(); }, 120); });
  $("#f-store", el).addEventListener("change", (e) => { st.store = e.target.value; st.page = 0; apply(); });
  $("#f-prof", el)?.addEventListener("change", (e) => { st.prof = e.target.value; st.page = 0; apply(); });
  $("#f-product", el).addEventListener("change", (e) => { st.product = e.target.value; st.page = 0; apply(); });
  $("#f-rel", el).addEventListener("click", (e) => { const b = e.target.closest("[data-rel]"); if (b) { st.rel = b.dataset.rel; st.page = 0; apply(); } });
  $("#f-clear", el).addEventListener("click", () => {
    Object.assign(st, { q: "", store: "", product: "", rel: "", prof: "", page: 0 });
    $("#f-q", el).value = ""; $("#f-store", el).value = ""; $("#f-product", el).value = "";
    if ($("#f-prof", el)) $("#f-prof", el).value = "";
    apply();
  });
  const sortBy = (th) => {
    const k = th.dataset.k;
    if (st.sort === k) st.dir = st.dir === "asc" ? "desc" : "asc";
    else { st.sort = k; st.dir = ["store", "product"].includes(k) ? "asc" : "desc"; }
    apply();
  };
  $("#f-table thead", el).addEventListener("click", (e) => { const th = e.target.closest("th.sortable"); if (th) sortBy(th); });
  $("#f-table thead", el).addEventListener("keydown", (e) => { const th = e.target.closest("th.sortable"); if (th && e.key === "Enter") sortBy(th); });
  $("#f-prev", el).addEventListener("click", () => { st.page--; draw(); $(".table-wrap", el).scrollTop = 0; });
  $("#f-next", el).addEventListener("click", () => { st.page++; draw(); $(".table-wrap", el).scrollTop = 0; });
  const open = (tr) => c.openSeries(tr.dataset.s, tr.dataset.p);
  tbody.addEventListener("click", (e) => { const tr = e.target.closest("tr[data-s]"); if (tr) open(tr); });
  tbody.addEventListener("keydown", (e) => {
    const tr = e.target.closest("tr[data-s]");
    if (!tr) return;
    if (e.key === "Enter") open(tr);
    if (e.key === "ArrowDown") { tr.nextElementSibling?.focus(); e.preventDefault(); }
    if (e.key === "ArrowUp") { tr.previousElementSibling?.focus(); e.preventDefault(); }
  });
  apply();
}

const cmp = (a, b) => String(a).localeCompare(String(b), "fr", { numeric: true });

function cell(k, r) {
  switch (k) {
    case "store": return `<td class="nowrap">${esc(storeName(r.store))}</td>`;
    case "product": return `<td class="strong">${esc(r.product)}${r.plan_promo_days ? ` <span class="badge info" title="Promotion prévue dans votre plan : ${r.plan_promo_days} jour(s) sur la période, prise en compte">Promo</span>` : ""}${r.plan_price_days ? ` <span class="badge" title="Prix fixé dans votre plan : ${r.plan_price_days} jour(s), pris en compte">Prix</span>` : ""}</td>`;
    case "spark": return `<td>${sparkline(r.spark, r.spark_fc, 132, 28)}</td>`;
    case "forecast": return `<td class="r strong">${esc(formatQty(r.forecast, r.unit))}</td>`;
    case "previous": return `<td class="r muted">${num(r.previous)}</td>`;
    case "delta_pct": return `<td class="r">${delta(r.delta_pct)}</td>`;
    case "revenue": return `<td class="r">${money(r.revenue, false, r.currency)}</td>`;
    case "stock_90": return `<td class="r">${num(r.stock_90)}</td>`;
    case "profile": return `<td>${profileBadge(r.profile)}</td>`;
    case "wape_shown": return `<td class="r">${pct(r.wape_shown)}${r.per_week ? '<span class="xs muted"> /sem.</span>' : ""}</td>`;
    case "rel_shown": return `<td>${reliaBadge(r.rel_shown, (r.per_week ? "Mesurée sur le total de la semaine. " : "") + (r.bias != null ? `Biais au test : ${(r.bias * 100).toFixed(1)} %` : ""))}</td>`;
    default: return "<td></td>";
  }
}


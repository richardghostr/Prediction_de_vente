// M06-L05 (L05-D) : file de travail « Produits à suivre ». Liste filtrée, triée et paginée PAR LE SERVEUR
// (`/inventory/items`) ; fiche côte à côte sur grand écran (≥ 1500 px), fiche plein écran avec retour ailleurs.
// L'URL porte filtres, tri, page et référence ouverte : le retour restaure la même file, le défilement et le focus.
// Ordre « Priorité » = règle fixe publiée par le serveur (aucun score statistique). Une référence = une ligne.
import { api } from "../../api.js";
import { $, $$, date, dateShort, empty, esc, icon, num, singleKeys, skeleton, storeName } from "../../ui.js";
import { FLAGS, FLAG_ORDER, FOLLOW_SHORT, LEVELS, STOCK_FRESH, flagLabel, flagShort, flagTone } from "../../motifs.js";
import { PAGE_SIZE, activeFilters, proposalState, latest, neighbors, parseRef, queueParams, queueQuery, queueState, rank, refKey,
  scrollKey, without } from "../../stock_queue.js";
import { qty } from "./common.js";
import { renderItem } from "./item.js";
import { classPath, decorate } from "../../catalog_label.js";
import { CLASS_DIMS, valueText } from "../../class_filter.js";

const SORT_LABEL = { attention: "Priorité (règle fixe)", produit: "Produit", magasin: "Magasin", couverture: "Couverture", niveau: "Niveau" };
const STATE_LABEL = { a_traiter: "À traiter", declaree: "Décision déclarée", sans_decision: "Aucune décision figée" };
const SEEN_LABEL = { oui: "Déjà consultées", non: "Jamais consultées" };
const SPLIT = "(min-width: 1500px)";

let page = null;                 // état de la file affichée : { c, st, d, el }
const loadSeq = latest();

export const isSplit = () => matchMedia(SPLIT).matches;

export async function render(el, c, alive) {
  const st = queueState(c.params);
  const t = loadSeq.next();
  el.innerHTML = `<div class="wq" id="wq">
      <section class="wq-list" aria-labelledby="wq-t" id="wq-list">${skeleton(3)}</section>
      <section class="wq-detail" id="stk-detail" aria-label="Fiche de la référence" tabindex="-1"></section>
    </div>`;
  let d;
  try {
    d = await api.inv.items(c.space, { ...queueQuery(st), facets: 1 });
  } catch (e) {
    if (!alive() || !loadSeq.is(t)) return;
    $("#wq-list", el).innerHTML = empty({ ic: "critical", title: "File indisponible", text: esc(e.message) });
    return;
  }
  if (!alive() || !loadSeq.is(t)) return;
  page = { c, st, d, el };
  $("#wq-list", el).innerHTML = listHtml(c, st, d);
  // M06-L09-BIS : libellé et classification du référentiel (description seulement ; rien d'autre ne change)
  decorate($("#wq-list", el), c.space, { rowSel: "tr[data-product]", codeOf: (tr) => tr.dataset.product, cellOf: (tr) => tr.querySelector("th"), render: labelRow });
  wireList(el, c, st, d);
  wireKeys(c);
  select(c);
}

// M06-L10-F : classification du référentiel actif ; entre parenthèses, nombre de PRODUITS (pas de références)
function classSelects(d, st) {
  const dims = Object.entries(d.classification_facets?.dimensions || {});
  return dims.map(([k, f]) => `<select class="select" name="${k}" aria-label="${esc(f.label)} (référentiel produits)">${opt("", `${f.label} : tous`, st[k])}
    ${st[k] && !f.values.some((v) => v.value === st[k]) ? opt(st[k], `${valueText(st[k])} (absent de la version active)`, st[k]) : ""}
    ${f.values.map((v) => opt(v.value, `${valueText(v.value)} (${num(v.count, 0)} produit${v.count >= 2 ? "s" : ""})`, st[k])).join("")}</select>`).join("");
}

function opt(v, l, cur) { return `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(l)}</option>`; }

function labels(d) {
  return { flag: Object.fromEntries(Object.keys(FLAGS).map((k) => [k, FLAGS[k]])), level: { A: LEVELS.A.label, B: LEVELS.B.label, C: LEVELS.C.label, aucun: "Non calculé" },
    state: STATE_LABEL, fresh: STOCK_FRESH, seen: SEEN_LABEL, store: (v) => storeName(v), q: (v) => `« ${v} »`,
    ...Object.fromEntries(CLASS_DIMS.map((k) => [k, valueText])) };
}

function listHtml(c, st, d) {
  const L = labels(d);
  const active = activeFilters(st, L);
  const stores = d.facets.stores_total > d.facets.stores.length
    ? `<input class="input" name="store" value="${esc(st.store)}" aria-label="Magasin (code exact)" placeholder="Code magasin">`
    : `<select class="select" name="store" aria-label="Magasin">${opt("", "Tous les magasins", st.store)}${d.facets.stores.map((x) => opt(x, storeName(x), st.store)).join("")}</select>`;
  const sups = d.facets.suppliers_total > d.facets.suppliers.length
    ? `<input class="input" name="supplier" value="${esc(st.supplier)}" aria-label="Fournisseur (code exact)" placeholder="Fournisseur">`
    : `<select class="select" name="supplier" aria-label="Fournisseur">${opt("", "Tous les fournisseurs", st.supplier)}${d.facets.suppliers.map((x) => opt(x, x, st.supplier)).join("")}</select>`;
  const shown = d.rows.length;
  const from = (d.page - 1) * d.size + (shown ? 1 : 0), to = (d.page - 1) * d.size + shown;
  return `<div class="wq-head"><h1 id="wq-t">Produits à suivre</h1>
      <p class="small muted">${d.reference_date ? `Situation au ${date(d.reference_date)}` : "Aucune donnée datée"} · ordre : ${esc(SORT_LABEL[st.sort] || st.sort)}${c.singleKeys ? '<span class="kbd-hint"> · <kbd class="kbd">J</kbd> / <kbd class="kbd">K</kbd> : suivante / précédente</span>' : ""}</p></div>
    <form class="wq-filters" id="wq-f" role="search" aria-label="Filtrer la file">
      <div class="search wq-q">${icon("search")}<input class="input" name="q" value="${esc(st.q)}" placeholder="Produit ou magasin…" aria-label="Rechercher un produit ou un magasin"></div>
      <select class="select" name="flag" aria-label="Situation">${opt("", "Toutes les situations", st.flag)}${FLAG_ORDER.map((x) => opt(x, FLAGS[x], st.flag)).join("")}</select>
      <button class="btn ghost sm wq-more" type="button" data-more aria-expanded="${active.some((a) => !["q", "flag"].includes(a.key))}" aria-controls="wq-more">${icon("plus")}Plus de filtres${(n => n ? ` (${n} actif${n > 1 ? "s" : ""})` : "")(active.filter((a) => !["q", "flag"].includes(a.key)).length)}</button>
      <div class="wq-more-box" id="wq-more" ${active.some((a) => !["q", "flag"].includes(a.key)) ? "" : "hidden"}>
        <fieldset class="wq-grp"><legend class="xs muted">Suivi</legend>${stores}${sups}
        <select class="select" name="level" aria-label="Niveau">${opt("", "Tous les niveaux", st.level)}${["A", "B", "C"].map((x) => opt(x, LEVELS[x].label, st.level)).join("")}${opt("aucun", "Non calculé", st.level)}</select>
        <select class="select" name="state" aria-label="État du suivi">${opt("", "Tout état de suivi", st.state)}${d.states.map((x) => opt(x, STATE_LABEL[x] || x, st.state)).join("")}</select>
        <select class="select" name="fresh" aria-label="Fraîcheur du relevé">${opt("", "Tout relevé", st.fresh)}${d.fresh.map((x) => opt(x, STOCK_FRESH[x] || x, st.fresh)).join("")}</select>
        <select class="select" name="seen" aria-label="Consultation">${opt("", "Consultées ou non", st.seen)}${opt("oui", SEEN_LABEL.oui, st.seen)}${opt("non", SEEN_LABEL.non, st.seen)}</select>
        </fieldset>
        ${(cs => cs ? `<fieldset class="wq-grp"><legend class="xs muted">Référentiel produits</legend>${cs}</fieldset>` : "")(classSelects(d, st))}
      </div>
      <select class="select" name="sort" aria-label="Trier par">${d.sorts.map((x) => opt(x, `Tri : ${SORT_LABEL[x] || x}`, st.sort)).join("")}</select>
      <button class="btn sm" type="submit">${icon("search")}Appliquer</button>
    </form>
    ${active.length ? `<div class="wq-chips" aria-label="Filtres actifs"><span class="small muted">Filtres actifs :</span>
      ${active.map((a) => `<button type="button" class="chip" data-unfilter="${a.key}" aria-label="Retirer le filtre ${esc(a.name)} : ${esc(a.text)}">${esc(a.name)} : ${esc(a.text)} ${icon("x")}</button>`).join("")}
      <button type="button" class="btn ghost sm" data-reset>Réinitialiser</button></div>` : ""}
    <p class="wq-count small" role="status" aria-live="polite" data-total="${d.total}">
      <b>${num(d.total, 0)}</b> référence${d.total >= 2 ? "s" : ""} magasin × produit${active.length ? ` sur ${num(d.population, 0)}` : ""}${d.total ? ` · ${num(from, 0)} à ${num(to, 0)} affichées (page ${num(d.page, 0)} sur ${num(d.pages, 0)})` : ""}.
      <span class="muted">Les filtres portent sur toutes les références, pas seulement sur cette page.</span></p>
    ${d.rows.length ? tableHtml(c, st, d) : empty({ ic: "search", title: active.length ? "Aucune référence pour ces filtres" : "Aucune référence suivie",
      text: active.length ? "Retirez un filtre ou réinitialisez la file." : "Aucune donnée de stock importée ni recommandation calculée pour cet espace." })}
    ${d.pages > 1 ? `<nav class="pager" aria-label="Pages de la file"><span class="small muted">Page ${num(d.page, 0)} sur ${num(d.pages, 0)}</span>
      <div class="row">${d.page > 1 ? `<a class="btn sm" href="${c.href("stocks", { tab: "produits", ...queueParams({ ...st, page: d.page - 1 }) })}">${icon("left")}Page précédente</a>` : ""}
      ${d.page < d.pages ? `<a class="btn sm" href="${c.href("stocks", { tab: "produits", ...queueParams({ ...st, page: d.page + 1 }) })}">Page suivante${icon("right")}</a>` : ""}</div></nav>` : ""}
    <p class="xs muted wq-note">${esc(d.order_note || "")} Aucune quantité n'est additionnée entre références (unités différentes).</p>`;
}

// M06-L10-BIS (lot B) : la situation PRINCIPALE (premier motif dans l'ordre de priorité publié) tient sur une ligne ;
// les autres restent accessibles par un bouton explicite (clavier et tactile), jamais par un survol seul.
function situationCell(r, i) {
  const f = FLAG_ORDER.filter((x) => (r.flags || []).includes(x) && x !== "proposition");
  if (!f.length) return '<span class="muted">—</span>';
  const full = flagLabel(f[0]), short = flagShort(f[0]);
  const head = short === full ? `<span class="tag ${flagTone(f[0])}">${esc(full)}</span>`
    : `<span class="tag ${flagTone(f[0])}" title="${esc(full)}"><span aria-hidden="true">${esc(short)}</span><span class="sr-only">${esc(full)}</span></span>`;
  if (f.length === 1) return head;
  const rest = f.slice(1);
  return `${head} <button type="button" class="wq-plus" data-flags aria-expanded="false" aria-controls="wq-fl-${i}"
      aria-label="${rest.length} autre${rest.length >= 2 ? "s" : ""} situation${rest.length >= 2 ? "s" : ""} : ${esc(rest.map(flagLabel).join(", "))}">+${rest.length}</button>
    <span class="wq-flags" id="wq-fl-${i}" hidden>${rest.map((x) => `<span class="tag ${flagTone(x)}">${esc(flagLabel(x))}</span>`).join("")}</span>`;
}


function tableHtml(c, st, d) {
  const ex = c.expert;
  return `<div class="table-wrap wq-wrap"><table class="t wq-table" id="wq-table"><caption class="sr-only">File de travail : une ligne par référence magasin × produit, ordre ${esc(SORT_LABEL[st.sort] || st.sort)}</caption>
    <thead><tr><th scope="col">Produit</th><th scope="col" class="wq-store">Magasin</th><th scope="col">Situation</th><th scope="col" class="r">Disponible</th>
      <th scope="col" class="wq-opt">Prochain risque</th><th scope="col" class="wq-opt">Réception</th><th scope="col" class="r wq-prop">Proposé</th>
      <th scope="col" class="wq-human">Décision humaine</th><th scope="col" class="wq-follow">Suivi</th>
      ${ex ? '<th scope="col">Niveau</th><th scope="col" class="r">Couverture</th><th scope="col" class="r">Réservé</th><th scope="col">Relevé</th>' : ""}</tr></thead>
    <tbody>${d.rows.map((r, i) => {
      const dd = (x) => shortDate(x, d.reference_date);
      const key = refKey(r.store_id, r.product_id);
      const ps = proposalState(r, d.stale?.freshness);       // état du jeu, le même que la fiche (M06-L11)
      return `<tr data-ref="${esc(key)}" data-product="${esc(r.product_id)}" class="${r.seen ? "is-seen" : ""}">
        <th scope="row" class="wq-prod"><a class="wq-open" href="${c.href("stocks", { tab: "produits", ...queueParams(st), p: key })}"><span class="wq-name">${esc(r.product_id)}</span><span class="wq-chev" aria-hidden="true">${icon("right")}</span></a><span class="wq-sub"><span class="wq-m-store"><span class="sr-only">Magasin </span>${esc(storeName(r.store_id))}</span></span>${r.seen ? '<span class="sr-only"> (déjà consultée)</span>' : ""}</th>
        <td class="wq-store">${esc(storeName(r.store_id))}</td>
        <td class="wq-sit" data-label="Situation">${situationCell(r, i)}</td>
        <td class="r wq-avail" data-label="Disponible">${qty(r.available, r.unit)}${r.stock_freshness === "ancien" ? '<div class="xs muted">relevé ancien</div>' : ""}</td>
        <td class="wq-opt wq-nw">${r.first_risk_date ? dd(r.first_risk_date) : '<span class="muted">—</span>'}</td>
        <td class="wq-opt wq-nw">${r.next_receipt ? dd(r.next_receipt) : r.late_orders ? '<span class="tag serious">en retard</span>' : r.open_orders ? '<span class="muted">date inconnue</span>' : '<span class="muted">aucune</span>'}</td>
        <td class="r wq-prop" data-label="Proposé">${ps.value == null ? '<span class="muted">—</span>' : ps.usable ? qty(ps.value, r.unit) : `<span class="wq-old"><span class="sr-only">Quantité non utilisable : </span>${qty(ps.value, r.unit)}</span><span class="xs muted wq-old-note">${esc(ps.note)}</span>`}</td>
        <td class="wq-human wq-nw" data-label="Décision humaine">${esc(ps.human)}</td>
        <td class="wq-follow wq-nw" data-label="Suivi" data-follow="${esc(r.follow)}">${esc(FOLLOW_SHORT[r.follow] || r.follow)}</td>
        ${ex ? `<td>${r.level ? `<span class="badge ${LEVELS[r.level].cls}">${r.level}</span>` : "—"}</td><td class="r">${r.coverage_days == null ? "—" : `${num(r.coverage_days, 0)}\u00a0j`}</td><td class="r">${qty(r.reserved, r.unit)}</td><td class="small">${esc(STOCK_FRESH[r.stock_freshness] || "")}</td>` : ""}
      </tr>`;
    }).join("")}</tbody></table></div>`;
}

/** Date de la même année que la situation : « 23 août » (l'année est dans l'en-tête) ; sinon la date complète. */
function shortDate(x, ref) {
  return ref && String(x).slice(0, 4) === String(ref).slice(0, 4)
    ? `<span title="${esc(date(x))}">${esc(dateShort(x))}</span>` : esc(date(x));
}

/** Libellé commercial prioritaire (référentiel actif) ; code et classification sur UNE ligne sous le libellé. */
function labelRow(tr, item) {
  const th = tr.querySelector("th");
  const sub = th?.querySelector(".wq-sub");
  if (!sub) return;
  const code = tr.dataset.product;
  if (item.label) {
    const name = th.querySelector(".wq-name");
    if (name) { name.textContent = item.label; name.title = item.label; }
  }
  const meta = [item.label ? code : "", classPath(item)].filter(Boolean).join(" · ");
  if (meta) sub.insertAdjacentHTML("beforeend", `<span class="wq-meta cat-desc" title="${esc(meta)}">${item.label ? '<span class="sr-only">Code </span>' : ""}${esc(meta)}</span>`);
}

function wireList(el, c, st, d) {
  const f = $("#wq-f", el);
  const more = $("[data-more]", f);
  more?.addEventListener("click", () => {
    const box = $("#wq-more", f);
    box.hidden = !box.hidden;
    more.setAttribute("aria-expanded", String(!box.hidden));
  });
  f.addEventListener("submit", (e) => {
    e.preventDefault();
    const v = Object.fromEntries(new FormData(f).entries());
    const next = queueState({ ...v, page: 1 });
    c.go("stocks", { tab: "produits", ...queueParams(next) });
  });
  // les listes déroulantes appliquent tout de suite (la recherche, elle, attend « Appliquer » ou Entrée)
  $$("select", f).forEach((s) => s.addEventListener("change", () => f.requestSubmit()));
  $$("[data-unfilter]", el).forEach((b) => b.addEventListener("click", () => c.go("stocks", { tab: "produits", ...queueParams(without(st, b.dataset.unfilter)) })));
  $("[data-reset]", el)?.addEventListener("click", () => c.go("stocks", { tab: "produits", ...(st.sort !== "attention" ? { sort: st.sort } : {}) }));
  // situations supplémentaires : dépliées sur demande, sans ouvrir la fiche
  $$("[data-flags]", el).forEach((b) => b.addEventListener("click", (e) => {
    e.stopPropagation();
    const box = document.getElementById(b.getAttribute("aria-controls"));
    if (!box) return;
    box.hidden = !box.hidden;
    b.setAttribute("aria-expanded", String(!box.hidden));
  }));
  $$("a.wq-open", el).forEach((a) => a.addEventListener("click", (e) => {
    if (e.ctrlKey || e.metaKey || e.shiftKey || e.button === 1) return;      // nouvel onglet : comportement natif
    e.preventDefault();
    open(a.closest("tr").dataset.ref);
  }));
  $$("tr[data-ref]", el).forEach((tr) => tr.addEventListener("click", (e) => {
    if (e.target.closest("a, button")) return;
    open(tr.dataset.ref);
  }));
}

function open(key) {
  if (!page) return;
  if (!isSplit()) {
    try { sessionStorage.setItem(scrollKey(page.c.space, page.st), String(window.scrollY)); } catch { /* */ }
  }
  page.c.setParams({ p: key });
}

/** Sélection courante (paramètre `p`) : appelée au premier rendu et à chaque changement de `p` seul. */
export function select(c) {
  if (!page || !document.body.contains(page.el)) return;
  page.c = c;
  const ref = parseRef(c.params.p);
  const wq = $("#wq", page.el), det = $("#stk-detail", page.el);
  if (!wq || !det) return;
  const split = isSplit();
  wq.classList.toggle("is-split", split);
  $$("tr[data-ref]", page.el).forEach((tr) => {
    const on = ref && tr.dataset.ref === refKey(ref.store, ref.product);
    tr.classList.toggle("is-current", !!on);
    if (on) tr.setAttribute("aria-current", "true"); else tr.removeAttribute("aria-current");
  });
  if (!ref) {
    const last = det.dataset.ref;
    wq.classList.remove("is-detail");
    det.innerHTML = split ? `<div class="wq-empty">${empty({ ic: "table", title: "Choisissez une référence", text: "La fiche s'affiche ici, à côté de la file. Touches J / K pour passer d'une référence à l'autre." })}</div>` : "";
    delete det.dataset.ref;
    if (!split && last) {
      // retour depuis une fiche plein écran : défilement et focus restaurés sur la ligne d'origine
      let y = null;
      try { y = sessionStorage.getItem(scrollKey(c.space, page.st)); } catch { /* */ }
      requestAnimationFrame(() => {
        if (y != null) window.scrollTo(0, Number(y));
        $(`tr[data-ref="${CSS.escape(last)}"] a.wq-open`, page.el)?.focus({ preventScroll: y != null });
      });
    }
    return;
  }
  wq.classList.toggle("is-detail", !split);
  const key = refKey(ref.store, ref.product);
  const nb = neighbors(page.d.rows, key);
  const row = page.d.rows[nb.index];
  const go = (dir) => step(dir);
  const nav = { rank: rank(page.st, nb.index, page.d.size || PAGE_SIZE), total: page.d.total,
    onPrev: nb.prev || (nb.atStart && page.d.page > 1) ? () => go(-1) : null,
    onNext: nb.next || (nb.atEnd && page.d.page < page.d.pages) ? () => go(1) : null,
    onBack: split ? null : () => back(), backLabel: "Retour à la file", level: split ? 2 : 1 };
  if (nb.index < 0) { nav.rank = null; nav.onPrev = null; nav.onNext = null; }
  if (!split) window.scrollTo(0, 0);
  renderItem(det, c, ref, { nav, follow: row?.follow || null, setId: page.d.set_id,
    onDecided: () => afterDecision(key) }).then(() => {
    if (!split || document.activeElement === document.body) $("#fi-title", det)?.focus({ preventScroll: split });
  });
}

function back() {
  if (!page) return;
  page.c.setParams({ p: null });
}

/** Référence voisine ; en bord de page, la page voisine est chargée (même file, même ordre). */
async function step(dir) {
  if (!page) return;
  const ref = parseRef(page.c.params.p);
  if (!ref) {
    const first = page.d.rows[dir > 0 ? 0 : page.d.rows.length - 1];
    if (first) page.c.setParams({ p: refKey(first.store_id, first.product_id) }, { replace: false });
    return;
  }
  const nb = neighbors(page.d.rows, refKey(ref.store, ref.product));
  const target = dir > 0 ? nb.next : nb.prev;
  if (target) { page.c.setParams({ p: target }, { replace: true }); return; }
  const np = page.d.page + dir;
  if (np < 1 || np > page.d.pages) return;
  const d2 = await api.inv.items(page.c.space, queueQuery({ ...page.st, page: np })).catch(() => null);
  const r2 = d2?.rows?.[dir > 0 ? 0 : d2.rows.length - 1];
  if (!r2) return;
  page.c.go("stocks", { tab: "produits", ...queueParams({ ...page.st, page: np }), p: refKey(r2.store_id, r2.product_id) });
}

/** Après une décision enregistrée : la ligne passe à « déclarée », puis la référence suivante s'ouvre. */
function afterDecision(key) {
  if (!page) return;
  const row = page.d.rows.find((r) => refKey(r.store_id, r.product_id) === key);
  if (row) {
    row.follow = "declaree";
    const td = $(`tr[data-ref="${CSS.escape(key)}"] td[data-follow]`, page.el);
    if (td) { td.dataset.follow = "declaree"; td.textContent = "Déclarée"; }
  }
  const nb = neighbors(page.d.rows, key);
  if (nb.next || (nb.atEnd && page.d.page < page.d.pages)) step(1);
  else page.c.setParams({ p: key }, { replace: true });
}

function wireKeys(c) {
  document.addEventListener("keydown", (e) => {
    if (!page || !document.body.contains(page.el)) return;
    if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest?.("input, textarea, select, [contenteditable]")) return;
    if (document.querySelector(".overlay.open, [role=dialog].open")) return;
    if (e.key === "Escape" && page.c.params.p && !isSplit()) { back(); return; }
    if (!singleKeys.enabled()) return;
    if (e.key === "j" || e.key === "J") { e.preventDefault(); step(1); }
    else if (e.key === "k" || e.key === "K") { e.preventDefault(); step(-1); }
  }, { signal: c.signal });
}



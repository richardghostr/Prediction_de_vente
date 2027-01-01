// Recette M06-L06 : rubrique « Analyses des ventes » sur les VRAIS services (API + navigateur), espace QA préparé
// par `setup_m06_l06.py` (import guidé M03, graine d'interface 6403 ; deux devises, deux unités, prix absents, retours).
//   node tests/e2e/recette_m06_l06.mjs <port> <creds.json> <dossier preuves> <setup.json>
// Comptes : a = administrateur de l'organisation, v = lecteur, n = analyste (même organisation), b = autre organisation.
// Écritures réelles (espace QA seulement) : vues enregistrées de a et n, supprimées en fin de recette.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { launch, sleep, httpSession } from "./cdp.mjs";

const [PORT, CREDS, OUT, SETUP] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const X = JSON.parse(readFileSync(SETUP, "utf8"));
const S = X.space;
const SHOTS = join(OUT, "captures");
mkdirSync(SHOTS, { recursive: true });

const checks = [];
const check = (id, ok, detail = "") => {
  checks.push({ id, ok: !!ok, detail: String(detail).slice(0, 400) });
  console.log(`${ok ? "OK " : "KO "} ${id}${ok ? "" : " — " + String(detail).slice(0, 240)}`);
};
const JARGON = /NaN|undefined|\[object|Infinity|__aucune__|hors_historique|reference_nulle|quantity_sold|non_calculable/;
const CAUSAL = /à cause|parce que|grâce à|en raison de|provoqu|expliqu[ée] par/i;
const A = `/spaces/${encodeURIComponent(S)}/analytics`;
const qs = (o) => new URLSearchParams(Object.entries(o).flatMap(([k, v]) => (Array.isArray(v) ? v.map((x) => [k, x]) : [[k, v]]))).toString();

const ha = await httpSession(base, creds.a);
const hv = await httpSession(base, creds.v);
const hn = await httpSession(base, creds.n);
const hb = creds.b ? await httpSession(base, creds.b) : null;
const get = async (h, o = {}) => {
  const r = await h.call("GET", `${A}/sales?${qs(o)}`);
  const txt = await r.text();
  let body = null;
  try { body = JSON.parse(txt); } catch { /* */ }
  return { status: r.status, txt, body };
};
const kpi = (a, id) => a.kpis.find((k) => k.id === id);

const br = await launch(9473);
const t = await br.open();
const ev = (x) => t.eval(x);
const route = async (q) => {
  await ev(`(location.hash = ${JSON.stringify(`#/${encodeURIComponent(S)}/sales${q}`)}, true)`);
  await sleep(200); await t.settled(20000);
  await t.waitFor("!!document.querySelector('.sa-kpi') || !!document.querySelector('.sv-list, #sa-body .empty')", 20000);
  await sleep(500);
};
const txt = (sel) => ev(`document.querySelector(${JSON.stringify(sel)})?.innerText || ''`);
const hash = () => ev("decodeURIComponent(location.hash)");
const shot = (n, full = true) => t.shot(SHOTS, n, full);
const views = [];

try {
  // ------------------------------------------------------------------ API : exactitude, cas limites, JSON strict
  const g = await get(ha);
  const a0 = g.body;
  check("R-01 quantités = fichier source (pièces, 28 jours, tous magasins) et référence",
    kpi(a0, "quantity").current.value === X.qty_piece_all && kpi(a0, "quantity").reference.value === X.qty_piece_all_ref
    && a0.period.start === X.last28.start && a0.reference.start === X.previous.start,
    JSON.stringify({ got: kpi(a0, "quantity").current.value, ref: kpi(a0, "quantity").reference.value, exp: [X.qty_piece_all, X.qty_piece_all_ref] }));
  const kg = (await get(ha, { unit: "kg" })).body, m1 = (await get(ha, { store: "M1" })).body;
  check("R-02 unités jamais additionnées : kg et pièces séparés, M1 seul = source",
    kpi(kg, "quantity").current.value === X.qty_kg_all && kpi(m1, "quantity").current.value === X.qty_piece_m1
    && a0.filters.units_present.length === 2, JSON.stringify([kpi(kg, "quantity").current.value, kpi(m1, "quantity").current.value]));
  const eur = (await get(ha, { measure: "revenue" })).body, xof = (await get(ha, { measure: "revenue", currency: "XOF" })).body;
  check("R-03 devises jamais additionnées ni converties (EUR et XOF analysés séparément)",
    eur.filters.currency === "EUR" && xof.filters.currency === "XOF" && kpi(eur, "revenue").current.value < kpi(xof, "revenue").current.value
    && eur.filters.currencies_present.length === 2, JSON.stringify([kpi(eur, "revenue").current.value, kpi(xof, "revenue").current.value]));
  check("R-04 jours inconnus (référence arrêtée) : total partiel, moyenne par jour non calculée ; total complet (kg) : moyenne publiée",
    kpi(a0, "quantity").current.status === "partiel" && kpi(a0, "per_day").current.value === null
    && kpi(kg, "per_day").current.value === X.qty_kg_all / 28, JSON.stringify([kpi(a0, "quantity").current.status, kpi(kg, "per_day").current]));
  check("R-05 retours publiés à part en ventes brutes", kpi(a0, "returns").available && kpi(a0, "returns").current.value >= 1,
    JSON.stringify(kpi(a0, "returns")));
  const c0 = a0.contributions;
  // Contrat 1.1 (M06-L07) : hausses, baisses et « autres » portent sur le périmètre COMPARABLE ; les effets de
  // périmètre (nouvelles, absentes, non comparables) sont publiés à part (by_class_points). La réconciliation
  // exigée est donc : comparables (classés + autres) = points comparables, et comparables + périmètre = total.
  const pts = [...c0.positive, ...c0.negative].reduce((s, x) => s + x.points, 0) + c0.others_points;
  const bcp = c0.by_class_points || {};
  const perim = (bcp.nouvelle ?? NaN) + (bcp.absente ?? NaN) + (bcp.non_comparable ?? NaN);
  check("R-06 contributions réconciliées ; points comparables + effets de périmètre = variation totale en %",
    c0.reconciled && Math.abs(pts - bcp.comparable) < 1e-9 && Math.abs(pts + perim - c0.total_points) < 1e-9
    && Math.abs(c0.total_points - kpi(a0, "quantity").variation.pct) < 1e-9,
    JSON.stringify({ pts, perim, tp: c0.total_points, pct: kpi(a0, "quantity").variation.pct }));
  check("R-07 prix-volume réconcilié (CA EUR) ; nouvelles et absentes séparées", eur.price_volume.reconciled,
    JSON.stringify(eur.price_volume.series));
  // grille périodes × comparaisons : 200, JSON strict, aucune valeur NaN / Infinity
  const P = ["last7", "last28", "last30", "mtd", "prev_month", "qtd", "ytd"], C = ["previous", "yoy", "shift364", "none"];
  const bad = [];
  for (const p of P) for (const c of C) for (const m of ["quantity", "revenue"]) {
    const r = await get(ha, { period: p, compare: c, measure: m, grain: p === "ytd" ? "month" : "day" });
    if (r.status !== 200 || !r.body || /NaN|Infinity/.test(r.txt)) bad.push(`${p}/${c}/${m}:${r.status}`);
  }
  check("R-08 56 combinaisons période × comparaison × mesure : 200, JSON strict, aucun NaN", !bad.length, bad.join(" "));
  const yoy = (await get(ha, { compare: "yoy" })).body, s364 = (await get(ha, { compare: "shift364" })).body;
  check("R-09 N-1 = mêmes dates ; 364 jours = autres dates, signalé (jamais présenté comme les mêmes dates)",
    yoy.reference.start === "2024-07-27" && yoy.reference.end === "2024-08-23" && s364.reference.start === "2024-07-28"
    && s364.reference.notes.includes("decalage_364_jours") && yoy.timeseries.align === "date_n_1",
    JSON.stringify([yoy.reference, s364.reference]));
  const mtd = (await get(ha, { period: "mtd" })).body, ov = (await get(ha, { period: "custom", start: "2025-08-01", end: "2025-08-20", compare: "custom", cstart: "2025-07-25", cend: "2025-08-05" })).body;
  check("R-10 mois en cours incomplet signalé ; périodes personnalisées qui se chevauchent et de durées différentes signalées",
    mtd.period.notes.includes("mois_incomplet") && ov.reference.notes.includes("periodes_qui_se_chevauchent") && ov.reference.notes.includes("durees_differentes"),
    JSON.stringify([mtd.period.notes, ov.reference.notes]));
  const hist = (await get(ha, { period: "custom", start: "2023-06-01", end: "2023-06-30" })).body;
  check("R-11 période hors historique : valeur nulle, statut « hors historique », jamais 0",
    kpi(hist, "quantity").current.value === null && kpi(hist, "quantity").current.status === "hors_historique", JSON.stringify(kpi(hist, "quantity").current));
  const errs = await Promise.all([{ period: "custom", start: "2025-08-10", end: "2025-08-01" }, { period: "custom", start: "2020-01-01", end: "2025-08-01" },
    { period: "custom", start: "2025-02-30", end: "2025-03-01" }, { period: "hier" }, { unit: "litre" }].map((o) => get(ha, o)));
  check("R-12 entrées invalides refusées (422) : période inversée, trop longue, date impossible, période inconnue, unité absente",
    errs.every((r) => r.status === 422), errs.map((r) => r.status).join(","));
  const unk = (await get(ha, { store: "M9" })).body;
  check("R-13 magasin inconnu signalé, jamais ignoré en silence", unk.filters.unknown_stores.includes("M9"), JSON.stringify(unk.filters));
  // tableau trié : inconnus en fin, ordre déterministe
  const tb = (await get(ha, { dimension: "series", sort: "ventes", size: 200 })).body.table;
  const firstUnknown = tb.rows.findIndex((x) => x.current === null);
  check("R-14 tri par ventes : valeurs inconnues en fin de liste, jamais classées comme petites valeurs",
    firstUnknown === -1 || tb.rows.slice(firstUnknown).every((x) => x.current === null), JSON.stringify(tb.rows.map((x) => x.current)));
  // export
  const ex = await ha.call("GET", `${A}/sales/export.csv?${qs({ dimension: "product", sort: "code" })}`);
  const bytes = new Uint8Array(await ex.arrayBuffer());              // text() retirerait le BOM
  const csv = new TextDecoder("utf-8", { ignoreBOM: true }).decode(bytes);
  const lines = csv.replace(/^\ufeff/, "").trim().split("\n");
  const head = lines[0].split(";"), iv = head.indexOf("valeur_periode");
  const data = lines.slice(1, -1).map((l) => l.split(";"));
  const sum = data.reduce((s, r) => s + (r[iv] === "" ? 0 : Number(r[iv])), 0);
  check("R-15 export CSV : BOM, no-store, toutes les lignes, somme = indicateur, « 007 » conservé, ligne de mesure",
    bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf && ex.headers.get("cache-control") === "no-store" && sum === X.qty_piece_all
    && data.some((r) => r[0] === "007") && /Mesure : quantité en pièce/.test(lines.at(-1)),
    JSON.stringify({ sum, n: data.length, last: lines.at(-1).slice(0, 80) }));
  // sécurité
  const rv = await get(hv), xv = await hv.call("GET", `${A}/sales/export.csv`);
  check("R-16 lecteur : lecture autorisée, export refusé (403)", rv.status === 200 && xv.status === 403, `${rv.status}/${xv.status}`);
  if (hb) {
    const rb = await get(hb), vb = await hb.call("GET", `${A}/views`);
    check("R-17 autre organisation : 404 sur l'analyse et sur les vues, aucune donnée", rb.status === 404 && vb.status === 404 && !/2025-08/.test(rb.txt), `${rb.status}/${vb.status}`);
  }
  const noCsrf = await fetch(`${base}/api${A}/views`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: "x", params: {} }) });
  check("R-18 vue sans session ni jeton CSRF refusée", [401, 403].includes(noCsrf.status), noCsrf.status);
  // vues : création, doublon, isolement par utilisateur, paramètres inconnus
  const cv = await ha.call("POST", `${A}/views`, { name: "Recette L06 — M1 en kg", params: { period: "last28", compare: "yoy", stores: ["M1"], unit: "kg" } });
  const cvb = await cv.json(); if (cv.status === 201) views.push([ha, cvb.id]);
  const dup = await ha.call("POST", `${A}/views`, { name: "Recette L06 — M1 en kg", params: {} });
  const inj = await ha.call("POST", `${A}/views`, { name: "injection", params: { "__proto__": 1, script: "<b>" } });
  const nl = await (await hn.call("GET", `${A}/views`)).json();
  check("R-19 vues : création 201, doublon 409, paramètre inconnu 422, vues d'un autre utilisateur invisibles",
    cv.status === 201 && dup.status === 409 && inj.status === 422 && !nl.views.some((v) => v.id === cvb.id),
    JSON.stringify([cv.status, dup.status, inj.status, nl.views.length]));

  // ------------------------------------------------------------------ navigateur
  await t.size(1366, 900);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  await t.view(base, S, "sales");
  await t.waitFor("!!document.querySelector('.sa-kpi')", 20000); await sleep(800);
  const page0 = await txt("#sa");
  const kq = await txt(".sa-kpi[data-kpi=quantity] .value");
  check("B-01 écran = API : quantité affichée = total source", kq.replace(/\s/g, "").startsWith(String(X.qty_piece_all)), kq);
  const summ = await txt("[data-sa-summary]");
  check("B-02 synthèse : au plus 3 phrases, aucune causalité, « sans cause établie »",
    summ && !CAUSAL.test(summ) && /sans cause/.test(summ) && summ.split(/[.!?](?:\s+(?=[A-ZÀ-Ý])|\s*$)/).filter((x) => x.trim()).length <= 3, summ);
  check("B-03 mode simple : aucune valeur technique (NaN, code interne, clé brute)", !JARGON.test(page0), (page0.match(JARGON) || [""])[0]);
  const alt = await ev(`(() => { const tb = document.querySelector('#sa-ts')?.closest('.card-body')?.querySelector('table'); return tb ? tb.querySelectorAll('tbody tr').length : -1; })()`);
  check("B-04 graphique = tableau équivalent (une ligne par jour de la période)", alt === 28, alt);
  const sw = await ev(`(() => { const s = document.querySelector('.sa-chart .swatch.dash'); const c = getComputedStyle(s).borderTopColor;
    const v = getComputedStyle(document.documentElement).getPropertyValue('--fc').trim(); return { c, isOrange: /rgb\\((2[0-5]\\d|1[6-9]\\d), (1[0-4]\\d|[5-9]\\d), /.test(c) }; })()`);
  check("B-05 référence en gris (tirets), orange réservé aux prévisions", sw && !sw.isOrange, JSON.stringify(sw));
  const resetHidden = await ev("getComputedStyle(document.querySelector('[data-zoom-reset]')).display === 'none'");
  check("B-06 « Vue initiale » masqué tant que le graphique n'est pas zoomé", resetHidden, resetHidden);
  await shot("l06_analyse_generale");
  // filtres dans l'URL
  await ev(`(() => { const s = document.querySelector('#sa-f select[name=store]'); s.value = 'M1'; s.dispatchEvent(new Event('change', {bubbles: true})); return true; })()`);
  await sleep(300); await t.settled(20000); await t.waitFor("!!document.querySelector('.sa-kpi')", 20000); await sleep(400);
  const h1 = await hash(), k1 = await txt(".sa-kpi[data-kpi=quantity] .value"), chips = await txt(".wq-chips");
  check("B-07 filtre magasin : conservé dans l'URL, filtre actif visible, total = source", /store=M1/.test(h1) && k1.replace(/\s/g, "").startsWith(String(X.qty_piece_m1)) && /M1/.test(chips), `${h1} ${k1}`);
  await ev("document.querySelector('[data-unfilter]')?.click(), true");
  await sleep(300); await t.settled(20000); await t.waitFor("!!document.querySelector('.sa-kpi')", 20000); await sleep(400);
  check("B-08 retrait du filtre en un clic", !/store=/.test(await hash()), await hash());
  // exploration : magasin -> produits, retour arrière conserve l'état
  await route("?tab=store&compare=yoy");
  const storeHash = await hash();
  await ev("document.querySelector('#sa-table tbody th a')?.click(), true");
  await sleep(300); await t.settled(20000); await t.waitFor("!!document.querySelector('.sa-kpi')", 20000); await sleep(400);
  const drill = await hash();
  await t.history(-1); await sleep(300); await t.settled(20000); await t.waitFor("!!document.querySelector('.sa-kpi')", 20000); await sleep(400);
  const back = await hash();
  check("B-09 exploration magasin → produits (comparaison conservée), retour arrière = état précédent",
    /tab=product/.test(drill) && /store=M/.test(drill) && /compare=yoy/.test(drill) && back === storeHash, `${drill} | ${back}`);
  await route("?tab=product");
  await ev("document.querySelector('#sa-table tbody th a')?.click(), true");
  await sleep(300); await t.settled(20000); await t.waitFor("!!document.querySelector('.sa-kpi')", 20000); await sleep(400);
  const links = await ev("document.querySelectorAll('#sa-table a[href*=\"/stocks\"]').length");
  check("B-10 produit → détail magasin × produit avec liens vers la fiche stock et la prévision", /dim=series/.test(await hash()) && links >= 1, `${await hash()} liens=${links}`);
  await shot("l06_produit");
  // tri et filtre du tableau
  await route("?tab=product&sort=code&tq=007");
  const rows007 = await ev("[...document.querySelectorAll('#sa-table tbody tr')].map((r) => r.querySelector('th')?.innerText.split('\\n')[0])");
  check("B-11 tri et filtre du tableau dans l'URL ; code « 007 » conservé", rows007.length === 1 && rows007[0] === "007", JSON.stringify(rows007));
  // unité, mesure, devise
  await route("?unit=kg");
  check("B-12 unité kg : total kg affiché, nommé « kg »", /336\s*kg/.test((await txt(".sa-kpi[data-kpi=quantity] .value")).replace(/\u00a0|\u202f/g, " ")), await txt(".sa-kpi[data-kpi=quantity] .value"));
  await route("?measure=revenue&currency=XOF");
  const pv = await txt(".sa-pv"), notes = await txt(".sa-context");
  check("B-13 CA en XOF : prix-volume affiché, autre devise nommée « aucune conversion »", /Prix et volume/.test(pv) && /aucune conversion/.test(notes), notes.slice(0, 200));
  await shot("l06_prix_volume");
  await route("?compare=none");
  check("B-14 sans comparaison : aucune contribution ni écart affiché", !(await ev("!!document.querySelector('.sa-contrib')")) && /sans comparaison/.test(await txt(".sa-context")), "");
  await route("?compare=shift364");
  check("B-15 364 jours : libellé explicite, jamais « mêmes dates »", /364/.test(await txt(".sa-context")), await txt(".sa-context"));
  await shot("l06_comparaison_364");
  await route("?period=ytd&compare=yoy&grain=month");
  await shot("l06_annuelle");
  check("B-16 année en cours vs N-1 par mois : signalée « année en cours »", /année en cours|en cours/i.test(await txt(".sa-context")), await txt(".sa-context"));
  // réponse lente / navigation rapide : seule la dernière demande s'affiche
  await ev(`(location.hash = ${JSON.stringify(`#/${encodeURIComponent(S)}/sales?store=M1`)}, setTimeout(() => location.hash = ${JSON.stringify(`#/${encodeURIComponent(S)}/sales?unit=kg`)}, 5), true)`);
  await sleep(500); await t.settled(20000); await t.waitFor("!!document.querySelector('.sa-kpi')", 20000); await sleep(800);
  check("B-17 navigation rapide : l'écran correspond à la dernière demande (aucune réponse périmée)",
    /336\s*kg/.test((await txt(".sa-kpi[data-kpi=quantity] .value")).replace(/\u00a0|\u202f/g, " ")), await txt(".sa-kpi[data-kpi=quantity] .value"));
  // vues enregistrées par l'interface
  await route("?period=last7&compare=yoy");
  await ev("document.querySelector('[data-save-view]').click(), true"); await sleep(300);
  await ev(`(() => { const i = document.getElementById('sv-n'); i.value = 'Semaine vs N-1'; document.getElementById('sv-f').requestSubmit(); return true; })()`);
  await sleep(800);
  await route("?tab=views");
  const vl = await txt(".sv-list");
  check("B-18 vue enregistrée depuis l'interface, listée (période relative)", /Semaine vs N-1/.test(vl) && /relative/.test(vl), vl.slice(0, 200));
  await shot("l06_vues_enregistrees");
  await ev("[...document.querySelectorAll('.sv-item a')].find((a) => /Semaine vs N-1/.test(a.innerText))?.click(), true");
  await sleep(300); await t.settled(20000); await t.waitFor("!!document.querySelector('.sa-kpi')", 20000); await sleep(400);
  check("B-19 ouverture d'une vue : mêmes réglages dans l'URL", /period=last7/.test(await hash()) && /compare=yoy/.test(await hash()), await hash());
  const lv = await (await ha.call("GET", `${A}/views`)).json();
  for (const v of lv.views.filter((x) => /Semaine vs N-1/.test(x.name))) views.push([ha, v.id]);
  // mobile, sombre, mode expert
  await t.size(390, 844, 2);
  await route("");
  const ovf = await ev("document.documentElement.scrollWidth - window.innerWidth");
  check("B-20 mobile 390 px : aucun débordement horizontal de la page", ovf <= 1, ovf);
  await shot("l06_mobile");
  await t.size(1366, 900);
  await t.login(base, creds.a, { theme: "dark", mode: "expert" });
  await t.view(base, S, "sales", "?measure=revenue");
  await t.waitFor("!!document.querySelector('.sa-kpi')", 20000); await sleep(800);
  check("B-21 thème sombre + mode expert : contrat et version de données visibles dans la méthode",
    await (async () => { const m = await ev("document.querySelector('.sa-method')?.textContent || ''");
      return !!eur.contract && m.includes(`Contrat ${eur.contract}`) && m.includes(`version de données ${eur.dataset_version_id}`); })(),
    `contrat API ${eur.contract}`);
  await shot("l06_sombre_expert");
  await t.send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: "reduce" }] });
  await t.view(base, S, "sales"); await t.waitFor("!!document.querySelector('.sa-kpi')", 20000); await sleep(600);
  check("B-22 mouvement réduit : page rendue sans erreur", !t.errors.length, t.errors.join(" | "));
  // lecteur dans le navigateur : pas de bouton d'export actif
  await t.login(base, creds.v, { theme: "light", mode: "simple" });
  await t.view(base, S, "sales"); await t.waitFor("!!document.querySelector('.sa-kpi')", 20000); await sleep(600);
  check("B-23 lecteur : analyse visible", (await txt(".sa-kpi[data-kpi=quantity] .value")).length > 0, "");
  check("B-24 aucune erreur JavaScript", !t.errors.length, t.errors.join(" | "));
} catch (e) {
  check("déroulé complet", false, e.stack || e.message);
} finally {
  for (const [h, id] of views) await h.call("DELETE", `${A}/views/${id}`).catch(() => {});
  await t.close(); await br.close();
  const ko = checks.filter((c) => !c.ok).length;
  writeFileSync(join(OUT, "recette_m06_l06.json"), JSON.stringify({ name: "recette_m06_l06", space: S, seed: X.seed, ok: checks.length - ko, total: checks.length, checks }, null, 1));
  console.log(`\n${checks.length - ko}/${checks.length} contrôles réussis`);
  process.exit(ko ? 1 : 0);
}

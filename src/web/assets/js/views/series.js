// Fiche prévisionnelle d'un produit (M06-L07) : tiroir ouvert depuis la liste, lu dans `GET /forecasts/card`
// (aucun entraînement, aucune recommandation). Dix questions : combien, par rapport à avant, comment (méthode),
// avec quelle fiabilité, depuis quand (historique, dernière vente), sur quelles observations, règle Z1, promotions
// lues ou non, même période l'an dernier, et pour le stock (lien, jamais une quantité à commander).
// Zéro ≠ abstention : une série sans prévision a sa fiche, avec son motif. Simulation : comparée à la référence,
// retour à l'état initial en un clic.
import { api } from "../api.js";
import { bandInfo, bandTexts } from "../bands.js";
import { unitLabel } from "../format.js";
import { identity } from "../catalog_logic.js";
import { METHOD, compareToPrevious, measuredThrough, nOf, previousWindow, sumKnown } from "../fc_logic.js";
import { chartAlt, forecastChart, NA, sweep } from "../charts.js";
import {
  $, $$, dateWeek, delta, esc, icon, money, moneyParts, num, openDrawer, pct, PROFILE, PROFILE_EXPERT, profileBadge, reliaBadge,
  spct, toast, toastError, plural,
 } from "../ui.js";

export async function openSeries(c, storeId, product) {
  const existing = $(".drawer");
  const panel = existing && existing.dataset.key === `${storeId}|${product}` ? existing : openDrawer(`
    <div class="drawer-head">
      <div class="space-avatar">${icon("box")}</div>
      <div class="grow"><h2 id="sd-title">${esc(product)}</h2><div class="small muted" id="sd-sub">${storeId === "__single__" ? "" : `Magasin ${esc(storeId)}`}</div></div>
      <span id="sd-badge"></span>
      <button class="btn ghost icon" data-close aria-label="Fermer">${icon("x")}</button>
    </div>
    <div class="drawer-body" id="sd-body">
      <div class="kpis">${'<div class="card kpi"><div class="skel" style="height:12px;width:50%"></div><div class="skel" style="height:26px;width:60%;margin-top:10px"></div></div>'.repeat(4)}</div>
      <div class="card" style="padding:18px"><div class="skel" style="height:320px"></div></div>
    </div>`, () => { sweep(); if (c.params.serie) c.openSeries(null); });
  panel.dataset.key = `${storeId}|${product}`;
  if (existing === panel) return;

  let card, cat;
  const H = [7, 14, 28, 56].includes(+c.params.h) ? +c.params.h : c.horizon;
  try {
    [card, cat] = await Promise.all([api.forecastCard(c.space, storeId, product, H),
      api.catalog.lookup(c.space, [product]).catch(() => null)]);        // référentiel absent : libellé du fichier, sinon le code
  } catch (e) {
    $("#sd-body", panel).innerHTML = `<div class="empty"><div class="ill">${icon("critical", "xl")}</div><h2>Série indisponible</h2><p>${esc(e.message)}</p></div>`;
    return;
  }
  if (panel.dataset.key !== `${storeId}|${product}` || !document.body.contains(panel)) return;   // autre fiche ouverte entre-temps
  // M06-L11 : libellé commercial en titre, code exact conservé (copiable) avec le magasin
  const id = identity({ code: product, store: storeId, catalog: cat?.items?.[product], labels: card.labels });
  $("#sd-title", panel).textContent = id.title;
  $("#sd-sub", panel).innerHTML = [id.codeShown ? `<span class="fi-code" translate="no" title="Code exact de la référence">${esc(id.code)}</span>` : "",
    storeId === "__single__" ? "" : esc(id.store)].filter(Boolean).join(" · ");
  if (!card.detail) { renderAbsent(panel, c, card); return; }
  render(panel, c, card.detail, card);
}

/** Liens vers les autres univers, avec le contexte (magasin, produit). */
function linksHtml(c, card) {
  const st = card.store === "__single__" ? {} : { store: card.store };
  return `<div class="row wrap" style="gap:8px;margin-top:12px">
    <a class="btn sm" href="${c.href("sales", { ...st, products: card.product })}">${icon("chart")}Analyses des ventes</a>
    ${card.links?.inventory ? `<a class="btn sm" href="${c.href("stocks", { tab: "produits", p: `${card.store}|${card.product}` })}">${icon("box")}Situation du stock</a>` : ""}
  </div>`;
}

const qLine = (q, a) => `<div class="fq"><dt>${esc(q)}</dt><dd>${a}</dd></div>`;

/** Réponses factuelles communes (historique, observations, Z1, stock). */
function factsHtml(c, card, { U = () => "" } = {}) {
  const h = card.history || {}, ql = card.quality || {};
  const qual = `${nOf(ql.observed || 0, "jour observé", "jours observés")} sur les ${ql.window_days} derniers jours de données`
    + `${ql.stockout ? `, dont ${num(ql.stockout, 0)} en rupture` : ""}${ql.closed ? ` · ${nOf(ql.closed, "jour fermé", "jours fermés")}` : ""}`
    + `${ql.unknown ? ` · ${nOf(ql.unknown, "jour au statut inconnu", "jours au statut inconnu")}` : ""}${ql.missing_days ? ` · ${nOf(ql.missing_days, "jour sans ligne", "jours sans ligne")}` : ""}.`;
  return [
    qLine("Depuis quand ?", `Ventes du ${esc(dateWeek(h.first_date))} au ${esc(dateWeek(h.last_date))}${h.last_sale ? ` ; dernière vente le ${esc(dateWeek(h.last_sale))}` : " ; aucune vente enregistrée"}.${h.ends_before_data_end ? ` <span class="badge warning">s'arrête avant le ${esc(dateWeek(h.data_end))}</span>` : ""}`),
    qLine("Sur quelles observations ?", esc(qual) + (ql.missing_days || ql.unknown ? " Une absence d'observation n'est pas une vente nulle." : "")),
    card.zero_rule?.applied ? qLine("Pourquoi une prévision nulle ?", `${c.expert ? "Règle Z1 : aucune" : "Aucune"} vente observée sur une longue période. ${esc(card.zero_rule.note)}`) : "",
    qLine("Et pour le stock ?", esc(card.not_an_order)),
  ].join("");
}

/** M06-L08 (D-M06-81) : phrase « Par rapport à avant ? » ; une période incomplète n'est jamais lue comme une tendance. */
function cmpText(cmp, pw, H, expert, uTxt) {
  const q = (v) => `${num(v)}${uTxt(v) ? `\u00a0${esc(uTxt(v))}` : ""}`;
  if (cmp.kind === "comparable") return `${delta(cmp.pct)} vs ${q(pw.sum)} sur les ${H} derniers jours.`;
  if (cmp.kind === "partielle") {
    return `Comparaison partielle : ventes connues sur ${esc(nOf(pw.observed, "jour", "jours"))} seulement des ${H} derniers (${q(pw.sum)}) ; `
      + "les jours manquants ne sont pas comptés comme des ventes nulles, et aucune évolution comparable n'est calculée."
      + (expert && cmp.arith != null ? ` Écart arithmétique sur les seules valeurs disponibles : ${spct(cmp.arith)} (non comparable).` : "");
  }
  return pw.observed ? `Ventes des ${H} derniers jours : ${q(pw.sum)} ; variation non calculable sur une base nulle.`
    : `Aucune vente connue sur les ${H} derniers jours : variation non calculable.`;
}

/** Fiche d'une série SANS prévision : motif, jamais un zéro. */
function renderAbsent(panel, c, card) {
  $("#sd-badge", panel).innerHTML = '<span class="badge critical">Prévision indisponible</span>';
  $("#sd-body", panel).innerHTML = `
    <div class="alert critical" style="margin-bottom:16px"><span class="ic">${icon("critical")}</span><div>
      <div class="t">Aucune prévision pour ce produit</div><div class="d">${esc(card.absence_motif || "")} Ce n'est pas une prévision de zéro vente.</div></div></div>
    <div class="card"><div class="card-body"><dl class="fq-list">${factsHtml(c, card)}</dl>${linksHtml(c, card)}</div></div>`;
}

function render(panel, c, d, card = {}) {
  const H = d.forecast.length;
  const total = sumKnown(d.forecast.map((r) => r.y));            // M06-L10-G : un jour inconnu n'est pas un 0
  const hist = d.history;
  // M06-L08 (D-M06-81) : les H jours CALENDAIRES qui finissent à la fin des données ; un jour inconnu n'est pas un 0
  const pw = previousWindow(hist, H, card.history?.data_end), prevH = pw.sum;
  const cmp = compareToPrevious(total, pw);
  // M04-L08 (ML-30) : un jour sans prix rend le chiffre d'affaires inconnu (jamais compté pour 0)
  const rev = d.forecast.some((r) => r.revenue == null) ? null : d.forecast.reduce((a, r) => a + r.revenue, 0);
  const kf = d.known_future || [];
  const hasPrice = kf.includes("price"), hasPromo = kf.includes("on_promo");
  // prix tiré des tickets de caisse : connu seulement au passé, pas simulable
  const pastPrice = (d.carried_forward || []).includes("price");
  const promoLevel = d.promo_level || 1;
  const binaryPromo = promoLevel <= 1;
  const beyond = H > d.evaluated_horizon;   // non évalué au-delà de l'horizon d'entraînement ; voir aussi `mt` (mesure réelle)
  // produits aux ventes irrégulières : on lit la semaine (erreur et fiabilité hebdomadaires)
  const perWeek = d.read_weekly && d.test.weekly_wape != null;
  const wk = d.week || {};
  // M06-L01 : fourchette affichée seulement si elle existe ; niveau nominal ≠ couverture observée (UX-01)
  const bi = bandInfo(d), bt = bandTexts(bi, { expert: c.expert });
  // M06-L01 (UX-03) : unité de la série, accordée ; jamais « u. » ni unité devinée
  const U = (v) => { const l = unitLabel(d.unit, v); return l ? `<span class="unit">${esc(l)}</span>` : ""; };
  const uTxt = (v) => unitLabel(d.unit, v) || "";

  $("#sd-badge", panel).innerHTML = reliaBadge(perWeek ? d.test.reliability_week : d.test.reliability,
    perWeek ? "Mesurée sur le total de la semaine, sur des mois jamais vus" : "Mesurée sur des mois que le modèle n'avait jamais vus");
  const mt = measuredThrough({ evaluated_horizon: d.evaluated_horizon, horizons: card.horizons });
  const meths = (card.methods || []).filter((m) => m.days);
  const mainM = meths.find((m) => m.method !== "modele") ? meths.filter((m) => m.method !== "modele") : meths;
  const pl = card.plan || {};
  const cmpDays = card.comparable?.days || [];
  const cmpTot = cmpDays.length && cmpDays.every(([, v]) => v != null) ? cmpDays.reduce((a, [, v]) => a + v, 0) : null;
  const fiab = mt === 0 ? "Horizon non évalué : l'erreur n'a pas pu être mesurée sur assez de données."
    : H > mt ? `Erreur mesurée jusqu'à J+${mt} ; au-delà, prévision indicative.` : `Horizon évalué (J+1 à J+${mt}).`;
  const brief = [
    qLine("Combien ?", `${num(total)}${uTxt(total) ? `\u00a0${esc(uTxt(total))}` : ""} au total, du ${esc(dateWeek(d.forecast[0]?.date))} au ${esc(dateWeek(d.forecast[H - 1]?.date))}`.replace(/([^.])$/, "$1.")),
    qLine("Par rapport à avant ?", cmpText(cmp, pw, H, c.expert, uTxt)),
    qLine("Comment ?", mainM.map((m) => `${esc(METHOD[m.method]?.short || m.label)}${meths.length > 1 ? ` (${m.days} j)` : ""}`).join(", ") + (card.model?.label ? ` · modèle ${esc(card.model.label)}` : "")),
    qLine("Avec quelle fiabilité ?", `${esc(fiab)} ${(perWeek ? d.test.weekly_wape : d.test.wape) == null ? "Écart habituel non mesuré pour ce produit." : `Écart habituel ${pct(perWeek ? d.test.weekly_wape : d.test.wape)}${perWeek ? " sur la semaine" : " par jour"}, mesuré sur des mois jamais vus.`}`),
    qLine("Les promotions comptent-elles ?", pl.promotions_used ? "Oui : le modèle actif lit les promotions déclarées dans votre plan." : pl.model_reads_plan === null ? "Inconnu : capacités du modèle illisibles." : pl.promotions_learnable === false ? "Non : votre historique ne contient aucune promotion, aucun effet n'a pu être appris." : "Non : le modèle actif n'utilise pas les promotions ; une promotion déclarée ne change pas cette prévision."
      + (d.plan_days ? ` ${plural(d.plan_days, "jour", "jours")} de votre plan sur la période.` : "")),
    qLine("Même période l'an dernier ?", cmpTot != null ? `${num(cmpTot)}${uTxt(cmpTot) ? `\u00a0${esc(uTxt(cmpTot))}` : ""} (${esc(card.comparable.label)}).` : "Non disponible : pas d'observation sur les mêmes jours, 52 semaines plus tôt."),
    factsHtml(c, card, { U }),
  ].join("");
  $("#sd-body", panel).innerHTML = `
    <section class="card fq-card" aria-label="En bref" style="margin-bottom:16px"><div class="card-body"><dl class="fq-list">${brief}</dl>${linksHtml(c, card)}</div></section>
    <div class="kpis">
      <div class="card kpi"><div class="label">${icon("forecast")}Prévu sur ${H} jours</div>
        <div class="value num">${num(total)}${U(total)}</div>
        <div class="foot">${cmp.kind === "comparable" ? `${delta(cmp.pct)} vs ${H} derniers jours (${num(prevH)})` : cmp.kind === "partielle" ? `<span class="badge warning">comparaison partielle</span> ${esc(nOf(pw.observed, "jour connu", "jours connus"))} sur ${H}` : `${H} derniers jours : aucune vente connue`}</div></div>
      <div class="card kpi"><div class="label">${icon("coins")}Chiffre d'affaires prévu</div>
        <div class="value num">${rev == null ? "—" : (() => { const p = moneyParts(rev, false, d.currency); return `${esc(p.value)}${p.note ? `<span class="unit">${esc(p.note)}</span>` : ""}`; })()}</div>
        <div class="foot">${hasPrice ? "au prix planifié" : pastPrice ? "au dernier prix constaté" : "prix non fourni"}</div></div>
      <div class="card kpi"><div class="label">${icon("target")}Écart habituel</div>
        <div class="value num">${pct(perWeek ? d.test.weekly_wape : d.test.wape)}</div>
        <div class="foot">${perWeek ? `sur le total de la semaine (par jour : ${pct(d.test.wape, 0)})` : "par jour"}, mesuré sur des mois jamais vus${c.expert ? (perWeek ? " (WAPE hebdo test)" : " (WAPE test)") : ""}</div></div>
      ${c.expert && wk.q90 != null ? `<div class="card kpi"><div class="label">${icon("box")}Quantile 90 % des ventes sur 7 jours</div>
        <div class="value num">${num(wk.q90)}${U(wk.q90)}</div>
        <div class="foot">ventes enregistrées des 7 prochains jours (médiane ${num(wk.q50)}${wk.q975 != null ? `, 97,5 % : ${num(wk.q975)}` : wk.q95 != null ? `, 95 % : ${num(wk.q95)}` : ""}) · quantile nominal, étalonnage commun à tous vos produits · ni garantie pour ce produit, ni niveau de service, ni quantité à commander (stock, commandes en cours et délais ignorés) · pour une décision de commande : onglet Stocks</div></div>` : ""}
      <div class="card kpi"><div class="label">${icon("shield")}Tendance</div>
        <div class="value num">${spct(d.test.bias)}</div>
        <div class="foot">${d.test.bias == null ? "" : d.test.bias < -0.03 ? "nos prévisions sont plutôt basses" : d.test.bias > 0.03 ? "nos prévisions sont plutôt hautes" : "ni trop hautes, ni trop basses"}${c.expert ? " (biais test)" : ""}</div></div>
    </div>

    ${d.profile && PROFILE[d.profile] ? `<div class="alert ${d.profile === "smooth" ? "info" : "warning"}" style="margin-bottom:16px"><span class="ic">${icon("info")}</span>
      <div><div class="t">${profileBadge(d.profile, c.expert)} ${esc(PROFILE[d.profile].text)}</div>
      ${c.expert ? `<div class="d">Profil calculé sur la période d'apprentissage : ${esc(PROFILE_EXPERT[d.profile])}.</div>` : ""}</div></div>` : ""}

    <div class="card" style="margin-bottom:16px">
      <div class="card-head">
        <div><h2>Ventes et prévision</h2><div class="sub">${esc(bt.sub)}</div></div>
        <div class="seg" role="group" aria-label="Période affichée">
          <button data-span="28">4 sem.</button><button data-span="56" class="on">8 sem.</button><button data-span="120">4 mois</button></div>
      </div>
      <div class="card-body">
        <div id="sd-chart" class="chart"></div>
        <div class="legend" style="margin-top:10px">
          <span><i class="swatch" style="background:var(--series-1)"></i>Réel</span>
          <span><i class="swatch" style="background:var(--series-2)"></i>Prévision</span>
          ${bt.legend ? `<span><i class="swatch band" style="background:var(--series-2)"></i>${esc(bt.legend)}</span>` : ""}
          <span id="sd-leg-sc" class="hidden"><i class="swatch" style="background:var(--series-3)"></i>Scénario</span>
        </div>
        ${bt.note ? `<p class="small muted" id="sd-band-note" style="margin:8px 0 0">${esc(bt.note)}</p>` : ""}
        ${beyond ? `<div class="alert warning" style="margin-top:12px"><span class="ic">${icon("warning")}</span><div><div class="t">Au-delà de l'horizon d'entraînement (${d.evaluated_horizon} jours)</div>
          <div class="d">Le modèle a été entraîné pour prévoir ${d.evaluated_horizon} jours ; au-delà, la prévision est conservée à titre indicatif et son erreur n'a pas été mesurée.</div></div></div>` : ""}
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div><h2>${hasPrice || hasPromo ? "Planifier prix et promotions" : "Détail jour par jour"}</h2>
        <div class="sub">${hasPrice || hasPromo ? (d.plan_days ? "Les jours de votre plan des promotions sont déjà remplis. " : "") + "Modifiez le plan puis simulez : la prévision de base reste affichée pour comparer." : "Ce modèle n'utilise ni prix ni promotion."}${pastPrice ? (c.expert
          ? " Prix : variable reportée (calculée à partir des ventes, valeur future inconnue) — non simulable."
          : " Vos prix sont calculés à partir de vos ventes passées : on ne peut pas simuler un changement de prix.") : ""}</div></div>
        ${hasPrice || hasPromo ? `<div class="row wrap">
          ${hasPromo ? `<button class="btn sm" data-plan="promo-all">${icon("spark")}Promo toute la période</button>` : ""}
          ${hasPrice ? `<button class="btn sm" data-plan="price-10">Prix −10 %</button>` : ""}
          <button class="btn sm ghost" data-plan="reset">${icon("undo")}Revenir à la prévision de référence</button></div>` : ""}
      </div>
      <div class="card-body flush">
        <div class="table-wrap"><table class="t" id="sd-plan"><caption class="sr-only">Prévision jour par jour de la série</caption>
          <thead><tr><th>Jour</th>${hasPrice ? '<th class="r">Prix</th>' : ""}${hasPromo ? `<th>${binaryPromo ? "Promotion" : "Articles en promo"}</th>` : ""}
            <th class="r" title="Prévision ponctuelle du modèle (ce n'est pas la médiane de la fourchette)">Prévision</th><th class="r" title="Quantiles 10 % et 90 % étalonnés sur la validation : niveau nominal, pas une garantie">${bi.status === "indisponible" ? "Fourchette" : "Fourchette (80 % nominal)"}</th><th class="r sc hidden">Scénario</th><th class="r sc hidden">Écart</th></tr></thead>
          <tbody>${d.forecast.map((r, i) => `<tr data-i="${i}">
            <td class="nowrap">${dateWeek(r.date)}${r.closed ? ` <span class="badge" title="Magasin fermé ce jour-là selon vos jours de fermeture : prévision nulle">fermé</span>` : ""}${r.h > d.evaluated_horizon ? ` <span class="badge info" title="Au-delà de l'horizon d'entraînement : erreur non mesurée">au-delà de l'entraînement</span>` : ""}</td>
            ${hasPrice ? `<td class="r"><input class="input" type="number" step="0.01" min="0.01" name="price" value="${r.price ?? ""}" aria-label="Prix du ${dateWeek(r.date)}"></td>` : ""}
            ${hasPromo ? `<td>${binaryPromo
              ? `<label class="check"><input type="checkbox" name="promo" ${r.promo > 0 ? "checked" : ""}><span class="small">${r.promo > 0 ? "Oui" : "Non"}</span></label>`
              : `<input class="input" type="number" step="1" min="0" name="promo" value="${r.promo ?? 0}" aria-label="Articles en promotion le ${dateWeek(r.date)}">`}</td>` : ""}
            <td class="r strong">${num(r.y)}</td>
            <td class="r muted">${r.lo == null || r.hi == null ? bt.cellEmpty : `${num(r.lo)} – ${num(r.hi)}`}</td>
            <td class="r sc hidden" data-sc></td><td class="r sc hidden" data-gap></td></tr>`).join("")}
          </tbody>
          <tfoot><tr><td class="strong">Total</td>${hasPrice ? "<td></td>" : ""}${hasPromo ? "<td></td>" : ""}
            <td class="r strong num">${num(total)}</td><td></td><td class="r strong sc hidden" data-sc-total></td><td class="r sc hidden" data-gap-total></td></tr></tfoot>
        </table></div>
        ${hasPrice || hasPromo ? `<div class="pager"><span class="small muted" id="sd-note">Aucun scénario simulé.</span>
          <button class="btn primary" id="sd-sim">${icon("play")}Simuler le scénario</button></div>` : ""}
      </div>
    </div>
    ${d.warnings?.length ? `<details style="margin-top:16px"><summary class="small muted" style="cursor:pointer">Hypothèses de calcul (${d.warnings.length})</summary>
      <ul class="small muted">${d.warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul></details>` : ""}`;

  let span = 56, scenario = null;
  const draw = () => {
    sweep();
    const el = $("#sd-chart", panel);
    if (!el) return;
    el.innerHTML = "";
    const h = hist.slice(-span);
    forecastChart(el, { history: h, forecast: d.forecast, scenario });
    // M06-L04 (UX-13) : mêmes valeurs que le tracé ; « — » = sans objet (jour passé ou futur), jamais 0
    const q = (v) => (v == null ? NA : `${num(v)}${uTxt(v) ? `\u00a0${uTxt(v)}` : ""}`);
    const sc = scenario ? Object.fromEntries(scenario.map((x) => [x.date, x.y])) : null;
    chartAlt(el, {
      title: `Ventes réelles des ${h.length} derniers jours et prévision des ${d.forecast.length} prochains jours`,
      head: ["Jour", "Réel", "Prévision", "Fourchette basse", "Fourchette haute", ...(sc ? ["Scénario"] : [])],
      rows: [...h.map((x) => [dateWeek(x.date), q(x.y), "—", "—", "—", ...(sc ? ["—"] : [])]),
        ...d.forecast.map((x) => [dateWeek(x.date), "—", q(x.y), q(x.lo), q(x.hi), ...(sc ? [q(sc[x.date])] : [])])],
    });
  };
  draw();

  $$("[data-span]", panel).forEach((b) => b.addEventListener("click", () => {
    $$("[data-span]", panel).forEach((x) => x.classList.toggle("on", x === b));
    span = +b.dataset.span; draw();
  }));

  const rows = $$("#sd-plan tbody tr", panel);
  rows.forEach((tr) => tr.querySelector("input[type=checkbox]")?.addEventListener("change", (e) => {
    e.target.nextElementSibling.textContent = e.target.checked ? "Oui" : "Non";
  }));
  $$("[data-plan]", panel).forEach((b) => b.addEventListener("click", () => {
    const k = b.dataset.plan;
    rows.forEach((tr, i) => {
      const f = d.forecast[i];
      const pr = tr.querySelector("[name=price]"), po = tr.querySelector("[name=promo]");
      if (k === "reset") {
        clearScenario();
        if (pr) pr.value = f.price ?? "";
        if (po?.type === "checkbox") { po.checked = f.promo > 0; po.dispatchEvent(new Event("change")); } else if (po) po.value = f.promo ?? 0;
      } else if (k === "promo-all" && po) {
        if (po.type === "checkbox") { po.checked = true; po.dispatchEvent(new Event("change")); } else po.value = Math.max(+po.value || 0, Math.round(promoLevel));
      } else if (k === "price-10" && pr && pr.value) pr.value = (Math.round(+pr.value * 0.9 * 100) / 100).toString();
    });
  }));

  // retour à l'état initial : la prévision de référence seule, sans scénario
  function clearScenario() {
    if (!scenario) return;
    scenario = null;
    $$(".sc", panel).forEach((x) => x.classList.add("hidden"));
    $("#sd-leg-sc", panel)?.classList.add("hidden");
    const n = $("#sd-note", panel); if (n) n.textContent = "Aucun scénario simulé : prévision de référence affichée.";
    draw();
  }

  $("#sd-sim", panel)?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    const plan = rows.map((tr, i) => {
      const p = { date: d.forecast[i].date };
      const pr = tr.querySelector("[name=price]"), po = tr.querySelector("[name=promo]");
      if (pr && pr.value !== "") p.price = +pr.value;
      if (po) p.on_promo = po.type === "checkbox" ? (po.checked ? promoLevel : 0) : +po.value || 0;
      return p;
    });
    if (plan.some((p) => p.price != null && !(p.price > 0))) { toast("Prix invalide", "Chaque prix doit être supérieur à 0."); return; }
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner"></span>Calcul…`;
    try {
      const r = await api.simulate(c.space, { store: d.store, product: d.product, horizon: H, plan });
      scenario = r.forecast;
      const st = sumKnown(scenario.map((x) => x.y));
      $$(".sc", panel).forEach((x) => x.classList.remove("hidden"));
      $("#sd-leg-sc", panel).classList.remove("hidden");
      rows.forEach((tr, i) => {
        const s = scenario[i]?.y, b = d.forecast[i].y;
        tr.querySelector("[data-sc]").textContent = num(s);
        tr.querySelector("[data-gap]").innerHTML = b > 0 ? delta((s - b) / b) : "—";
      });
      $("[data-sc-total]", panel).textContent = num(st);
      $("[data-gap-total]", panel).innerHTML = total > 0 ? delta((st - total) / total) : "—";
      const sRev = scenario.some((x) => x.revenue == null) ? null : scenario.reduce((a, x) => a + x.revenue, 0);
      $("#sd-note", panel).innerHTML = `Scénario : <b class="num">${num(st)}</b> ${esc(uTxt(st))} (${spct(total > 0 ? (st - total) / total : null)})` +
        (sRev != null && rev != null ? ` · CA <b class="num">${money(sRev, false, d.currency)}</b> (${spct(rev > 0 ? (sRev - rev) / rev : null)})` : "") +
        // M04-L07 : modèle retenu sans variables planifiées → le scénario est sans effet, et on le dit
        (r.plan_used === false ? `<br><span class="muted">Le modèle retenu n'utilise pas les promotions : ce scénario ne change pas la prévision (ce n'est pas une mesure de l'effet de la promotion).</span>` : "");
      draw();
    } catch (err) {
      toastError(err, "simuler ce scénario");
    } finally {
      btn.disabled = false;
      btn.innerHTML = `${icon("play")}Simuler le scénario`;
    }
  });
}


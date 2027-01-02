// Données : assistant d'import pour non-spécialistes, puis « vos choix » sur les
// données (questions en langage courant) et détails techniques (mode expert).
//
// Principe : on ne demande au client que ce qu'il est seul à savoir, en langage
// courant, avec des exemples tirés de SES données, la réponse recommandée
// pré-cochée et un « je ne sais pas » qui retient cette recommandation.
import { api, ApiError } from "../api.js";
import { $, $$, date, empty, errorCard, esc, icon, num, pct, plural, toast, toastError } from "../ui.js";
import { trainWithConsent } from "./consent.js";
import { historyPage, importHub, overviewPage, qualityPage } from "./data_center.js";
import { isoDatesFr } from "../format.js";

// M03-L09 : un import guidé est une session serveur ; chaque écran fait avancer son état (le serveur refuse
// toute étape sautée). Le récapitulatif précède toute publication ; l'autorisation d'entraîner vient après.
const STEPS = ["Vos fichiers", "Vérification", "Vos réponses", "Récapitulatif", "Validation"];
const ACCEPT = ".csv,.txt,.tsv,.zip,.xlsx,.xlsm";
const FIELD = {
  date: { label: "Date de la vente", help: "Le jour où la vente a eu lieu." },
  product_id: { label: "Produit", help: "Nom, code article ou famille de produits." },
  quantity: { label: "Quantité vendue", help: "Nombre d'unités vendues (les retours en négatif sont acceptés)." },
  store_id: { label: "Magasin", help: "À laisser vide si vous n'avez qu'un magasin." },
  price: { label: "Prix de vente", help: "Prix unitaire. Permet ensuite de tester un changement de prix." },
  on_promo: { label: "Promotion", help: "Oui/non, 0/1, ou nombre d'articles en promotion." },
  stock: { label: "Stock restant le soir", help: "Si le stock était à 0, ce jour-là ne compte pas (rupture)." },
};

export async function render(el, c, alive) {
  const s = c.summary;
  if (s.error) throw new Error(s.error);
  const viewer = !c.readOnly && c.canWrite === false;
  if (!s.has_data && (c.params.tab === "apercu" || (c.params.tab === "importer" && c.params.kind !== "ventes"))) {
    return c.params.tab === "apercu" ? overviewPage(el, c, alive) : importHub(el, c, alive);
  }
  if (!s.has_data) {
    if (c.readOnly || viewer) { el.innerHTML = `<div class="card">${empty({ ic: "data", title: "Aucune donnée",
      ...(viewer ? { text: "Votre rôle dans cet espace permet de consulter, pas d'importer des ventes." } : {}) })}</div>`; return; }
    return wizard(el, c);
  }
  if ((c.params.import === "1" || (c.params.tab === "importer" && c.params.kind === "ventes")) && !c.readOnly && !viewer) return wizard(el, c);
  // M06-L08 : centre de données. `#/data` sans onglet garde la page historique (compatibilité des liens).
  const tab = c.readOnly ? null : c.params.tab;           // démonstration : lecture seule, page historique
  if (tab === "apercu") return overviewPage(el, c, alive);
  if (tab === "importer") return importHub(el, c, alive);
  if (tab === "historique") return historyPage(el, c, alive, { versionsCard });
  el.innerHTML = `<div class="card" style="padding:18px"><div class="skel" style="height:120px"></div></div>`;
  const q = await api.quality(c.space).catch((e) => ({ error: e.message }));
  if (!alive()) return;
  if (tab === "qualite") {
    el.innerHTML = `<div id="dq-res"></div><div id="dq-health"></div>`;
    health($("#dq-health", el), c, q, { versions: false });
    return qualityPage($("#dq-res", el), c, alive);
  }
  health(el, c, q);
}

// ======================================================================
// Questions de validation (partagées : assistant et « vos choix »)
// ======================================================================
const months = (a, b) => Math.max(1, Math.round((new Date(b) - new Date(a)) / (30.4 * 864e5)));
/** « 33 produits dans 54 magasins » (et non 1 729 « produits » : ce sont des couples produit-magasin). */
const catalog = (st, nSeries) => (st?.n_stores > 1 && st?.n_products
  ? `${plural(st.n_products, "produit", "produits")} dans ${num(st.n_stores, 0)} magasins`
  : plural(nSeries ?? st?.n_series, "produit suivi", "produits suivis"));
const affected = (n, multi) => multi ? plural(n, "couple produit-magasin concerné", "couples produit-magasin concernés")
  : plural(n, "produit concerné", "produits concernés");
const seriesName = (r) => `« ${r.product} »${r.store && r.store !== "unique" && r.store !== "__single__" ? ` au magasin ${r.store}` : ""}`;
const years = (m) => (m >= 24 ? `${String(Math.round(m / 6) / 2).replace(".", ",")} ans` : `${m} mois`);

/** Confiance de la reconnaissance d'une colonne (0-1). Simple : un mot seulement quand il faut
 *  vérifier ; Expert : le score. */
const confLevel = (x) => (x >= 0.75 ? "sure" : x >= 0.5 ? "probable" : "check");
const confTag = (x, expert) => {
  if (x == null) return "";
  // indice heuristique (nom, contenu, corrections retenues) : jamais affiché comme un pourcentage ni une probabilité
  const lv = confLevel(x);
  if (expert) return ` <span class="badge ${lv === "sure" ? "good" : lv === "probable" ? "info" : "warning"}" title="Indice de reconnaissance (nom de la colonne, contenu, corrections retenues) : ce n'est pas une probabilité">${lv === "sure" ? "Forte correspondance" : lv === "probable" ? "Correspondance probable" : "Vérification nécessaire"}</span>`;
  return lv === "check" ? ' <span class="badge warning">Vérification nécessaire</span>' : lv === "probable" ? ' <span class="badge info">Correspondance probable</span>' : "";
};

/** Fichiers d'un glisser-déposer, dossiers parcourus récursivement. */
async function walk(entries, out = []) {
  for (const en of entries) {
    if (en.isFile) out.push(await new Promise((res) => en.file((f) => res({ file: f, path: en.fullPath.replace(/^\//, "") }), () => res(null))));
    else if (en.isDirectory) {
      const reader = en.createReader();
      let batch;
      do {
        batch = await new Promise((res) => reader.readEntries(res, () => res([])));
        await walk(batch, out);
      } while (batch.length);
    }
  }
  return out.filter(Boolean);
}

function choice(name, value, title, text, { checked, recommended, disabled } = {}) {
  return `<label class="choice"><input type="radio" name="${name}" value="${value}" ${checked ? "checked" : ""} ${disabled ? "disabled" : ""}>
    <div><div class="strong">${title}${recommended ? ` <span class="badge accent" style="margin-left:4px">Recommandé</span>` : ""}</div>
    <div class="small muted">${text}</div></div></label>`;
}

// Diagnostic qualité de l'import (M03-L04) : le serveur décrit, l'utilisateur décide ; rien n'est publié avant.
const QA_OPTION = {
  keep: "Conserver tel quel", exclude: "Écarter ces lignes", keep_distinct: "Garder les codes séparés",
  merge: "Regrouper ces codes", unknown: "Laisser inconnu", closed: "Magasin fermé ce jour-là",
  net: "Utiliser les ventes nettes", returns: "Ce sont des retours", corrections: "Ce sont des corrections",
};
const QA_SEVERITY = { BLOCKER: "Bloquant", ERROR: "À décider", WARNING: "À vérifier", INFO: "Pour information" };
function qualityCard(rep, chosen) {
  if (!rep) return "";
  const all = rep.anomalies || [], pending = new Set(rep.pending || []);
  const ask = all.filter((a) => a.needs_confirmation && (a.options || []).length && a.severity !== "BLOCKER");
  const info = all.filter((a) => !ask.includes(a));
  const n = rep.counts || {};
  const opt = (a) => (a.options || []).map((o) => choice(`qa-${a.id}`, o, esc(QA_OPTION[o] || o),
    o === a.default ? "Choix appliqué si vous ne changez rien." : "", { checked: (chosen[a.id] || a.default) === o, recommended: o === a.default })
    .replace('type="radio"', `type="radio" data-qa="${esc(a.id)}"`)).join("");
  return `<div class="card" id="qdiag"><div class="card-head"><div><h2>Question 3 · Ce que nous avons trouvé dans votre fichier</h2>
      <div class="sub">${n.received ?? "?"} lignes lues : ${n.accepted ?? "?"} acceptées, ${n.quarantined ?? 0} en quarantaine, ${n.excluded ?? 0} écartées. Rien n'est importé avant vos réponses.</div></div></div>
    <div class="card-body stack tight">
      ${ask.map((a) => `<div class="stack tight" style="margin-bottom:10px"><p class="strong">${pending.has(a.id) && !chosen[a.id] ? `${icon("warning")} ` : ""}${esc(a.description)}</p>
        <div class="small muted">${esc(a.consequence || "")} ${esc(a.action || "")}${(a.examples || []).length ? ` Exemples : ${a.examples.map(esc).join(", ")}.` : ""}</div>
        ${opt(a)}</div>`).join("")}
      ${info.length ? `<details><summary class="small strong" style="cursor:pointer">Autres constats · ${info.length}</summary><ul class="small">${info.map((a) =>
        `<li><b>${esc(QA_SEVERITY[a.severity] || a.severity)}</b> · ${esc(a.description)} ${esc(a.action || "")}</li>`).join("")}</ul></details>` : ""}
    </div></div>`;
}

/** Questions générées depuis l'audit qualité. `cur` : réponses actuelles (null = recommandations). */
function decisionCards(q, cur, { disabled = false, numbered = true, multi = false } = {}) {
  const cards = [];
  const corrupted = q.rows.filter((r) => q.corrupted.includes(r.key));
  if (corrupted.length) {
    const ex = corrupted[0];
    const peer = ex.level_vs_peers ? ex.median / ex.level_vs_peers : null;
    const why = peer != null && ex.level_vs_peers > 1
      ? `vend en moyenne <b>${num(ex.median)}</b> unités par jour, alors que le même produit se vend autour de <b>${num(peer)}</b> dans vos autres magasins`
      : ex.growth_ratio ? `voit ses ventes multipliées par <b>${num(ex.growth_ratio, 0)}</b> d'un coup, sans retour à la normale`
        : "a des ventes sans commune mesure avec le reste";
    const sel = cur?.exclude ?? "exclude";
    cards.push(`<div class="card" data-q="exclude">
      <div class="card-head"><div><h2>${numbered ? `Question ${cards.length + 1} · ` : ""}Des chiffres qui semblent anormaux</h2>
        <div class="sub">${affected(corrupted.length, multi)}</div></div>${icon("warning", "lg")}</div>
      <div class="card-body stack tight">
        <p>Par exemple, ${esc(seriesName(ex))} ${why}. C'est souvent une erreur de saisie ou d'unité (des grammes au lieu de pièces, un code article réutilisé…).</p>
        <p class="strong" style="margin-top:4px">Que voulez-vous faire de ${corrupted.length > 1 ? "ces produits" : "ce produit"} ?</p>
        ${choice("q-exclude", "exclude", "Les mettre de côté", "Ils ne serviront pas à apprendre et ne seront pas prévus. Vous pourrez revenir sur ce choix.", { checked: sel === "exclude", recommended: true, disabled })}
        ${choice("q-exclude", "keep", "Les garder : ces chiffres sont justes", "Par exemple un très gros client ou un changement d'unité voulu.", { checked: sel === "keep", disabled })}
        ${corrupted.length > 1 ? `<details><summary class="small muted" style="cursor:pointer">Voir les ${corrupted.length} produits</summary>
          <ul class="small">${corrupted.map((r) => `<li>${esc(seriesName(r))} — ${num(r.median)} / jour en moyenne</li>`).join("")}</ul></details>` : ""}
      </div></div>`);
  }
  if (q.collapsed_total) {
    const ex = q.collapsed_examples?.[0];
    const sel = cur?.unreliable ?? "ignore";
    cards.push(`<div class="card" data-q="unreliable">
      <div class="card-head"><div><h2>${numbered ? `Question ${cards.length + 1} · ` : ""}Des mois où les ventes disparaissent</h2>
        <div class="sub">${affected(q.collapsed_series, multi)} · ${plural(q.collapsed_total, "période", "périodes")}</div></div>${icon("calendar", "lg")}</div>
      <div class="card-body stack tight">
        <p>Les ventes tombent presque à zéro pendant un mois ou plus, puis reprennent normalement.${ex ? ` Par exemple ${esc(seriesName(ex))}, du ${date(ex.start)} au ${date(ex.end)} (${months(ex.start, ex.end)} mois).` : ""}
          Cela arrive quand les ventes n'ont pas été enregistrées : caisse en panne, export incomplet, changement de logiciel…</p>
        <p class="strong" style="margin-top:4px">À votre avis, que s'est-il passé ?</p>
        ${choice("q-unreliable", "ignore", "Les ventes n'ont pas été enregistrées", "Ces périodes seront ignorées : elles ne fausseront pas les prévisions.", { checked: sel === "ignore", recommended: true, disabled })}
        ${choice("q-unreliable", "keep", "Il n'y a vraiment rien eu de vendu", "Rupture de stock, travaux, fermeture… Ces jours compteront comme zéro vente.", { checked: sel === "keep", disabled })}
        ${choice("q-unreliable", "idk", "Je ne sais pas", "Nous retenons la réponse la plus fréquente : ventes non enregistrées.", { checked: sel === "idk", disabled })}
      </div></div>`);
  }
  const nonProd = q.non_products || [];
  if (nonProd.length) {
    const prods = [...new Set(q.rows.filter((r) => nonProd.includes(r.key)).map((r) => r.product))];
    const sel = cur?.nonprod ?? "exclude";
    cards.push(`<div class="card" data-q="nonprod">
      <div class="card-head"><div><h2>${numbered ? `Question ${cards.length + 1} · ` : ""}Des lignes qui ne sont pas des produits</h2>
        <div class="sub">${plural(prods.length, "code", "codes")} : ${prods.slice(0, 8).map((p) => `« ${esc(p)} »`).join(", ")}${prods.length > 8 ? "…" : ""}</div></div>${icon("info", "lg")}</div>
      <div class="card-body stack tight">
        <p>Ces codes ressemblent à des frais de port, des remises, des frais bancaires, des ajustements ou des saisies manuelles plutôt qu'à des articles vendus. Les prévoir n'aurait pas de sens et fausserait la mesure de nos erreurs.</p>
        <p class="strong" style="margin-top:4px">Que voulez-vous en faire ?</p>
        ${choice("q-nonprod", "exclude", "Les mettre de côté", "Ils ne serviront pas à apprendre et ne seront pas prévus. Vous pourrez revenir sur ce choix.", { checked: sel === "exclude", recommended: true, disabled })}
        ${choice("q-nonprod", "keep", "Les garder : ce sont de vrais produits", "Ils seront prévus comme les autres.", { checked: sel === "keep", disabled })}
      </div></div>`);
  }
  if (q.inactive?.length) {
    cards.push(`<div class="alert info"><span class="ic">${icon("info")}</span><div>
      <div class="t">${plural(q.inactive.length, "produit ne se vend plus", "produits ne se vendent plus")} depuis plusieurs mois</div>
      <div class="d">Rien à décider : leurs prévisions resteront proches de zéro. S'ils reviennent en rayon, les prévisions suivront après la prochaine mise à jour.</div></div></div>`);
  }
  if (!corrupted.length && !q.collapsed_total && !nonProd.length) {
    cards.unshift(`<div class="alert good"><span class="ic">${icon("good")}</span><div><div class="t">Nous n'avons rien trouvé d'anormal dans vos ventes</div>
      <div class="d">Aucune question à vous poser : vos données sont prêtes.</div></div></div>`);
  }
  return cards.join("");
}

function readDecisions(root) {
  const v = (n) => $(`input[name="${n}"]:checked`, root)?.value;
  return { exclude: v("q-exclude"), unreliable: v("q-unreliable"), nonprod: v("q-nonprod") };
}

async function applyDecisions(c, q, d) {
  if (d.exclude || d.nonprod) {
    // exclusions décidées ailleurs conservées ; chaque question ne touche que ses propres séries
    const nonProd = q.non_products || [];
    const decided = (list, answer) => (answer ? (answer === "exclude" ? list : []) : list.filter((k) => q.excluded.includes(k)));
    const other = q.excluded.filter((k) => !q.corrupted.includes(k) && !nonProd.includes(k));
    await api.setExclusions(c.space, [...new Set([...other, ...decided(q.corrupted, d.exclude), ...decided(nonProd, d.nonprod)])]);
  }
  if (d.unreliable) await api.setUnreliable(c.space, d.unreliable !== "keep");
}

const currentDecisions = (q) => ({
  exclude: q.corrupted.length && q.corrupted.every((k) => q.excluded.includes(k)) ? "exclude" : "keep",
  nonprod: (q.non_products || []).length && q.non_products.every((k) => q.excluded.includes(k)) ? "exclude" : "keep",
  unreliable: q.unreliable_applied ? "ignore" : "keep",
});

/** Durée indicative de préparation (mesurée : ~2 min pour 10 000 lignes, ~1 h 30 pour 2,5 millions). */
function estimate(rows) {
  const m = 2 + (rows || 0) / 30000;
  if (m < 5) return "quelques minutes";
  if (m < 50) return `environ ${Math.round(m / 5) * 5} minutes`;
  const h = m / 60;
  return `environ ${h < 1.25 ? "1 heure" : `${String(Math.round(h * 2) / 2).replace(".", ",")} heures`}`;
}

async function prepare(c, btn) {
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner"></span>Lancement…`;
  const s = c.summary || {};
  try {
    if (!(await trainWithConsent(c, s.data_start ? { start: date(s.data_start), end: date(s.data_end) } : undefined))) {
      btn.disabled = false;
      btn.innerHTML = `${icon("play")}Préparer mes prévisions`;
      return;
    }
    toast("Préparation lancée", "Vous pouvez continuer à utiliser l'application ; nous vous prévenons à la fin.", 6000);
    await c.reloadSummary();
    c.go("dashboard");
  } catch (err) {
    toastError(err, "lancer la préparation des prévisions");
    btn.disabled = false;
    btn.innerHTML = `${icon("play")}Réessayer`;
  }
}

// ======================================================================
// Vue « Données » d'un espace alimenté
// ======================================================================
function health(el, c, q, { versions = true } = {}) {
  const s = c.summary;
  const viewer = !c.readOnly && c.canWrite === false;          // lecteur : consultation seule
  const st = s.stats || {};
  const running = s.job && ["running", "queued", "claimed", "cancelling"].includes(s.job.state);
  const stores = st.n_stores || 1;
  const head = `
    <div class="page-head">
      <div><h1>Vos données</h1><p>${c.readOnly ? "Espace de démonstration, en lecture seule. Créez un espace pour importer vos propres ventes."
        : `${catalog(st, s.n_series)}, du ${date(s.data_start)} au ${date(s.data_end)}${s.upload ? ` · fichier « ${esc(s.upload)} »` : ""}`}</p></div>
      ${c.readOnly || viewer ? "" : `<div class="row wrap"><a class="btn" href="${c.href("data", { tab: "importer", kind: "ventes" })}">${icon("upload")}Importer des ventes plus récentes</a>
        <button class="btn primary" id="prep" ${running ? "disabled" : ""}>${icon(running ? "clock" : "refresh")}${running ? "Préparation en cours" : "Mettre à jour les prévisions"}</button></div>`}
    </div>`;

  if (q.error) {
    el.innerHTML = (versions ? head : "") + `<div class="card"><div class="card-body small muted">${icon("info")} Analyse des données indisponible : ${esc(q.error)}</div></div>`;
  } else {
    const tech = technical(q, s, st);
    el.innerHTML = (versions ? head : "") + `
      <div class="grid g-main" style="align-items:start;margin-bottom:16px">
        <div class="stack" id="dec">
          <div><h2>Vos choix sur ces données</h2><p class="small muted" style="margin-top:2px">Nous avons analysé vos ventes. ${c.readOnly ? "" : "Vous pouvez changer d'avis à tout moment."}</p></div>
          ${decisionCards(q, currentDecisions(q), { disabled: c.readOnly || viewer, numbered: false, multi: stores > 1 })}
          ${c.readOnly || viewer ? "" : `<div class="row hidden" id="dec-bar"><span class="small muted grow">Vos réponses ont changé.</span>
            <button class="btn" id="dec-cancel">Annuler</button><button class="btn primary" id="dec-save">${icon("check")}Enregistrer mes choix</button></div>`}
        </div>
        ${summaryCard(s, st)}
      </div>
      ${c.readOnly || viewer ? "" : `<p class="small muted" style="margin:0 0 16px">Promotions et prix annoncés : <a href="${c.href("events")}">Prévoir › Événements à venir</a>.</p>`}
      ${c.readOnly ? "" : `<div id="calendar" style="margin-bottom:16px"></div>`}
      ${c.readOnly || !versions ? "" : `<div id="versions" style="margin-bottom:16px"></div>`}
      ${c.expert ? `<h2 style="margin:24px 0 12px">Détails techniques</h2>${tech}`
        : `<details class="card" style="padding:14px 18px"><summary class="strong" style="cursor:pointer">Détails techniques <span class="muted small" style="font-weight:400">— découpage, qualité série par série, mise de côté manuelle</span></summary>
          <div style="margin-top:16px">${tech}</div></details>`}`;
    wireDecisions(el, c, q);
    wireQuality(el, c, q);
    if (!c.readOnly) calendarCard($("#calendar", el), c, viewer, running);
    if (!c.readOnly) versionsCard($("#versions", el), c, viewer, running);
  }
  $("#prep", el)?.addEventListener("click", (e) => prepare(c, e.currentTarget));
}

// ======================================================================
// Jours de fermeture (consolidation métier M04, ML-55) : déclarés par vous, jamais devinés
// ======================================================================
const WEEKDAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"];
const todayIso = () => new Date().toISOString().slice(0, 10);

function calendarEntry(e, cols) {
  const where = cols.filter((k) => e[k] != null).map((k) => `${k === "store_id" ? "magasin" : esc(k)} ${esc(e[k])}`).join(", ") || "tous les magasins";
  const what = e.kind === "weekly_closed" ? `Fermé chaque ${e.weekdays.map((d) => WEEKDAYS[d]).join(", ")}`
    : e.kind === "closed" ? `Fermeture du ${date(e.start)} au ${date(e.end)}` : `Ouverture exceptionnelle du ${date(e.start)} au ${date(e.end)}`;
  const period = e.kind === "weekly_closed" && (e.start || e.end) ? ` (${e.start ? `depuis le ${date(e.start)}` : ""}${e.end ? ` jusqu'au ${date(e.end)}` : ""})` : "";
  return `${what}${period} · ${where} · connue depuis le ${date(e.known_since)} · ${esc(e.source)}`;
}

async function calendarCard(slot, c, viewer, running) {
  if (!slot) return;
  let v;
  try { v = await api.calendar(c.space); } catch (e) {
    slot.innerHTML = errorCard(e, "lire les jours de fermeture");      // M06-L10-J (UX-105) : annoncée, explication et action
    return;
  }
  const entries = v.calendar?.entries || [];
  const props = v.proposals || [];
  const edit = v.editable && !viewer && !running;
  const cols = v.scope_columns || [];
  const list = entries.length ? `<ul class="small" style="margin:0;padding-left:18px">${entries.map((e, i) => `<li data-cal="${i}">${calendarEntry(e, cols)}
      ${edit ? ` <button class="btn small" data-cal-remove="${i}">Retirer</button>` : ""}</li>`).join("")}</ul>`
    : `<p class="small muted" style="margin:0">Aucun jour de fermeture déclaré : tous les jours sont prévus comme des jours ouverts.</p>`;
  const prop = props.length ? `<div style="margin-top:12px"><div class="strong small">À confirmer</div>
      <ul class="small" style="margin:4px 0 0;padding-left:18px">${props.map((p, i) => `<li>${p.store_id ? `Magasin ${esc(p.store_id)} : ` : ""}aucune vente le ${esc(p.weekday_label)}
        sur ${num(p.weeks, 0)} semaines (${date(p.first)} → ${date(p.last)}). <span class="muted">${esc(p.evidence)}.</span>
        ${edit ? `<label class="xs">connue depuis <input type="date" data-prop-date="${i}" value="${todayIso()}"></label>
        <button class="btn small" data-prop="${i}">Confirmer cette fermeture</button>` : ""}</li>`).join("")}</ul></div>` : "";
  slot.innerHTML = `<div class="card"><div class="card-head"><div><h2>Jours de fermeture</h2>
      <div class="sub">Un jour sans vente n'est pas forcément un jour fermé : Horizon ne décide jamais seul d'une fermeture. Les fermetures que vous confirmez sont prévues à zéro.</div></div></div>
    <div class="card-body">${list}${prop}
      ${running ? `<p class="small muted">${icon("clock")} Modification indisponible pendant une préparation des prévisions.</p>` : ""}
      ${entries.length || props.length ? `<p class="xs muted" style="margin:10px 0 0">« Connue depuis » : date à partir de laquelle vous saviez que le magasin serait fermé. Les vérifications passées n'en tiennent compte qu'à partir de cette date.</p>` : ""}</div></div>`;
  const save = async (next, btn, done) => {
    btn.disabled = true;
    try {
      await api.setCalendar(c.space, next.length ? { version: 1, entries: next } : null);
      toast("Jours de fermeture enregistrés", done, 6000, "good");
      c.refresh();
    } catch (e) { btn.disabled = false; toastError(e, "l'enregistrement des jours de fermeture"); }
  };
  slot.querySelectorAll("button[data-cal-remove]").forEach((b) => b.addEventListener("click", () => {
    const i = Number(b.dataset.calRemove);
    save(entries.filter((_, k) => k !== i), b, "Relancez la préparation des prévisions pour que les vérifications en tiennent compte.");
  }));
  slot.querySelectorAll("button[data-prop]").forEach((b) => b.addEventListener("click", () => {
    const i = Number(b.dataset.prop);
    const p = props[i];
    const since = slot.querySelector(`input[data-prop-date="${i}"]`)?.value || todayIso();
    const scope = Object.fromEntries(cols.filter((k) => p[k] != null).map((k) => [k, p[k]]));
    const entry = { kind: "weekly_closed", weekdays: p.weekdays, ...scope, known_since: since,
      source: "fermeture confirmée par l'utilisateur (proposition Horizon)" };
    save([...entries, entry], b, "Ces jours seront prévus à zéro. Relancez la préparation des prévisions pour que les vérifications en tiennent compte.");
  }));
}

// ======================================================================
// Versions des données (M03-L06) : consultation et retour arrière, sans refonte de la page
// ======================================================================
const MODEL_STATE = {
  no_model: "Aucun modèle entraîné pour l'instant.",
  aligned: "Le modèle en service a été entraîné sur la version active.",
  different: "Le modèle en service a été entraîné sur une autre version : relancez la préparation pour l'aligner.",
  unreadable: "Le modèle en service est illisible : relancez la préparation des prévisions.",
  unknown: "Le modèle en service est antérieur au suivi des versions : sa version de données est inconnue.",
};

export async function versionsCard(slot, c, viewer, running) {
  if (!slot) return;
  let v;
  try { v = await api.versions(c.space); } catch (e) {
    slot.innerHTML = errorCard(e, "lire l'historique des versions");      // M06-L10-J (UX-105) : annoncée, explication et action
    return;
  }
  if (v.status === "unversioned") {
    slot.innerHTML = `<div class="card"><div class="card-head"><div><h2>Versions de vos données</h2></div></div><div class="card-body small muted">
      Le suivi des versions commencera au prochain import : vos données actuelles seront alors conservées comme version « historique ».</div></div>`;
    return;
  }
  const rows = v.versions.map((x) => {
    const kind = x.kind === "historical" ? "historique" : x.kind === "assembly" ? "plusieurs fichiers" : "import";
    const src = (x.sources || []).map((s) => esc(s.name)).join(", ") || "—";
    const integ = x.integrity === "ok" ? `<span class="badge good">intacte</span>` : `<span class="badge critical">altérée</span>`;
    const models = x.models?.length ? plural(x.models.length, "modèle", "modèles") : "—";
    const act = x.current ? `<span class="badge info">active</span>`
      : viewer || !x.can_restore ? "" : `<button class="btn small" data-vid="${esc(x.dataset_version_id)}" ${running ? "disabled" : ""}>Revenir à cette version</button>`;
    return `<tr><td>${x.created_at ? date(x.created_at.slice(0, 10)) : "—"}</td><td>${kind}</td><td>${src}</td>
      <td class="r">${x.rows != null ? num(x.rows, 0) : "—"}</td><td>${x.period ? `${date(x.period[0])} → ${date(x.period[1])}` : "—"}</td>
      <td>${integ}</td><td>${models}</td><td>${act}</td></tr>`;
  }).join("");
  slot.innerHTML = `<div class="card"><div class="card-head"><div><h2>Versions de vos données</h2>
      <div class="sub">Chaque import est conservé tel quel. ${esc(MODEL_STATE[v.model_status?.state] || "")}</div></div></div>
    <div class="table-wrap"><table class="t"><caption class="sr-only">Versions de vos données</caption><thead><tr><th>Date</th><th>Origine</th><th>Fichiers</th><th class="r">Lignes</th>
      <th>Période</th><th>Intégrité</th><th>Modèles liés</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>
    ${running ? `<div class="card-body small muted">${icon("clock")} Retour arrière indisponible pendant une préparation des prévisions.</div>` : ""}</div>`;
  slot.querySelectorAll("button[data-vid]").forEach((b) => b.addEventListener("click", async () => {
    if (!confirm("Revenir à cette version des données ? La version actuelle reste conservée et le modèle en service n'est pas modifié.")) return;
    b.disabled = true;
    try {
      const r = await api.activateVersion(c.space, b.dataset.vid, v.current);
      toast("Version restaurée", MODEL_STATE[r.model_status?.state] || "", 6000, "good");
      await c.reloadSummary();
      c.refresh();
    } catch (e) { b.disabled = false; toastError(e, "le retour à cette version"); }
  }));
}

function summaryCard(s, st) {
  const span = s.data_start ? months(s.data_start, s.data_end) : 0;
  const rows = [
    ["Période", s.data_start ? `${date(s.data_start)} → ${date(s.data_end)} (${years(span)})` : "—"],
    ...(st.n_stores > 1 && st.n_products ? [["Produits", num(st.n_products, 0)], ["Magasins", num(st.n_stores, 0)],
      ["Couples produit-magasin", num(s.n_series, 0)]] : [["Produits suivis", num(s.n_series, 0)]]),
    ["Jours sans vente", st.zero_share != null ? pct(st.zero_share) : "—"],
    ["Prix fournis", s.known_future?.includes("price") ? "oui" : "non"],
    ["Promotions fournies", s.known_future?.includes("on_promo") ? "oui" : "non"],
    ["Stock fourni", s.has_stock ? "oui" : "non"],
  ];
  const verdict = span >= 24 ? ["good", "Historique idéal", "Au moins deux ans : les effets de saison sont bien appris."]
    : span >= 12 ? ["warning", "Historique correct", "Entre un et deux ans : chaque saison n’a été vue qu’une fois, son effet reste approximatif."]
      : ["serious", "Historique court", "Moins d'un an : les prévisions seront moins sûres. Ajoutez de l'historique si possible."];
  return `<div class="card"><div class="card-head"><h2>En résumé</h2></div><div class="card-body">
    <div class="alert ${verdict[0]}" style="margin-bottom:12px"><span class="ic">${icon(verdict[0] === "good" ? "good" : "warning")}</span><div><div class="t">${verdict[1]}</div><div class="d">${verdict[2]}</div></div></div>
    <dl class="dl">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>
    ${!s.has_stock ? `<p class="xs muted" style="margin-top:12px">Astuce : ajouter le stock du soir à vos exports, même dans un fichier à part, permet d'ignorer les jours de rupture, où la vente ne reflète pas la demande.</p>` : ""}
    ${s.sources?.tables?.length ? `<div style="margin-top:14px"><div class="small strong">Fichiers utilisés</div>
      <ul class="xs" style="margin:6px 0 0;padding-left:16px">${s.sources.tables.map((t) => `<li><span class="${t.role === "other" ? "muted" : ""}">${esc(t.name)}</span> — ${esc(t.role_label)}</li>`).join("")}</ul>
      <div class="xs muted" style="margin-top:4px">Les originaux sont conservés tels quels dans l'espace.</div></div>` : ""}
  </div></div>`;
}

function wireDecisions(el, c, q) {
  const box = $("#dec", el), bar = $("#dec-bar", el);
  if (!bar) return;
  const init = currentDecisions(q);
  const norm = (d) => ({ exclude: d.exclude, nonprod: d.nonprod, unreliable: d.unreliable === "idk" ? "ignore" : d.unreliable });
  box.addEventListener("change", () => {
    const d = norm(readDecisions(box));
    bar.classList.toggle("hidden", ["exclude", "nonprod", "unreliable"].every((k) => (d[k] ?? init[k]) === init[k]));
  });
  $("#dec-cancel", el).addEventListener("click", () => c.refresh());
  $("#dec-save", el).addEventListener("click", async (e) => {
    const b = e.currentTarget;
    b.disabled = true;
    try {
      await applyDecisions(c, q, norm(readDecisions(box)));
      await c.reloadSummary();
      await c.refresh();
      toast("Choix enregistrés", "Mettez à jour les prévisions pour qu'ils soient pris en compte.", 7000);
    } catch (err) { toastError(err, "enregistrer vos choix"); b.disabled = false; }
  });
}

// ---------------------------------------------------------------- Détails techniques
function technical(q, s, st) {
  const plan = s.plan;
  return `
    <div class="kpis">
      <div class="card kpi"><div class="label">${icon("calendar")}Période couverte</div>
        <div class="value num" style="font-size:20px">${date(s.data_start)} → ${date(s.data_end)}</div>
        <div class="foot">${st.days ? `${num(st.days, 0)} jours` : ""}${plan?.profile ? ` · profil ${esc(plan.profile)}` : ""}</div></div>
      <div class="card kpi"><div class="label">${icon("box")}Séries magasin × produit</div>
        <div class="value num">${num(s.n_series, 0)}</div>
        <div class="foot">${st.n_stores ? `${plural(st.n_stores, "magasin", "magasins")} · ${plural(st.n_products, "produit", "produits")}` : ""}</div></div>
      <div class="card kpi"><div class="label">${icon("table")}Lignes</div>
        <div class="value num">${st.rows_out ? num(st.rows_out, 0) : "—"}</div>
        <div class="foot">${st.rows_in ? `depuis ${num(st.rows_in, 0)} lignes déposées` : ""}</div></div>
      <div class="card kpi"><div class="label">${icon("info")}Jours à zéro vente</div>
        <div class="value num">${pct(st.zero_share)}</div>
        <div class="foot">${st.stockout_days != null ? `${num(st.stockout_days, 0)} jours de rupture ignorés` : "pas de colonne stock"}</div></div>
    </div>
    ${plan ? timeline(plan) : ""}
    ${s.notes?.length ? `<div class="card" style="margin-bottom:16px"><div class="card-head"><h2>Notes d'import</h2></div>
      <div class="card-body"><ul class="small" style="margin:0;padding-left:18px">${s.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></div></div>` : ""}
    ${q.collapsed_total ? `<div class="card" style="margin-bottom:16px"><div class="card-head"><div><h2>Périodes non enregistrées détectées</h2>
      <div class="sub">${plural(q.collapsed_total, "période", "périodes")} · ${plural(q.collapsed_series, "série", "séries")} · ${q.unreliable_applied ? `${num(q.unreliable_applied, 0)} ignorées` : "comptées comme zéro vente"}</div></div></div>
      <div class="card-body flush"><div class="table-wrap" style="max-height:240px"><table class="t"><caption class="sr-only">Périodes non enregistrées détectées</caption><thead><tr><th>Début</th><th>Fin</th><th class="r">Séries</th></tr></thead>
      <tbody>${q.collapsed_summary.map((r) => `<tr><td>${date(r.start)}</td><td>${date(r.end)}</td><td class="r">${num(r.series, 0)}</td></tr>`).join("")}</tbody></table></div></div></div>` : ""}
    ${qualityTable(q)}`;
}

function timeline(plan) {
  const span = (a) => (new Date(a[1]) - new Date(a[0])) / 864e5 + 1;
  const tr = span(plan.train), va = span(plan.validation), te = span(plan.test);
  const tot = tr + va + te;
  return `<div class="card" style="margin-bottom:16px">
    <div class="card-head"><div><h2>Découpage chronologique</h2><div class="sub">Le modèle apprend sur le passé, est choisi sur la validation, puis jugé une seule fois sur le test — jamais l'inverse.</div></div></div>
    <div class="card-body">
      <div class="timeline">
        <div class="tr" style="flex:${tr / tot}">Apprentissage</div>
        <div class="va" style="flex:${Math.max(va / tot, 0.09)}">Validation</div>
        <div class="te" style="flex:${Math.max(te / tot, 0.09)}">Test</div>
      </div>
      <div class="row between xs muted num" style="margin-top:6px"><span>${date(plan.train[0])}</span><span>${date(plan.validation[0])}</span><span>${date(plan.test[0])}</span><span>${date(plan.test[1])}</span></div>
    </div></div>`;
}

function qualityTable(q) {
  const ex = new Set(q.excluded);
  const rows = [...q.rows].sort((a, b) => (b.corrupted - a.corrupted) || (ex.has(b.key) - ex.has(a.key)) || (b.inactive - a.inactive) || (b.median - a.median));
  return `<div class="card">
    <div class="toolbar">
      <h2 class="grow">Qualité série par série</h2>
      <div class="search" style="width:240px">${icon("search")}<input class="input" id="qt-q" placeholder="Filtrer…" aria-label="Filtrer les séries"></div>
      <div class="chips" id="qt-f"><button class="chip on" data-f="">Toutes</button><button class="chip" data-f="flag">À vérifier</button><button class="chip" data-f="ex">Mises de côté</button></div>
      ${q.editable ? `<button class="btn primary" id="qt-save" disabled>${icon("check")}Enregistrer</button>` : ""}
    </div>
    <div class="table-wrap" style="max-height:520px"><table class="t" id="qt"><caption class="sr-only">Séries contrôlées : état et mise de côté</caption>
      <thead><tr>${q.editable ? '<th style="width:40px"><span class="sr-only">Mise de côté</span></th>' : ""}<th>Série</th><th>État</th>
        <th class="r">Médiane / jour</th><th class="r">Max</th><th class="r">Jours à zéro</th><th class="r" title="Niveau rapporté aux autres magasins du même produit">vs autres magasins</th>
        <th class="r" title="Niveau des 90 derniers jours / 90 premiers">Évolution</th><th>Période</th></tr></thead>
      <tbody>${rows.map((r) => `<tr data-key="${esc(r.key)}" data-flag="${r.corrupted || r.inactive ? 1 : 0}">
        ${q.editable ? `<td><input type="checkbox" class="qt-x" ${ex.has(r.key) ? "checked" : ""} aria-label="Mettre ${esc(r.key)} de côté"></td>` : ""}
        <td class="strong">${esc(r.key)}</td>
        <td>${r.corrupted ? `<span class="badge critical">${icon("critical")}Anormale</span>` : r.inactive ? `<span class="badge info">${icon("clock")}Inactive</span>` : `<span class="badge good">${icon("good")}Normale</span>`}
          ${ex.has(r.key) ? ` <span class="badge warning">${icon("shield")}Mise de côté</span>` : ""}</td>
        <td class="r">${num(r.median)}</td><td class="r">${num(r.max)}</td><td class="r">${pct(r.zero_share, 0)}</td>
        <td class="r">${r.level_vs_peers == null ? "—" : "×" + num(r.level_vs_peers, 1)}</td>
        <td class="r">${r.growth_ratio == null ? "—" : "×" + num(r.growth_ratio, 1)}</td>
        <td class="xs muted nowrap">${r.start ? `${date(r.start)} → ${date(r.end)}` : ""}</td></tr>`).join("")}</tbody></table></div>
  </div>`;
}

function wireQuality(el, c, q) {
  let filter = "";
  const apply = () => {
    const w = ($("#qt-q", el)?.value || "").toLowerCase();
    $$("#qt tbody tr", el).forEach((tr) => {
      const x = tr.querySelector(".qt-x");
      const ok = tr.dataset.key.toLowerCase().includes(w) && (!filter || (filter === "flag" ? tr.dataset.flag === "1" : x ? x.checked : q.excluded.includes(tr.dataset.key)));
      tr.classList.toggle("hidden", !ok);
    });
  };
  $("#qt-q", el)?.addEventListener("input", apply);
  $("#qt-f", el)?.addEventListener("click", (e) => {
    const b = e.target.closest("[data-f]");
    if (!b) return;
    filter = b.dataset.f;
    $$("#qt-f .chip", el).forEach((x) => x.classList.toggle("on", x === b));
    apply();
  });
  const save = $("#qt-save", el);
  const current = () => $$(".qt-x", el).filter((x) => x.checked).map((x) => x.closest("tr").dataset.key);
  const initial = JSON.stringify([...q.excluded].sort());
  $("#qt", el)?.addEventListener("change", (e) => {
    if (e.target.classList.contains("qt-x") && save) save.disabled = JSON.stringify(current().sort()) === initial;
  });
  save?.addEventListener("click", async () => {
    save.disabled = true;
    try {
      const keys = current();
      await api.setExclusions(c.space, keys);
      toast("Choix enregistrés", `${plural(keys.length, "série mise de côté", "séries mises de côté")}. Mettez à jour les prévisions pour en tenir compte.`, 6000);
      await c.reloadSummary();
      await c.refresh();
    } catch (err) { toastError(err, "enregistrer vos choix"); save.disabled = false; }
  });
}

// ======================================================================
// Assistant d'import
// ======================================================================
/** M06-L08-J : ce que la publication change, et ce qu'elle ne change pas (rien n'est recalculé d'office). */
function consequences(c, r, needConsent) {
  const ms = r.model_status || {};
  const items = [
    [`Analyses des ventes : elles lisent déjà cette version.`, c.href("sales"), "Voir les analyses"],
    [ms.state === "no_model" || !ms.state ? "Prévisions : aucune prévision n'est encore préparée."
      : ms.state === "unreadable" ? `Prévisions : ${MODEL_STATE.unreadable}`
      : "Prévisions : celles en service sont inchangées ; elles ne tiendront compte de ces ventes qu'après une nouvelle préparation, que vous lancez vous-même.",
      c.href("forecasts"), "Voir les prévisions"],
    ["Stocks : les recommandations ne sont pas recalculées d'office ; elles restent datées et peuvent être signalées périmées jusqu'au prochain calcul que vous demandez.", c.href("stocks", { tab: "apercu" }), "Voir les stocks"],
    [needConsent ? "Autorisation d'entraînement : à donner pour cette version (elle n'est jamais reprise d'une version précédente)."
      : "Autorisation d'entraînement : vérifiée pour cette version.", c.href("models", { tab: "preparer" }), "Préparer les prévisions"],
    ["Historique : la version précédente reste consultable et restaurable sur confirmation.", c.href("data", { tab: "historique" }), "Voir l'historique"],
  ];
  return `<section class="card" style="margin-bottom:16px" aria-labelledby="pub-csq"><div class="card-head"><div><h2 id="pub-csq">Ce que cette publication change</h2></div></div>
    <div class="card-body"><ul class="list">${items.map(([t, h, l]) => `<li class="list-item"><span class="grow small">${esc(t)}</span> <a class="small" href="${h}">${esc(l)}</a></li>`).join("")}</ul></div></section>`;
}

function wizard(el, c) {
  const s = c.summary;
  // M03-L07 : un nouveau dépôt reprend les choix déjà faits pour cet espace (jours absents, calendrier) :
  // les changer impose de relire toutes les ventes (remplacement confirmé), jamais en silence.
  const w = { step: 0, up: null, mapping: {}, missing: s.has_data && s.missing_days === "zero" ? "zero" : "unknown",
    holidays: (s.has_data && s.holidays) || "FR", qrep: null, qd: {}, result: null, q: null, editing: false,
    conventions: {}, roleQs: [], body: null, extra: {}, decision: null, risk: null,
    imp: null, preview: null, consent: null, stopWatch: null };

  const stepper = () => `<div class="stepper" aria-label="Étapes">${STEPS.map((x, i) =>
    `<div class="step ${i === w.step ? "on" : i < w.step ? "done" : ""}" ${i === w.step ? 'aria-current="step"' : ""}><span class="n">${i < w.step ? icon("check") : i + 1}</span><span class="lbl">${x}</span></div>`).join("")}</div>`;

  const frame = (body) => {
    el.innerHTML = `<div class="page-head"><div><h1>${s.has_data ? "Importer des ventes plus récentes" : "Importons votre historique de ventes"}</h1>
      <p>${s.has_data ? "Déposez vos nouvelles ventes (ou un fichier corrigé) : nous le comparons à vos ventes actuelles, et rien n'est remplacé sans votre accord." : "Cinq petites étapes, sans connaissance technique. Comptez deux minutes."}</p></div>
      ${s.has_data ? `<a class="btn ghost" href="${c.href("data")}">${icon("x")}Annuler</a>` : ""}</div>
      ${stepper()}<div id="wz" style="max-width:980px"></div>`;
    $("#wz", el).innerHTML = body;
    window.scrollTo?.(0, 0);
    $("#wz h2", el)?.setAttribute("tabindex", "-1");
    $("#wz h2", el)?.focus?.({ preventScroll: true });          // clavier / lecteur d'écran : début de l'étape
    return $("#wz", el);
  };

  // ------------------------------------------------------------ session d'import (serveur)
  const refresh = async () => {
    if (!w.imp) return;
    try { w.imp = (await api.importDetail(c.space, w.imp.id, { quiet: true })).import; } catch { /* session disparue */ }
  };
  const stepCall = async (name, body) => {
    const d = await api.importStep(c.space, w.imp.id, name, { ...body, revision: w.imp.revision });
    if (d.import) w.imp = d.import;
    return d;
  };
  const reset = () => Object.assign(w, { imp: null, up: null, preview: null, result: null, decision: null, risk: null,
    extra: {}, qrep: null, qd: {}, err: null, step: 0, editing: false });

  // Attente : état RÉEL de la file (position quand le serveur la connaît). Jamais de pourcentage ni de temps
  // restant inventés. Interrogation espacée, arrêtée dès que l'écran change ou que la réponse arrive.
  const watchQueue = (box) => {
    let ticket = null, timer = null, stopped = false;
    const stop = () => { stopped = true; clearTimeout(timer); };
    const tick = async () => {
      if (stopped || !document.body.contains(box) || !w.imp) return stop();
      try {
        if (!ticket) ticket = (await api.importDetail(c.space, w.imp.id, { quiet: true })).import.busy?.ticket || null;
        if (ticket && !stopped) {
          const t = ((await api.importQueue()).tickets || []).find((x) => x.id === ticket);
          const s = $("#q-state", box), b = $("#q-cancel", box);
          if (t && s && !stopped) {
            s.textContent = t.state === "queued"
              ? (t.position === 1 ? "En file d'attente : votre import est le prochain." : t.position ? `En file d'attente : position ${num(t.position, 0)}.` : "En file d'attente.")
              : t.state === "running" ? "Traitement en cours." : "";
            b.classList.toggle("hidden", t.state !== "queued");
          }
        }
      } catch { /* réseau : on réessaie au prochain tour, sans rien afficher d'inventé */ }
      if (!stopped) timer = setTimeout(tick, 2500);
    };
    timer = setTimeout(tick, 1000);
    $("#q-cancel", box)?.addEventListener("click", async (e) => {
      const b = e.currentTarget;
      if (!ticket || b.disabled) return;
      b.disabled = true;
      try {
        await api.cancelQueued(ticket);
        toast("Attente annulée", "Rien n'a été publié ; vous pourrez reprendre cet import.", 6000);
      } catch (err) { toastError(err, "annuler l'attente"); b.disabled = false; }
    });
    w.stopWatch?.();
    w.stopWatch = stop;
  };
  const busy = (title, text = "") => {
    const box = frame(`<div class="card"><div class="empty"><div class="spinner" style="width:32px;height:32px;color:var(--accent)"></div>
      <h2>${esc(title)}</h2>${text ? `<p>${esc(text)}</p>` : ""}<p id="q-state" class="small muted" role="status" aria-live="polite"></p>
      <div class="progress indet" style="width:260px"><span></span></div>
      <button class="btn ghost sm hidden" id="q-cancel" type="button" style="margin-top:10px">Annuler cette attente</button></div></div>`);
    if (w.imp) watchQueue(box);
    return box;
  };
  const idle = () => { w.stopWatch?.(); w.stopWatch = null; };

  // -------------------------------------------------------------- 1. Fichier
  // dernière erreur : affichée en tête de l'étape jusqu'à la prochaine action réussie
  const errBlock = () => {
    if (!w.err) return "";
    const { e, what } = w.err;
    const a = e.code === "no_sales" ? e.detail.assembly : null;
    let extra = "";
    if (a && c.expert) {
      const rows = [...a.tables.reduce((m, t) => m.set(t.group, [...(m.get(t.group) || []), t]), new Map()).values()].slice(0, 8);
      extra = `<details style="margin-top:4px"><summary class="xs strong" style="cursor:pointer">Fichiers analysés (${num(a.tables.length, 0)})</summary>
        <div class="mono xs" style="margin-top:6px;white-space:pre-wrap">${rows.map((g) => `${esc(g[0].name)}${g.length > 1 ? ` (+${g.length - 1})` : ""} → ${esc(g[0].role)} · colonnes : ${esc(g[0].columns.join(", "))} · reconnues : ${esc(JSON.stringify(g[0].used))}${g[0].problem ? ` · ${esc(g[0].problem)}` : ""}`).join("\n")}</div></details>`;
    } else if (a) {
      const groups = [...a.tables.reduce((m, t) => m.set(t.why, [...(m.get(t.why) || []), t]), new Map()).entries()].slice(0, 3);
      extra = `<ul class="small" style="margin:4px 0 0;padding-left:18px">${groups.map(([why, g]) =>
        `<li>« ${esc(g[0].name)} »${g.length > 1 ? ` et ${plural(g.length - 1, "autre fichier", "autres fichiers")}` : ""} : ${esc(why.charAt(0).toLowerCase() + why.slice(1))}</li>`).join("")}</ul>`;
    }
    return errorCard(e, what, { extra, expert: c.expert });
  };
  const fail = (e, what) => {
    w.err = { e, what };
    if (e.detail?.import) w.imp = e.detail.import;
    if (e.code === "no_sales") { w.up = { upload_id: e.detail.upload_id, assembly: e.detail.assembly }; w.ov = { roles: {}, columns: {}, confirm: {}, decisions: {} }; }
    else if (w.step === 0) w.up = null;
  };

  const step0 = () => {
    const fixable = w.err?.e.code === "no_sales" && w.up?.assembly;
    const box = frame(`${errBlock()}${fixable ? assemblyCard(w.up.assembly) : ""}<div class="card"><div class="card-body">
      <label class="drop" id="drop" tabindex="0">
        <input type="file" id="file" accept="${ACCEPT}" multiple class="sr-only">
        <div class="ill space-avatar" style="width:52px;height:52px;border-radius:14px">${icon("upload", "xl")}</div>
        <h2>Glissez ici vos fichiers de ventes</h2>
        <p class="muted">ou <span style="color:var(--accent);font-weight:600">choisissez-les sur votre ordinateur</span> · un fichier, plusieurs, un dossier ou un ZIP</p>
        <p class="xs muted" style="margin-top:6px">CSV ou Excel. Ventes, stock, catalogue articles, prix, promotions : nous les relions pour vous.</p>
      </label>
      <div class="row" style="justify-content:center;margin-top:10px"><button class="btn ghost sm" id="pick-dir" type="button">${icon("data")}Choisir un dossier entier</button>
        <input type="file" id="dir" webkitdirectory multiple class="sr-only" aria-label="Choisir un dossier de fichiers"></div>
      <div id="up-prog" class="hidden" style="margin-top:16px"><div class="row between small"><span id="up-name"></span><span id="up-pct" class="num"></span></div>
        <div class="progress" style="margin-top:6px"><span id="up-bar" style="width:0"></span></div></div>
      <div class="grid g-3" style="margin-top:22px">
        ${[["Quels fichiers ?", "Les exports de votre caisse ou de votre logiciel de gestion, tels quels : un fichier par mois ou par magasin, un classeur Excel à plusieurs onglets, une archive ZIP…"],
          ["Que doivent-ils contenir ?", "Au minimum, pour chaque vente : la date, le produit et la quantité. Le stock, le catalogue, les prix et les promotions, même dans des fichiers à part, sont un plus."],
          ["Combien d'historique ?", "Idéalement 2 ans ou plus, pour que les saisons soient bien apprises. Le minimum est de 5 mois."]]
          .map(([t, d]) => `<div class="small"><div class="strong">${t}</div><div class="muted">${d}</div></div>`).join("")}
      </div>
      <p class="xs muted row" style="margin-top:16px">${icon("shield")} Vos données restent dans l'espace de votre entreprise, sur ce serveur, et ne sont partagées avec personne.</p>
      </div></div>`);
    const drop = $("#drop", box), inp = $("#file", box), dir = $("#dir", box);
    const go = async (items) => {
      items = items.filter((it) => !/(^|\/)(\.|~\$|__MACOSX)/.test(it.path || it.file.name));
      if (!items.length) return;
      const single = items.length === 1 && /\.(csv|txt)$/i.test(items[0].file.name);
      const size = items.reduce((a, it) => a + it.file.size, 0);
      $("#up-prog", box).classList.remove("hidden");
      $("#up-name", box).textContent = `${single ? items[0].file.name : plural(items.length, "fichier", "fichiers")} · ${(size / 1e6).toLocaleString("fr-FR", { maximumFractionDigits: 1 })} Mo`;
      drop.style.pointerEvents = "none";
      try {
        const d = await api.startImport(c.space, single ? items[0].file : items, (f) => {
          $("#up-bar", box).style.width = `${Math.round(f * 100)}%`;
          $("#up-pct", box).textContent = f < 1 ? `Envoi ${Math.round(f * 100)} %` : single ? "Lecture du fichier…" : "Lecture et assemblage des fichiers…";
        });
        w.imp = d.import;
        w.up = d.upload;
        w.mapping = { ...w.up.mapping };
        w.ov = { roles: {}, columns: {}, confirm: {}, decisions: {} };
        w.conventions = {};
        w.roleQs = [];
        w.editing = !w.up.assembly && w.up.fields.some((f) => f.required && !w.mapping[f.key]);
        w.err = null;
        w.step = 1; step1();
      } catch (e) {
        fail(e, "déposer vos fichiers");
        step0();
      }
    };
    const fromList = (list) => [...list].map((f) => ({ file: f, path: f.webkitRelativePath || f.name }));
    inp.addEventListener("change", () => go(fromList(inp.files)));
    dir.addEventListener("change", () => go(fromList(dir.files)));
    $("#pick-dir", box).addEventListener("click", () => dir.click());
    if (fixable) bindAssembly(box);
    drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); inp.click(); } });
    ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", async (e) => {
      const entries = [...(e.dataTransfer.items || [])].map((i) => i.webkitGetAsEntry?.()).filter(Boolean);
      go(entries.length ? await walk(entries) : fromList(e.dataTransfer.files));
    });
  };

  // -------------------------------------------------------------- 2. Vérification
  const examples = (col) => [...new Set(w.up.preview.map((r) => String(r[col] ?? "").trim()).filter(Boolean))].slice(0, 3);
  const sentence = (r) => {
    const m = w.mapping, raw = (k) => (m[k] && r ? String(r[m[k]] ?? "").trim() : "");
    // nombres de l'assemblage (« 24.0 ») affichés à la française ; texte du fichier client laissé tel quel
    const v = (k) => (w.up.assembly && ["quantity", "price", "stock"].includes(k) && /^-?\d+(\.\d+)?$/.test(raw(k)) ? num(+raw(k)) : raw(k));
    if (!v("date") || !v("product_id") || !v("quantity")) return null;
    const promo = v("on_promo");
    const isPromo = promo && !/^(0|0[.,]0+|non|no|false|faux|n)$/i.test(promo);
    const d = v("date");
    return `Le <b>${esc(/^\d{4}-\d{2}-\d{2}$/.test(d) ? date(d) : d)}</b>, ${v("store_id") ? `le magasin <b>${esc(v("store_id"))}</b>` : "vous"} a vendu <b>${esc(v("quantity"))}</b> × <b>« ${esc(v("product_id"))} »</b>`
      + (v("price") ? ` à <b>${esc(v("price"))}</b> l'unité` : "") + (isPromo ? ", <b>en promotion</b>" : "")
      + (v("stock") ? `. Il en restait <b>${esc(v("stock"))}</b> le soir` : "") + ".";
  };

  const LEVEL = { good: "good", info: "info", warning: "warning" };
  const assemblyCard = (a) => {
    const files = new Set(a.tables.map((t) => t.name.split(" › ")[0])).size;
    const used = (t) => Object.entries(t.used || {}).map(([k, col]) => `${esc(a.labels[k] || k)} ← « ${esc(col)} »${confTag(t.confidence?.[k], c.expert)}`).join(" · ");
    const doubtful = a.tables.filter((t) => t.role !== "other").flatMap((t) => Object.entries(t.confidence || {})
      .filter(([, x]) => confLevel(x) === "check").map(([k]) => `${a.labels[k] || k} ← « ${t.used[k]} »`));
    const doubt = [...new Set(doubtful)];
    // fichiers de même nature (même rôle, mêmes colonnes) : une seule ligne, corrigée d'un coup
    const groups = [...a.tables.reduce((m, t) => m.set(t.group, [...(m.get(t.group) || []), t]), new Map()).values()];
    const ids = (g) => g.map((t) => t.id).join(",");
    const colsRow = (g) => {
      const t = g[0];
      const role = w.ov.roles[t.id] || t.role;
      const cur = { ...(t.used || {}), ...(w.ov.columns[t.id] || {}) };
      return (a.uses[role] || []).map((k) => `<label class="field"><span>${esc(a.labels[k] || k)}</span>
        <select class="select sm" data-col="${ids(g)}" data-concept="${k}"><option value="">—</option>
        ${t.columns.map((col) => `<option value="${esc(col)}" ${cur[k] === col ? "selected" : ""}>${esc(col)}</option>`).join("")}</select></label>`).join("");
    };
    // M03-L05 : les décisions d'assemblage (recouvrements, magasins, référentiels, prix…) n'ont jamais de
    // réponse cochée d'office ; une question non bloquante applique une option NEUTRE, affichée comme telle
    const optValue = (qq, o) => String(o.value ?? "");
    const picked = (qq, o) => (qq.decision ? (w.ov.decisions?.[qq.id] ?? qq.value) === o.value : w.ov.confirm?.[qq.id] === optValue(qq, o));
    const neutral = (qq) => (qq.decision && !qq.blocking && qq.value == null && qq.default
      ? `<p class="xs muted">Sans réponse : « ${esc((qq.options.find((o) => o.value === qq.default) || {}).label || qq.default)} » (rien n'est choisi à votre place).</p>` : "");
    const q = (a.questions || []).map((qq) => `<div class="stack tight" style="margin-top:6px"><p class="strong">${esc(qq.title)}${qq.blocking && (qq.value == null || qq.value === "refuse") ? ' <span class="badge warning">réponse nécessaire</span>' : ""}</p><p class="small muted">${esc(qq.text)}</p>${neutral(qq)}
        ${(qq.sources || []).length ? `<p class="xs muted">${(qq.sources.length > 1 ? `Fichiers concernés (${num(qq.sources.length, 0)}) : ` : "Fichier concerné : ")}${qq.sources.slice(0, 5).map((n) => `« ${esc(n)} »`).join(", ")}${qq.sources.length > 5 ? " …" : ""}. La réponse ne vaut que pour ces fichiers.</p>` : ""}
        ${qq.options.map((o) => choice(`aq-${esc(qq.id)}`, esc(optValue(qq, o)), esc(o.label), esc(o.help || ""), { checked: picked(qq, o), recommended: o.recommended })).join("")}</div>`).join("");
    // bilan de conservation : ce que chaque étape a gardé, mis de côté (avec la raison), quantités par unité
    const cons = a.conservation || {};
    const qtxt = (qq) => Object.entries(qq || {}).map(([u, s]) => `${s.sum == null ? "—" : esc(num(+s.sum))}${u === "non précisée" ? "" : ` ${esc(u)}`}${s.status === "approximate" ? " (approx.)" : ""}`).join(" · ") || "—";
    const bilan = (cons.stages || []).length ? `<details style="margin-top:8px"><summary class="strong">Bilan : ce qui est gardé, ce qui est mis de côté</summary>
      <div class="table-wrap" style="margin-top:6px"><table class="t"><caption class="sr-only">Bilan par étape : lignes gardées et mises de côté</caption><thead><tr><th>Étape</th><th class="r">Lignes</th><th>Quantités</th><th class="r">Mises de côté</th><th>Contrôle</th></tr></thead><tbody>
      ${cons.stages.map((s) => `<tr><td class="small">${esc(s.label)}</td><td class="r num">${num(s.rows, 0)}</td><td class="small">${qtxt(s.quantity)}</td><td class="r num">${num((s.set_aside || {}).rows || 0, 0)}</td><td class="xs">${!s.check ? "" : s.check.status === "ok" ? "équilibré" : '<span style="color:var(--critical-ink)">écart</span>'}</td></tr>`).join("")}
      </tbody></table></div>
      ${Object.entries(cons.set_aside || {}).map(([why, v]) => `<div class="xs muted">${num(v.rows, 0)} ligne(s) : ${esc(why)}</div>`).join("")}
      ${(a.relations || []).filter((r) => r.status).length ? `<div class="table-wrap" style="margin-top:6px"><table class="t"><caption class="sr-only">Rattachement des fichiers complémentaires</caption><thead><tr><th>Fichier complémentaire</th><th>Rattachement</th><th class="r">Ventes trouvées</th><th class="r">Codes en double</th></tr></thead><tbody>
        ${a.relations.map((r) => `<tr><td class="small">${esc(r.source)}</td><td class="small">${esc({ used: "utilisé", not_used: "non utilisé", not_applied: "non appliqué", not_applicable: "sans objet" }[r.status] || r.status)}${r.reason ? ` · ${esc(r.reason)}` : ""}</td><td class="r num">${r.matched != null ? `${num(Math.round(r.matched * 100), 0)} %` : "—"}</td><td class="r num">${r.conflicting_keys != null ? num(r.conflicting_keys, 0) : "—"}</td></tr>`).join("")}
      </tbody></table></div>` : ""}</details>` : "";
    return `<div class="card" id="asm" style="margin-bottom:16px">
      <div class="card-head"><div><h2>Ce que nous avons trouvé dans vos fichiers</h2>
        <div class="sub">${plural(files, "fichier lu", "fichiers lus")}${a.period ? ` · ventes du ${date(a.period[0])} au ${date(a.period[1])}` : ""} · ${!a.rows ? "aucune vente reconnue pour l'instant" : a.n_stores > 1 ? `${plural(a.n_products, "produit", "produits")} dans ${num(a.n_stores, 0)} magasins` : plural(a.n_products, "produit", "produits")}</div></div>${icon("data", "lg")}</div>
      <div class="card-body stack tight">
        ${doubt.length ? `<div class="alert warning"><span class="ic">${icon("warning")}</span><div><div class="t">${c.expert ? "Correspondances de faible confiance" : "Quelques colonnes à vérifier"}</div>
          <div class="d" style="color:var(--ink-2)">${c.expert ? "Choisies d'après le contenu, le nom n'étant pas parlant" : "Leur nom ne nous dit pas clairement ce qu'elles contiennent ; nous avons deviné d'après leurs valeurs"} : ${doubt.slice(0, 4).map(esc).join(" · ")}. ${c.expert ? "Corrigez via « Colonnes » : la correction est mémorisée pour cette entreprise." : "Si c'est faux, ouvrez « Colonnes » pour corriger : nous nous en souviendrons la prochaine fois."}</div></div></div>` : ""}
        ${a.findings.length ? `<div class="alerts">${a.findings.map((f) => `<div class="alert ${LEVEL[f.level] || "info"}"><span class="ic">${icon(f.level === "good" ? "good" : f.level === "warning" ? "warning" : "info")}</span><div><div class="d" style="color:var(--ink-2)">${esc(f.text)}</div></div></div>`).join("")}</div>` : ""}
        ${q}
        ${bilan}
        <div class="table-wrap" style="margin-top:8px"><table class="t"><caption class="sr-only">Fichiers lus et leur interprétation</caption><thead><tr><th>Fichier</th><th>Ce que c'est</th><th>Comment nous le lisons</th><th class="r">Lignes</th><th></th></tr></thead><tbody>
        ${groups.map((g) => {
          const t = g[0], gid = ids(g);
          const name = g.length === 1 ? esc(t.name) : `${num(g.length, 0)} fichiers <span class="muted" style="font-weight:400">· ${esc(t.name)} … ${esc(g.at(-1).name)}</span>`;
          // un fichier : ses notes telles quelles ; un groupe : notes distinctes, sans les comptes propres à chaque fichier
          const notes = g.length === 1 ? (t.notes || [])
            : [...new Set(g.flatMap((x) => x.notes || []).map((n) => `Certains fichiers : ${n.replace(/^[\d\u202f\s]+/, "")}`))];
          const problems = g.filter((x) => x.problem);
          return `<tr>
            <td class="strong nowrap" style="max-width:300px;overflow:hidden;text-overflow:ellipsis" title="${esc(g.map((x) => x.name).slice(0, 50).join("\n"))}">${name}</td>
            <td><select class="select sm" data-role="${gid}">${Object.entries(a.roles).map(([r, l]) => `<option value="${r}" ${(w.ov.roles[t.id] || t.role) === r ? "selected" : ""}>${esc(l)}</option>`).join("")}</select></td>
            <td class="small"><div>${esc(t.why)}</div>${t.used && Object.keys(t.used).length ? `<div class="muted xs" style="margin-top:2px">${used(t)}</div>` : ""}
              ${problems.length ? `<div class="xs" style="color:var(--critical-ink);margin-top:2px">${esc(problems[0].problem)}${problems.length > 1 ? ` (${num(problems.length, 0)} fichiers)` : ""}</div>` : ""}
              ${notes.slice(0, 3).map((n) => `<div class="xs muted">${esc(n)}</div>`).join("")}</td>
            <td class="r num">${num(g.reduce((s2, x) => s2 + x.rows, 0), 0)}</td>
            <td><button class="btn ghost sm" data-cols="${gid}" type="button">Colonnes</button></td></tr>
          <tr class="hidden" data-colsrow="${gid}"><td colspan="5"><div class="map-grid" style="padding:6px 0">${colsRow(g)}</div></td></tr>`;
        }).join("")}
        </tbody></table></div>
        ${(a.notes || []).length ? `<div class="xs muted">${a.notes.map(esc).join("<br>")}</div>` : ""}
        <div class="row" style="justify-content:flex-end"><button class="btn" id="asm-apply" disabled>${icon("check")}Appliquer mes corrections</button></div>
      </div></div>`;
  };
  const bindAssembly = (box) => {
    if (!w.up.assembly) return;
    const apply = $("#asm-apply", box);
    const run = async () => {
      apply.disabled = true;
      apply.innerHTML = `<span class="spinner"></span>Assemblage…`;
      try {
        w.up = (await stepCall("assembly", { overrides: w.ov })).upload;
        w.mapping = { ...w.up.mapping };
        w.err = null;
        w.step = 1; step1();
      } catch (e) {
        await refresh();
        fail(e, "assembler vos fichiers");
        if (e.code === "no_sales" || !w.up?.preview) { w.step = 0; step0(); } else step1();
      }
    };
    $$("[data-role]", box).forEach((sel) => sel.addEventListener("change", () => {
      sel.dataset.role.split(",").forEach((id) => { w.ov.roles[id] = sel.value; });
      apply.disabled = false;
    }));
    $$("[data-col]", box).forEach((sel) => sel.addEventListener("change", () => {
      sel.dataset.col.split(",").forEach((id) => { (w.ov.columns[id] ||= {})[sel.dataset.concept] = sel.value || null; });
      apply.disabled = false;
    }));
    $$("[data-cols]", box).forEach((b) => b.addEventListener("click", () =>
      $$("[data-colsrow]", box).find((r) => r.dataset.colsrow === b.dataset.cols)?.classList.toggle("hidden")));
    $$("input[name^=aq-]", box).forEach((r) => r.addEventListener("change", () => {
      const id = r.name.slice(3);
      if ((w.up.assembly?.questions || []).some((qq) => qq.decision && qq.id === id)) (w.ov.decisions ||= {})[id] = r.value;
      else (w.ov.confirm ||= {})[id] = r.value;
      run();
    }));
    apply.addEventListener("click", run);
  };

  const step1 = () => {
    const u = w.up;
    const missing = u.fields.filter((f) => f.required && !w.mapping[f.key]);
    const sentences = u.preview.slice(0, 3).map(sentence).filter(Boolean);
    const optionalFound = u.fields.filter((f) => !f.required && w.mapping[f.key]).map((f) => FIELD[f.key].label.toLowerCase());
    const optionalMissing = u.fields.filter((f) => !f.required && !w.mapping[f.key]).map((f) => FIELD[f.key].label.toLowerCase());

    const understood = `<div class="card" style="margin-bottom:16px">
        <div class="card-head"><div><h2>${u.assembly ? "Voici comment nous lisons vos ventes" : "Voici comment nous lisons votre fichier"}</h2>
          <div class="sub">${esc(u.filename)} · ${plural(u.rows, "ligne", "lignes")}</div></div>${icon("file", "lg")}</div>
        <div class="card-body">
          <ul class="stack tight" style="margin:0;padding-left:18px">${sentences.map((t) => `<li>${t}</li>`).join("")}</ul>
          ${!u.assembly && u.mapping_proposal ? proposalTable() : !u.assembly ? (() => {
            const conf = u.confidence || {};
            const shown = u.fields.filter((f) => w.mapping[f.key] && (c.expert || confLevel(conf[f.key] ?? 1) === "check"));
            return shown.length ? `<p class="small" style="margin-top:12px">${c.expert ? "Correspondances" : "À vérifier (deviné d'après le contenu)"} : ${shown.map((f) =>
              `${esc(FIELD[f.key].label)} ← « ${esc(w.mapping[f.key])} »${confTag(conf[f.key], c.expert)}`).join(" · ")}</p>` : "";
          })() : ""}
          <p class="small muted" style="margin-top:12px">Toutes les lignes sont lues de la même façon.${optionalFound.length ? ` Nous avons aussi trouvé : ${optionalFound.join(", ")}.` : ""}${optionalMissing.length ? ` Absents (facultatifs) : ${optionalMissing.join(", ")}.` : ""}</p>
          <p class="strong" style="margin-top:14px">Est-ce bien ça ?</p>
          <div class="row wrap" style="margin-top:8px"><button class="btn primary" id="ok">${icon("check")}Oui, c'est bien ça</button>
            ${u.assembly ? `<button class="btn" id="fix-asm">Non, je corrige un fichier</button>` : `<button class="btn" id="fix">Non, je corrige</button>`}</div>
        </div></div>`;

    const form = `<div class="card" style="margin-bottom:16px">
        <div class="card-head"><div><h2>${missing.length ? "Aidez-nous à lire votre fichier" : "Corrigez la lecture du fichier"}</h2>
          <div class="sub">${missing.length ? `Nous n'avons pas trouvé : <b>${missing.map((f) => FIELD[f.key].label.toLowerCase()).join(", ")}</b>. Indiquez la colonne qui contient cette information.`
            : "Pour chaque information, choisissez la colonne de votre fichier qui la contient."}</div></div></div>
        <div class="card-body"><div class="map-grid">
          ${u.fields.map((f) => `<label class="field"><span>${FIELD[f.key].label}${f.required ? '<span class="req" aria-hidden="true">*</span>' : ' <span class="hint">· facultatif</span>'}</span>
            <select class="select" data-field="${f.key}">
              <option value="">${f.required ? "— choisir une colonne —" : "— je n'ai pas cette information —"}</option>
              ${u.columns.map((col) => `<option value="${esc(col)}" ${w.mapping[f.key] === col ? "selected" : ""}>${esc(col)}${examples(col).length ? ` — ex. ${esc(examples(col).join(", "))}` : ""}</option>`).join("")}
            </select><span class="hint">${FIELD[f.key].help}</span></label>`).join("")}
        </div>
        <div id="live" class="alert info" style="margin-top:16px"></div>
        <div id="map-err" class="small" style="color:var(--critical-ink);margin-top:10px"></div>
        <div class="row" style="margin-top:12px;justify-content:flex-end"><button class="btn primary" id="next">Continuer${icon("right")}</button></div></div>
      </div>`;

    const box = frame(`${errBlock()}${u.assembly ? assemblyCard(u.assembly) : ""}${readingCard()}${w.editing ? form : understood}
      <details class="card" style="padding:14px 18px;margin-bottom:16px" ${c.expert ? "open" : ""}><summary class="small strong" style="cursor:pointer">Voir les premières lignes du fichier</summary>
        <div class="table-wrap" style="margin-top:12px" id="pv"></div></details>
      <div class="row"><button class="btn ghost" id="back">${icon("left")}${u.assembly ? "Choisir d'autres fichiers" : "Choisir un autre fichier"}</button></div>`);

    const pv = () => {
      const used = new Map(Object.entries(w.mapping).filter(([, v]) => v).map(([k, v]) => [v, k]));
      $("#pv", box).innerHTML = `<table class="t"><caption class="sr-only">Aperçu du fichier : colonnes et premières lignes</caption><thead><tr>${u.columns.map((col) => `<th style="${used.has(col) ? "color:var(--accent)" : ""}">${esc(col)}${used.has(col) ? `<div class="xs" style="font-weight:500">→ ${esc(FIELD[used.get(col)].label)}</div>` : ""}</th>`).join("")}</tr></thead>
        <tbody>${u.preview.map((r) => `<tr>${u.columns.map((col) => `<td class="nowrap" style="${used.has(col) ? "background:var(--accent-soft)" : "color:var(--ink-3)"}">${esc(r[col])}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
      const live = $("#live", box);
      if (live) {
        const t = sentence(u.preview[0]);
        live.innerHTML = `<span class="ic">${icon("info")}</span><div><div class="t">Lecture de la première ligne</div><div class="d">${t || "Choisissez la date, le produit et la quantité pour voir le résultat."}</div></div>`;
      }
    };
    pv();
    $$("[data-field]", box).forEach((sel) => sel.addEventListener("change", () => { w.mapping[sel.dataset.field] = sel.value || null; pv(); }));
    $("#back", box).addEventListener("click", () => { w.err = null; w.step = 0; step0(); });
    bindReading(box);
    $("#ok", box)?.addEventListener("click", () => { if (needAnswers()) return; confirmMapping(); });
    $("#fix", box)?.addEventListener("click", () => { w.editing = true; step1(); });
    $("#fix-asm", box)?.addEventListener("click", () => {
      $("#asm", box).scrollIntoView({ behavior: "smooth" });
      toast("Corrigez la lecture d'un fichier", "Changez « Ce que c'est » ou ouvrez « Colonnes », puis « Appliquer mes corrections ».", 7000);
    });
    bindAssembly(box);
    $("#next", box)?.addEventListener("click", () => {
      const miss = u.fields.filter((f) => f.required && !w.mapping[f.key]).map((f) => FIELD[f.key].label.toLowerCase());
      const vals = Object.values(w.mapping).filter(Boolean);
      const dup = vals.filter((v, i) => vals.indexOf(v) !== i);
      if (miss.length) { $("#map-err", box).textContent = `Il manque : ${miss.join(", ")}.`; return; }
      if (dup.length) { $("#map-err", box).textContent = `La colonne « ${dup[0]} » est choisie pour deux informations différentes.`; return; }
      if (needAnswers()) { w.editing = false; step1(); return; }
      w.editing = false; confirmMapping();
    });
  };

  // Lecture validée par l'utilisateur : correspondance et réponses enregistrées côté serveur (état `mapped`).
  const conventionsNow = () => {
    const conventions = {};
    openQuestions().forEach((q) => {
      if (q.kind !== "role" && w.conventions[q.id]) conventions[q.id] = w.conventions[q.id];
      if (q.kind === "role" && !q.abstained && w.conventions[q.id] === "yes") conventions[q.id] = "yes";
    });
    // une colonne choisie en réponse à « quelle colonne ? » vaut confirmation de cette colonne
    Object.entries(w.conventions).forEach(([k, v]) => {
      const m = /^role:([a-z_]+):(c\d+)$/.exec(k);
      if (m && v === "yes" && w.mapping[m[1] === "promo" ? "on_promo" : m[1]] === columnOf(m[2])) conventions[k] = "yes";
    });
    return conventions;
  };
  let sending = false;                                   // pas de double envoi (double clic)
  const confirmMapping = async () => {
    if (sending) return;
    sending = true;
    try {
      await stepCall("mapping", { mapping: w.mapping, conventions: conventionsNow() });
      w.err = null; w.step = 2; step2();
    } catch (e) {
      await refresh();
      w.err = { e, what: "enregistrer la lecture de votre fichier" };
      if (e.code === "invalid_mapping" && !w.up?.assembly) w.editing = true;
      step1();
    } finally { sending = false; }
  };

  // Propositions du moteur de mapping (M03-L03) : niveau en mots, raisons, autres possibilités. Le serveur
  // recontrôle tout à l'import : rien de ce qui est affiché ici n'est renvoyé comme preuve.
  const LEVEL_TXT = { fort: ["Forte correspondance", "good"], moyen: ["Correspondance probable", "info"], faible: ["Vérification nécessaire", "warning"],
    ambigu: ["Plusieurs possibilités", "warning"], incompatible: ["Incompatible", "critical"] };
  const proposalTable = () => {
    const p = w.up.mapping_proposal;
    const rows = w.up.fields.filter((f) => w.mapping[f.key]).map((f) => {
      const col = w.mapping[f.key], s = p.fields?.[f.key];
      const mine = s && s.column === col;
      const [lab, tone] = mine ? (LEVEL_TXT[s.level] || ["Correspondance probable", "info"]) : ["choisi par vous", "info"];
      const why = mine ? [...(s.reasons || []).slice(0, 2), ...(s.against || []).slice(0, 1).map((x) => `mais ${x}`)] : [];
      const alts = mine && (s.alternatives || []).length ? `Autres possibilités : ${s.alternatives.map((a) => `« ${a.column} »`).join(", ")}.` : "";
      const ex = examples(col);
      return `<tr><td class="nowrap">${esc(FIELD[f.key].label)}</td><td><span class="strong">« ${esc(col)} »</span>${ex.length ? `<div class="xs muted">ex. ${esc(ex.join(", "))}</div>` : ""}</td>
        <td><span class="badge ${tone}">${lab}</span></td><td class="small">${isoDatesFr(esc(why.join(" ; ")))}${alts ? `<div class="xs muted">${esc(alts)}</div>` : ""}</td></tr>`;
    }).join("");
    const extra = [...(p.relations || []), ...(p.notes || [])];
    const recognized = (p.columns || []).filter((col) => !col.used_for && col.recognized_label);
    return `<div class="table-wrap" style="margin-top:12px"><table class="t"><caption class="sr-only">Correspondance proposée entre vos colonnes et les informations attendues</caption>
        <thead><tr><th scope="col">Information</th><th scope="col">Votre colonne</th><th scope="col">Niveau</th><th scope="col">Pourquoi</th></tr></thead><tbody>${rows}</tbody></table></div>
      ${recognized.length ? `<p class="small muted" style="margin-top:8px">Colonnes reconnues mais non utilisées pour la prévision : ${recognized.slice(0, 6).map((col) => `« ${esc(col.name)} » (${esc(col.recognized_label.toLowerCase())})`).join(", ")}.</p>` : ""}
      ${extra.length ? `<ul class="xs muted" style="margin:6px 0 0;padding-left:18px">${extra.slice(0, 4).map((t) => `<li>${esc(t)}</li>`).join("")}</ul>` : ""}
      <p class="xs muted" style="margin-top:6px">Le niveau résume des indices (nom, contenu, vos corrections passées) ; ce n'est pas une probabilité.</p>`;
  };
  // questions du moteur encore pertinentes pour la correspondance choisie
  const roleQuestions = () => {
    const p = w.up?.mapping_proposal;
    if (!p || w.up.assembly) return [];
    const fromProposal = (p.questions || []).filter((q) => q.kind === "role" && (
      q.abstained ? !w.mapping[q.field] : w.mapping[q.field] === q.column));
    const seen = new Set(fromProposal.map((q) => q.id));
    return [...fromProposal, ...w.roleQs.filter((q) => !seen.has(q.id) && w.mapping[q.field] === q.column)];
  };
  const columnOf = (cid) => (w.up.mapping_proposal?.columns || []).find((col) => col.id === cid)?.name;
  const answerRole = (q, value) => {
    if (q.abstained) {
      // « aucune colonne » (valeur vide) ou choix d'une colonne : la colonne devient la correspondance choisie
      w.conventions[q.id] = value || "none";
      if (!value) w.editing = true;                         // aucune colonne : l'utilisateur choisit lui-même
      if (value) {
        w.mapping[q.field] = columnOf(value) || q.column;
        w.conventions[`${q.id}:${value}`] = "yes";          // la réponse vaut confirmation de cette colonne
      }
    } else w.conventions[q.id] = value;
  };

  // Lecture du fichier (profil serveur) : constats et questions sur les colonnes utilisées
  const NUMERIC = ["quantity", "price", "stock"];
  const openQuestions = () => {
    const r = w.up?.reading;
    if (!r || w.up.assembly) return roleQuestions();
    const used = new Set(NUMERIC.map((k) => w.mapping[k]).filter(Boolean));
    return [...(r.ambiguities || []).filter((q) => (q.kind === "number" ? used.has(q.column) : w.mapping.date === q.column)),
      ...roleQuestions()];
  };
  const unanswered = () => openQuestions().filter((q) => !w.conventions[q.id]);
  const readingCard = () => {
    const r = w.up?.reading || {};
    if (w.up?.assembly) return "";
    const qs = openQuestions();
    const warn = (r.anomalies || []).filter((a) => a.severity === "warning");
    if (!qs.length && !warn.length && !c.expert) return "";
    const facts = c.expert ? `<p class="small muted">Lecture : encodage ${esc(r.encoding || "?")}${r.bom ? " (BOM)" : ""}, séparateur ${esc(r.delimiter || "?")}, en-têtes ligne ${esc(String(r.header_line ?? "?"))}, ${plural(r.rows, "ligne", "lignes")} de données.</p>` : "";
    if (!qs.length && !warn.length && !w.up?.reading) return "";
    return `<div class="card" style="margin-bottom:16px" id="reading"><div class="card-head"><div><h2>${qs.length ? "Une précision sur la lecture de votre fichier" : "Lecture de votre fichier"}</h2>
        <div class="sub">${qs.length ? "Certaines valeurs peuvent se lire de deux façons : nous ne choisissons pas à votre place." : "Points relevés pendant la lecture."}</div></div></div>
      <div class="card-body stack tight">${facts}
        ${warn.length ? `<ul class="small" style="margin:0;padding-left:18px">${warn.map((a) => `<li>${esc(a.message)}</li>`).join("")}</ul>` : ""}
        ${qs.map((q) => `<div class="stack tight" style="margin-top:6px"><p class="strong">${esc(q.question)}</p>
          ${q.options.map((o) => choice(`rq-${esc(q.id)}`, esc(o.value), esc(o.label), esc(o.example || ""), { checked: (w.conventions[q.id] === "none" ? "" : w.conventions[q.id]) === o.value && q.id in w.conventions })).join("")}</div>`).join("")}
      </div></div>`;
  };
  const bindReading = (box) => {
    openQuestions().forEach((q) => $$(`input[name="rq-${CSS.escape(q.id)}"]`, box).forEach((r) =>
      r.addEventListener("change", () => {
        if (q.kind === "role") { answerRole(q, r.value); if (q.abstained) step1(); } else w.conventions[q.id] = r.value;
      })));
  };
  const needAnswers = () => {
    const asmOpen = (w.up?.assembly?.questions || []).filter((q) => q.blocking && q.value == null);
    if (asmOpen.length) {
      toast("Une précision est nécessaire", "Répondez aux questions sur vos fichiers, plus haut, avant de continuer.", 7000);
      document.getElementById("asm")?.scrollIntoView({ behavior: "smooth" });
      return true;
    }
    if (!unanswered().length) return false;
    toast("Une précision est nécessaire", "Répondez à la question sur la lecture du fichier avant de continuer.", 7000);
    document.getElementById("reading")?.scrollIntoView({ behavior: "smooth" });
    return true;
  };

  // -------------------------------------------------------------- 3. Questions (jours absents, pays, qualité)
  const step2 = () => {
    const hasStore = !!w.mapping.store_id;
    const box = frame(`<div class="stack">
      <div class="card"><div class="card-head"><div><h2>Question 1 · Les jours où un produit n'apparaît pas</h2>
        <div class="sub">Certains jours, un produit${hasStore ? " d'un magasin" : ""} n'a aucune ligne dans votre fichier.</div></div></div>
        <div class="card-body stack tight">
          <p class="strong">Qu'est-ce que cela veut dire, en général ?</p>
          ${choice("md", "zero", "Qu'il ne s'est rien vendu ce jour-là", "C'est le cas des exports de caisse qui n'écrivent que les ventes réalisées. Ces jours seront marqués « zéro ajouté », jamais confondus avec un zéro écrit.", { checked: w.missing === "zero" })}
          ${choice("md", "unknown", "Que l'information manque", "Le fichier est incomplet, le magasin était fermé, ou on ne sait pas.", { checked: w.missing === "unknown", recommended: true })}
          ${choice("md", "idk", "Je ne sais pas", "Nous laissons ces jours inconnus : aucune vente n'est inventée.", { checked: w.missing === "idk" })}
        </div></div>
      <div class="card"><div class="card-head"><div><h2>Question 2 · Vos magasins</h2>
        <div class="sub">Les jours fériés et les grandes dates commerciales changent la fréquentation.</div></div></div>
        <div class="card-body stack tight">
          <p class="strong">Dans quel pays sont vos magasins ?</p>
          ${choice("hol", "FR", "France", "Jours fériés français, Black Friday, Fête de la musique, 31 décembre.", { checked: w.holidays === "FR" })}
          ${choice("hol", "EC", "Équateur", "Jours fériés nationaux (avec leurs reports), fête des mères, Black Friday, Cyber Monday, veille de Noël.", { checked: w.holidays === "EC" })}
          ${choice("hol", "other", "Un autre pays", "Jours fériés nationaux officiels, Black Friday, jours précédant Noël, 31 décembre.", { checked: !["FR", "EC", "none"].includes(w.holidays) })}
          <div id="hol-other" class="${["FR", "EC", "none"].includes(w.holidays) ? "hidden" : ""}" style="margin-left:30px">
            <select class="select" id="hol-country" aria-label="Pays de vos magasins"><option value="">Chargement des pays…</option></select></div>
          ${choice("hol", "none", "Aucun calendrier", "Les prévisions s'appuient sur vos ventes passées seulement.", { checked: w.holidays === "none" })}
        </div></div>
      ${qualityCard(w.qrep, w.qd)}
      <div class="row between"><button class="btn ghost" id="back">${icon("left")}Retour</button>
        <button class="btn primary" id="next">${icon("right")}Vérifier mes ventes</button></div></div>`);
    $$("input[name=md]", box).forEach((r) => r.addEventListener("change", () => { w.missing = r.value; }));
    $$("input[data-qa]", box).forEach((r) => r.addEventListener("change", () => { w.qd[r.dataset.qa] = r.value; }));
    const sel = $("#hol-country", box);
    api.holidayCountries().then(({ countries }) => {
      let names = null;
      try { names = new Intl.DisplayNames(["fr"], { type: "region" }); } catch { /* navigateur ancien */ }
      const label = (code) => { try { return names?.of(code) || code; } catch { return code; } };
      const list = countries.filter((x) => x !== "FR" && x !== "EC").map((x) => [x, label(x)])
        .sort((a, b) => a[1].localeCompare(b[1], "fr"));
      sel.innerHTML = `<option value="">— choisir le pays —</option>${list.map(([x, n]) => `<option value="${x}" ${w.holidays === x ? "selected" : ""}>${esc(n)}</option>`).join("")}`;
    }).catch(() => { sel.innerHTML = '<option value="">Liste indisponible</option>'; });
    sel.addEventListener("change", () => { if (sel.value) w.holidays = sel.value; });
    $$("input[name=hol]", box).forEach((r) => r.addEventListener("change", () => {
      $("#hol-other", box).classList.toggle("hidden", r.value !== "other");
      w.holidays = r.value === "other" ? (sel.value || "") : r.value;
    }));
    $("#back", box).addEventListener("click", () => { w.step = 1; step1(); });
    $("#next", box).addEventListener("click", async () => {
      if (!w.holidays) {
        toast("Choisissez un pays", "Sélectionnez le pays de vos magasins dans la liste, ou « Aucun calendrier ».", 6000);
        sel.focus();
        return;
      }
      w.extra = {};
      await runCheck();
    });
  };

  // Contrôles complets côté serveur (qualité, comparaison avec vos ventes actuelles, mode) : RIEN n'est publié.
  let checking = false;
  const checkBody = () => ({ missing_days: w.missing === "zero" ? "zero" : "unknown", holidays: w.holidays,
    quality_decisions: w.qd, ...w.extra });
  const runCheck = async (title = "Nous lisons et vérifions vos ventes") => {
    if (checking) return;
    checking = true;
    busy(title, w.up?.rows > 1e6 ? "Pour un fichier de cette taille, comptez une minute environ." : "Regroupement par jour, contrôle des dates, recherche des chiffres anormaux, comparaison avec vos ventes actuelles.");
    let d = null;
    try { d = await stepCall("check", checkBody()); }
    catch (e) { idle(); await refresh(); checking = false; return checkFailed(e); }
    idle();
    checking = false;
    showCheck(d.check || {});
  };
  const showCheck = (v) => {
    if (v.status === "decisions_required") {
      const dec = v.decision || {};
      if (dec.kind === "quality") {                                      // diagnostic : décisions attendues
        w.qrep = dec.report || null;
        const ids = new Set((w.qrep?.anomalies || []).map((a) => a.id));
        w.qd = Object.fromEntries(Object.entries(w.qd).filter(([k]) => ids.has(k)));   // rapport recalculé
        w.step = 2; step2();
        document.getElementById("qdiag")?.scrollIntoView({ behavior: "smooth" });
      } else if (dec.kind === "settings") { w.risk = dec; stepRisk(); }
      else { w.decision = dec; stepDecision(); }
      return;
    }
    w.preview = v;
    w.step = 3; stepRecap();
  };
  const checkFailed = (e) => {
    if (e.code === "confirmation_required" && !w.up?.assembly) {   // précision demandée : retour à la vérification
      const qs = e.detail.questions || [];
      if (w.up.reading) w.up.reading.ambiguities = qs.filter((q) => q.kind !== "role").length ? qs.filter((q) => q.kind !== "role") : w.up.reading.ambiguities;
      w.roleQs = qs.filter((q) => q.kind === "role");
      w.step = 1; step1(); needAnswers();
      return;
    }
    if (e.code === "confirmation_required" && w.up?.assembly) {    // question d'assemblage restée ouverte
      w.step = 1; step1(); needAnswers();
      return;
    }
    if (e.code === "invalid_quality_decision") { w.qd = {}; w.qrep = null; }
    if (e.code === "invalid_mapping" && !w.up?.assembly) {        // le serveur refuse une colonne : correction
      w.err = { e, what: "lire votre fichier" };
      w.editing = true; w.step = 1; step1();
      return;
    }
    if (w.imp?.state === "rejected") return rejected(e);
    failed(e);
  };
  // refus définitif de ce dépôt (historique trop court, dates illisibles…) : rien n'est publié
  const rejected = (e) => {
    const box = frame(`${errorCard(e, "importer ces ventes", { expert: c.expert })}
      <div class="card"><div class="card-body"><p class="small">Ce dépôt ne peut pas être importé tel quel. Vos ventes actuelles ne sont pas modifiées.</p>
      <div class="row" style="margin-top:10px"><button class="btn primary" id="again">${icon("upload")}Déposer un autre fichier</button></div></div></div>`);
    $("#again", box).addEventListener("click", () => { reset(); step0(); });
  };

  // -------------------------------------------------------------- 3 bis. Décision (M03-L07)
  const failed = (e) => {
    w.step = 2; step2();
    $("#wz", el).insertAdjacentHTML("afterbegin", errorCard(e, "vérifier vos ventes", { expert: c.expert }));
  };
  const abandon = async () => {
    if (w.imp) {
      try { await api.abandonImport(c.space, w.imp.id); }
      catch (e) { if (e.status !== 404 && e.code !== "invalid_state") { toastError(e, "abandonner cet import"); return; } }
    }
    toast("Import abandonné", "Rien n'a été publié : vos ventes actuelles sont inchangées.", 6000);
    reset(); step0();
  };
  const monthName = (m) => {
    const d = new Date(`${m}-01T00:00:00`);
    return Number.isNaN(d.getTime()) ? esc(m) : esc(d.toLocaleDateString("fr-FR", { month: "long", year: "numeric" }));
  };
  const STATUS = { new: ["Nouveau", "good"], identical: ["Déjà importé, identique", ""], corrected: ["Ventes différentes", "warning"], overlapping: ["Chevauche vos ventes", "warning"] };
  const qty = (v) => (v === null || v === undefined ? "—" : num(v, 0));
  const deltaTable = (d) => {
    const months = d.months || [];
    const shown = months.filter((m) => m.status !== "identical");
    const same = months.length - shown.length;
    return `<table class="t" aria-label="Avant et après, mois par mois"><thead><tr><th>Mois</th><th class="r">Ventes actuelles</th><th class="r">Ventes du fichier</th><th>Ce qui change</th></tr></thead>
      <tbody>${shown.slice(0, 60).map((m) => {
        const [label, tone] = STATUS[m.status] || [m.status, ""];
        return `<tr><td>${monthName(m.month)}</td><td class="r">${m.status === "new" ? "—" : qty(m.quantity_before)}</td><td class="r">${qty(m.quantity_after)}</td><td>${tone ? `<span class="badge ${tone}">${esc(label)}</span>` : esc(label)}</td></tr>`;
      }).join("")}</tbody></table>
      ${shown.length > 60 ? `<div class="xs muted">… et ${plural(shown.length - 60, "autre mois", "autres mois")}.</div>` : ""}
      ${same ? `<div class="xs muted" style="margin-top:6px">${plural(same, "mois déjà importé à l'identique", "mois déjà importés à l'identique")} : inchangé${same > 1 ? "s" : ""}.</div>` : ""}`;
  };
  const storesOf = (d) => [...new Set((d.changes_by_store_month || []).map((x) => x.store_id))];
  const MODES = {
    append: ["Ajouter ces ventes à votre historique", "Vos ventes actuelles restent intactes ; les nouveaux magasins ou produits du fichier s'y ajoutent."],
    correction: ["Corriger seulement la période concernée", "Seules les ventes de la période et des magasins indiqués ci-dessous sont remplacées par celles du fichier. Tout le reste de votre historique est conservé, à l'identique."],
    replace: ["Remplacer tout votre historique par ce fichier", "Ce fichier devient votre historique complet. Votre historique actuel reste restaurable à tout moment (« Versions de vos données »)."],
  };
  const stepDecision = () => {
    const d = w.decision, dl = d.delta || {}, sc = d.proposed_scope || {};
    const allowed = (d.allowed_modes || []).filter((m) => MODES[m]);
    const stores = storesOf(dl);
    const ser = dl.series || {};
    const box = frame(`<div class="banner warning">${icon("warning", "lg")}<div><b>Avant d'importer, une décision de votre part</b>
        <div class="small">${esc(d.message || "")}</div></div></div>
      <div class="card" style="margin-bottom:16px"><div class="card-head"><h2>Ce que contient ce fichier, comparé à vos ventes actuelles</h2></div>
        <div class="card-body">
          <ul class="small" style="margin:0 0 12px">
            ${dl.deposit_period ? `<li>Le fichier couvre du ${date(dl.deposit_period[0])} au ${date(dl.deposit_period[1])} ; vos ventes actuelles, du ${date((dl.active_period || [])[0])} au ${date((dl.active_period || [])[1])}.</li>` : ""}
            ${stores.length ? `<li>Magasin${stores.length > 1 ? "s" : ""} dont des ventes diffèrent : <b>${stores.slice(0, 12).map(esc).join(", ")}</b>${stores.length > 12 ? "…" : ""}.</li>` : ""}
            ${ser.new ? `<li>${plural(ser.new, "nouveau produit/magasin", "nouveaux produits/magasins")} dans le fichier.</li>` : ""}
            ${ser.absent_from_deposit ? `<li>${plural(ser.absent_from_deposit, "série de vos ventes actuelles n'est", "séries de vos ventes actuelles ne sont")} pas dans ce fichier : elle${ser.absent_from_deposit > 1 ? "s" : ""} ne ${ser.absent_from_deposit > 1 ? "seront" : "sera"} retirée${ser.absent_from_deposit > 1 ? "s" : ""} que par un remplacement complet.</li>` : ""}
          </ul>
          ${deltaTable(dl)}
        </div></div>
      <div class="card" style="margin-bottom:16px"><div class="card-head"><h2>Que voulez-vous faire ?</h2></div><div class="card-body stack" id="modes">
        ${allowed.map((m) => `<label class="choice"><input type="radio" name="imode" value="${m}"><span><b>${esc(MODES[m][0])}</b>
          <span class="small muted" style="display:block">${esc(MODES[m][1])}</span>
          ${m === "correction" && sc.start ? `<span class="small" style="display:block;margin-top:4px">Période : du ${date(sc.start)} au ${date(sc.end)} · magasin${(sc.stores || []).length > 1 ? "s" : ""} : ${(sc.stores || []).slice(0, 12).map(esc).join(", ")}${(sc.stores || []).length > 12 ? "…" : ""}</span>
            <label class="small" style="display:flex;gap:6px;margin-top:6px"><input type="checkbox" id="whole-stores"> Remplacer aussi, sur cette période, les produits de ces magasins absents du fichier (ils seront retirés)</label>` : ""}
          </span></label>`).join("")}
        <div class="small muted">${icon("good")} Vos réglages (séries exclues, périodes peu fiables, réglages de prévision) sont conservés. Vos prévisions actuelles restent disponibles jusqu'à leur prochaine préparation.</div>
        <label class="small" style="display:flex;gap:8px;align-items:flex-start"><input type="checkbox" id="iconfirm"> J'ai relu ce qui va changer et je confirme mon choix.</label>
      </div></div>
      <div class="row" style="justify-content:space-between"><button class="btn ghost" id="dback">${icon("left")}Retour</button>
        <button class="btn primary" id="dgo" disabled>${icon("check")}Appliquer mon choix</button></div>`);
    const go = $("#dgo", box);
    const pick = () => $("input[name=imode]:checked", box)?.value;
    const sync = () => { go.disabled = !(pick() && $("#iconfirm", box).checked); };
    $$("input[name=imode]", box).forEach((r) => r.addEventListener("change", sync));
    $("#iconfirm", box).addEventListener("change", sync);
    $("#dback", box).addEventListener("click", () => { w.decision = null; w.extra = {}; w.step = 2; step2(); });
    go.addEventListener("click", async () => {
      const mode = pick();
      if (!mode || !$("#iconfirm", box).checked || go.disabled) return;
      go.disabled = true;
      // le choix est contrôlé (aperçu) avant tout : la publication se confirme ensuite, au récapitulatif
      w.extra = { mode };
      if (mode === "correction") w.extra.correction = { start: sc.start, end: sc.end, stores: sc.stores, series_scope: $("#whole-stores", box)?.checked ? "stores" : "series" };
      await runCheck(mode === "append" ? "Nous préparons l'ajout de vos ventes" : mode === "correction" ? "Nous préparons la correction de vos ventes" : "Nous préparons le remplacement de votre historique");
    });
  };
  // réglages dont la série a disparu : correspondance proposée à confirmer, ou réglages mis en attente
  const stepRisk = () => {
    const r = w.risk, problems = r.problems || [];
    const links = {};
    problems.forEach((p) => { if (p.proposal && p.from && p.from.store_id !== p.proposal.store_id) links[p.from.store_id] = p.proposal.store_id; });
    const canLink = Object.keys(links).length > 0 && problems.every((p) => p.proposal);
    const what = { excluded_series: "Série exclue", unreliable_periods: "Période peu fiable" };
    const box = frame(`<div class="banner warning">${icon("warning", "lg")}<div><b>Certains de vos réglages ne retrouvent pas leurs ventes</b>
        <div class="small">Le fichier n'utilise plus les mêmes codes de magasin ou de produit. Nous ne devinons pas : dites-nous quoi faire de ces réglages.</div></div></div>
      <div class="card" style="margin-bottom:16px"><div class="card-body"><table class="t"><caption class="sr-only">Réglages sans correspondance</caption><thead><tr><th>Réglage</th><th>Concerne</th><th>Correspondance proposée</th></tr></thead>
        <tbody>${problems.slice(0, 50).map((p) => `<tr><td>${esc(what[p.setting] || p.setting)}</td><td>${esc(p.series)}</td><td>${p.proposal ? esc(`${p.proposal.store_id} / ${p.proposal.product_id}`) : "aucune"}</td></tr>`).join("")}</tbody></table></div></div>
      <div class="card"><div class="card-body stack">
        ${canLink ? `<button class="btn primary" id="rlink">${icon("check")}Oui : ${Object.entries(links).slice(0, 6).map(([a, b]) => `${esc(a)} est devenu ${esc(b)}`).join(", ")}</button>` : ""}
        <button class="btn" id="rkeep">Garder ces réglages en attente (ils resserviront si ces ventes reviennent)</button>
        <button class="btn ghost" id="rback">${icon("left")}Retour, ne rien importer</button>
      </div></div>`);
    const resubmit = async (extra) => {
      w.extra = { ...w.extra, ...extra };
      await runCheck("Nous vérifions à nouveau vos ventes");
    };
    $("#rlink", box)?.addEventListener("click", () => resubmit({ identity_links: { stores: links, products: {} } }));
    $("#rkeep", box).addEventListener("click", () => resubmit({ keep_absent_settings: true }));
    $("#rback", box).addEventListener("click", () => { w.risk = null; w.extra = {}; w.step = 2; step2(); });
  };

  // -------------------------------------------------------------- 4. Récapitulatif (M03-L09)
  // Ce qui SERA publié, calculé par le serveur sans rien publier. La confirmation est liée à cet aperçu (jeton
  // `plan`) : si l'espace a changé entre-temps, le serveur refuse et un nouveau récapitulatif est présenté.
  const stepRecap = () => {
    const v = w.preview, ap = v.applied || {}, counts = (v.data_quality || {}).counts || {};
    const unchanged = v.would === "unchanged" || v.would === "already_imported";
    const what = v.would === "already_imported" ? "Ce fichier a déjà été importé et vos ventes ont été corrigées depuis : la correction est conservée, aucune nouvelle version ne sera créée."
      : unchanged ? "Ces ventes sont déjà dans Horizon, à l'identique : aucune nouvelle version ne sera créée."
      : v.would === "initial" ? "Ces ventes deviendront votre historique."
      : v.mode === "append" ? `Ces ventes s'ajouteront à votre historique (${plural(ap.added || 0, "jour de vente ajouté", "jours de vente ajoutés")}).`
      : v.mode === "correction" ? `La période indiquée sera corrigée : ${plural(ap.replaced || 0, "jour remplacé", "jours remplacés")}, ${plural(ap.added || 0, "ajouté", "ajoutés")}, ${plural(ap.removed || 0, "retiré", "retirés")}.`
      : "Ce fichier remplacera votre historique complet ; l'actuel restera restaurable (« Versions de vos données »).";
    const ms = v.model_status || {};
    const months = (v.delta?.months || []);
    const box = frame(`<div class="card" style="margin-bottom:16px"><div class="card-head"><div><h2>Récapitulatif avant publication</h2>
        <div class="sub">Rien n'est encore publié. Relisez, puis confirmez.</div></div>${icon("check", "lg")}</div>
      <div class="card-body stack tight">
        <p class="strong">${esc(what)}</p>
        <ul class="small" style="margin:0;padding-left:18px">
          <li>Dépôt : « ${esc(w.imp?.filename || w.up?.filename || "")} »</li>
          ${v.period ? `<li>Ventes concernées : du ${date(v.period[0])} au ${date(v.period[1])}${v.rows != null ? ` (${plural(v.rows, "ligne", "lignes")} après regroupement par jour)` : ""}.</li>` : ""}
          ${counts.received != null ? `<li>Lignes lues : ${num(counts.received, 0)} · acceptées : ${num(counts.accepted || 0, 0)} · mises de côté (quarantaine) : ${num(counts.quarantined || 0, 0)}${counts.excluded ? ` · exclues : ${num(counts.excluded, 0)}` : ""}.</li>` : ""}
          ${unchanged ? "" : "<li>Vos réglages (séries exclues, périodes peu fiables, réglages de prévision) sont conservés.</li>"}
          ${!unchanged && ["aligned", "different", "unknown"].includes(ms.state) ? "<li>Vos prévisions actuelles restent consultables ; il faudra les préparer à nouveau pour tenir compte de ces ventes.</li>" : ""}
        </ul>
        ${months.length && v.would !== "initial" ? `<details><summary class="small strong" style="cursor:pointer">Avant / après, mois par mois</summary><div class="table-wrap" style="margin-top:8px">${deltaTable(v.delta)}</div></details>` : ""}
        ${(v.notes || []).length ? `<details><summary class="small strong" style="cursor:pointer">Nettoyage prévu sur votre fichier · ${plural(v.notes.length, "point", "points")}</summary><ul class="small" style="margin-top:6px">${v.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></details>` : ""}
        <label class="small" style="display:flex;gap:8px;align-items:flex-start;margin-top:8px"><input type="checkbox" id="rconfirm"> J'ai relu ce récapitulatif et je confirme ${unchanged ? "la fin de cet import" : "la publication de ces ventes"}.</label>
      </div></div>
      <div class="row between wrap"><button class="btn ghost" id="rback">${icon("left")}Modifier mes réponses</button>
        <div class="row wrap"><button class="btn ghost" id="rquit" type="button">Abandonner cet import</button>
        <button class="btn primary" id="rgo" disabled>${icon(unchanged ? "check" : "upload")}${unchanged ? "Terminer" : "Publier ces ventes"}</button></div></div>`);
    const go = $("#rgo", box), ok = $("#rconfirm", box);
    ok.addEventListener("change", () => { go.disabled = !ok.checked; });
    $("#rback", box).addEventListener("click", () => { w.extra = {}; w.step = 2; step2(); });
    $("#rquit", box).addEventListener("click", abandon);
    go.addEventListener("click", publish);
  };
  let publishing = false;
  const publish = async () => {
    if (publishing || !w.preview?.plan) return;
    publishing = true;
    busy(["unchanged", "already_imported"].includes(w.preview.would) ? "Nous terminons l'import" : "Nous publions vos ventes",
      "La publication est atomique : en cas d'échec, vos ventes actuelles restent intactes.");
    try {
      const d = await stepCall("publish", { plan: w.preview.plan, confirm: true });
      idle();
      w.result = d.result;
      w.consent = d.training_consent || null;
      await c.reloadSummary();
      w.q = w.result.stats && w.result.outcome !== "unchanged" ? await api.quality(c.space).catch(() => null) : null;
      w.step = 4; step3();
    } catch (e) {
      idle();
      await refresh();
      if (e.code === "plan_stale" || e.code === "plan_mismatch") {
        publishing = false;
        toast("Vos données ont changé", "Cet espace a été modifié depuis le récapitulatif. Voici le récapitulatif à jour : relisez-le avant de confirmer.", 8000);
        await runCheck("Nous comparons à nouveau votre fichier à vos ventes actuelles");
        return;
      }
      if (w.imp?.state === "rejected") { publishing = false; rejected(e); return; }
      w.step = 3; stepRecap();
      $("#wz", el).insertAdjacentHTML("afterbegin", errorCard(e, "publier vos ventes", { expert: c.expert }));
    } finally { publishing = false; }
  };

  // -------------------------------------------------------------- 5. Validation
  const step3 = () => {
    if (!w.result.stats || ["unchanged", "already_imported"].includes(w.result.outcome)) {   // rien n'a changé
      const r = w.result;
      frame(`<div class="banner accent">${icon("good", "lg")}<div><b>${esc(r.message)}</b>
          <div class="small">Aucune nouvelle version : vos ventes, vos réglages, vos modèles et vos prévisions sont inchangés.</div></div></div>
        <a class="btn primary" href="${c.href("data")}">${icon("left")}Revenir à mes données</a>`);
      return;
    }
    const r = w.result, st = r.stats, q = w.q;
    const ap = r.applied || {};
    const needConsent = w.consent?.policy === "required" && !w.consent.granted && !!w.consent.dataset_version_id;
    const head = r.outcome === "initial" || !r.mode ? "Votre historique est importé."
      : r.mode === "append" ? `Vos nouvelles ventes sont ajoutées (${plural(ap.added || 0, "jour de vente", "jours de vente")}).`
      : r.mode === "correction" ? `Vos ventes sont corrigées : ${plural(ap.replaced || 0, "jour remplacé", "jours remplacés")}, ${plural(ap.added || 0, "ajouté", "ajoutés")}, ${plural(ap.removed || 0, "retiré", "retirés")}.`
      : "Votre historique est remplacé par ce fichier.";
    const ms = r.model_status || {};
    const modelNote = ms.state === "different" || ms.state === "unknown"
      ? `<div class="small" style="margin-top:4px">Vos prévisions actuelles ont été préparées sur vos ventes précédentes ; elles restent consultables. Préparez-les à nouveau pour tenir compte de ces ventes.</div>` : "";
    const box = frame(`<div class="banner accent">${icon("good", "lg")}<div><b>${esc(head)}</b>
        <div class="small">${catalog(st)}, du ${date(st.start)} au ${date(st.end)} (${years(months(st.start, st.end))}).${r.mode && r.mode !== "replace" && r.outcome !== "initial" ? " Le reste de votre historique et vos réglages sont conservés." : ""}${r.mode === "replace" && r.outcome !== "initial" ? " Votre historique précédent reste restaurable." : ""}</div>${modelNote}</div></div>
      ${consequences(c, r, needConsent)}
      ${(r.notes || []).length ? `<details class="card" style="padding:14px 18px;margin-bottom:16px"${r.notes.length <= 6 ? " open" : ""}>
        <summary class="strong" style="cursor:pointer">${icon("good")} Nettoyage fait sur votre fichier · ${plural(r.notes.length, "point", "points")}</summary>
        <div class="small muted" style="margin:8px 0 4px">Rien n'est inventé : une valeur douteuse est écartée ou laissée inconnue, et votre fichier d'origine est conservé tel quel.</div>
        <ul class="small" style="margin-top:6px">${r.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></details>` : ""}
      <div class="stack" id="dec">${decisionCards(q, null, { multi: st.n_stores > 1 })}</div>
      <div class="card" style="margin-top:16px"><div class="card-body row wrap" style="gap:16px">
        <div class="grow"><div class="strong">Dernière étape : préparer vos prévisions</div>
          <div class="small muted">Nous essayons plusieurs méthodes de prévision sur vos ventes et gardons celle qui se trompe le moins.
          Durée estimée : <b>${estimate(st.rows_out)}</b>. Vous pouvez fermer cette page : la préparation continue.</div>
          ${needConsent ? `<label class="small" style="display:flex;gap:8px;align-items:flex-start;margin-top:10px"><input type="checkbox" id="tconsent">
            <span>J'autorise Horizon à utiliser <b>cette version</b> de nos ventes (du ${date(st.start)} au ${date(st.end)}) pour préparer les prévisions.
            <span class="xs muted" style="display:block">Une prochaine importation demandera une nouvelle autorisation : elle n'est jamais reportée d'office.</span></span></label>` : ""}</div>
        <div class="stack tight" style="align-items:flex-end"><button class="btn primary" id="go" ${needConsent ? "disabled" : ""}>${icon("play")}Valider et préparer mes prévisions</button>
          <a class="btn ghost sm" href="${c.href("data")}">Plus tard</a></div>
      </div></div>
      ${c.expert ? `<details class="card" style="padding:14px 18px;margin-top:16px"><summary class="small strong" style="cursor:pointer">Notes techniques d'import</summary>
        <ul class="small" style="margin-top:10px">${(r.notes || []).map((n) => `<li>${esc(n)}</li>`).join("")}${r.plan ? `<li>Découpage : profil ${esc(r.plan.profile)}, test ${date(r.plan.test[0])} → ${date(r.plan.test[1])}</li>` : ""}${r.dataset_version_id ? `<li>Version de données : ${esc(r.dataset_version_id)}</li>` : ""}</ul></details>` : ""}`);
    $("#tconsent", box)?.addEventListener("change", (e) => { $("#go", box).disabled = !e.target.checked; });
    $("#go", box).addEventListener("click", async (e) => {
      const b = e.currentTarget;
      if (b.disabled) return;
      b.disabled = true;
      try {
        if (needConsent) {
          if (!$("#tconsent", box)?.checked) { b.disabled = false; return; }
          w.consent = await api.grantTrainingConsent(c.space, w.consent.dataset_version_id);
        }
        await applyDecisions(c, q, readDecisions($("#dec", box)));
      } catch (err) { toastError(err, "enregistrer vos choix"); b.disabled = false; return; }
      prepare(c, b);
    });
  };

  // -------------------------------------------------------------- Reprise (rechargement, autre onglet)
  const resume = async (iid) => {
    let d;
    try { d = await api.importDetail(c.space, iid); } catch (e) { toastError(e, "reprendre cet import"); return; }
    w.imp = d.import;
    const o = w.imp.options || {};
    if (o.missing_days) w.missing = o.missing_days;
    if (o.holidays) w.holidays = o.holidays;
    if (o.quality_decisions) w.qd = { ...o.quality_decisions };
    w.ov = { roles: {}, columns: {}, confirm: {}, decisions: {} };
    w.conventions = {};
    w.roleQs = [];
    const er = w.imp.error ? new ApiError(w.imp.error.status || 422, { code: w.imp.error.code, message: w.imp.error.message }) : null;
    if (d.upload?.no_sales) {
      w.up = { upload_id: iid, assembly: d.upload.assembly };
      w.err = { e: new ApiError(422, { code: "no_sales", message: w.imp.error?.message || "Nous n'avons pas trouvé vos ventes dans ces fichiers.", upload_id: iid, assembly: d.upload.assembly }), what: "déposer vos fichiers" };
      w.step = 0; step0();
      return;
    }
    if (!d.upload) { toast("Import illisible", "Cet import ne peut pas être repris : déposez à nouveau vos fichiers.", 7000); return; }
    w.up = d.upload;
    w.mapping = { ...(w.imp.mapping || w.up.mapping) };
    const st = w.imp.state;
    if (st === "profiled" || st === "mapping_pending") {
      w.err = er ? { e: er, what: "lire votre fichier" } : null;
      w.editing = !w.up.assembly && w.up.fields.some((f) => f.required && !w.mapping[f.key]);
      w.step = 1; step1();
      return;
    }
    if ((st === "decisions_pending" || st === "ready") && d.check) { showCheck(d.check); return; }
    w.step = 2; step2();
    if (er) $("#wz", el).insertAdjacentHTML("afterbegin", errorCard(er, "vérifier vos ventes", { expert: c.expert }));
  };
  const resumeBanner = (o) => {
    const wz = $("#wz", el);
    if (!wz || w.imp || w.step !== 0) return;
    const can = o.actions || [];
    wz.insertAdjacentHTML("afterbegin", `<div class="banner accent" id="resume" style="margin-bottom:16px">${icon("info", "lg")}<div class="grow">
      <b>Un import n'est pas terminé : « ${esc(o.filename || "fichiers déposés")} »</b>
      <div class="small">${esc(o.label)}${o.busy ? " · traitement en cours" : ""}${o.expires_in_hours != null ? ` · conservé encore ${plural(Math.max(1, Math.round(o.expires_in_hours)), "heure", "heures")} environ` : ""}.
        Rien n'est publié tant que vous n'avez pas confirmé le récapitulatif.</div>
      <div class="row wrap" style="margin-top:8px"><button class="btn primary sm" id="res-go" type="button" ${can.length ? "" : "disabled"}>Reprendre où j'en étais</button>
        <button class="btn ghost sm" id="res-drop" type="button" ${can.includes("abandon") ? "" : "disabled"}>Abandonner cet import</button></div></div></div>`);
    $("#res-go", wz).addEventListener("click", (e) => { e.currentTarget.disabled = true; resume(o.id); });
    $("#res-drop", wz).addEventListener("click", async (e) => {
      e.currentTarget.disabled = true;
      w.imp = o;
      await abandon();
    });
  };

  step0();
  api.imports(c.space).then(({ open }) => { if (open && document.body.contains(el)) resumeBanner(open); }).catch(() => { /* sans historique : dépôt neuf */ });
}

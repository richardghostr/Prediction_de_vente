// M06-L08 : centre de données — vue d'ensemble (et première utilisation), point d'entrée unique des imports,
// historique et versions. Lectures seules (`donnees-interface/1`) ; toute écriture passe par les parcours existants
// (assistant d'import M03, imports et saisie M05, plan M04, retour arrière M03 confirmé). Aucun score global.
import { api } from "../api.js";
import { $, date, empty, errorCard, esc, icon, num, plural, skeleton, toast, toastError } from "../ui.js";
import { ageText, ANOMALY_STATE, domainState, firstUseSteps, qualityGroups, STEP_STATE } from "../data_logic.js";
import { fieldLabel } from "../inv_fields.js";

const EX = "/assets/exemples/";
const fmtDay = (s) => (s ? date(String(s).slice(0, 10)) : "—");
const nav = (c) => `<nav class="dc-links" aria-label="Aller plus loin"><span class="small muted">Aller plus loin :</span>
    <a href="${c.href("sales")}">Analyses des ventes</a><a href="${c.href("models", { tab: "preparer" })}">Préparer les prévisions</a>
    <a href="${c.href("forecasts")}">Prévisions</a><a href="${c.href("stocks", { tab: "apercu" })}">Situation des stocks</a>
    <a href="${c.href("stocks", { tab: "produits" })}">Produits à suivre</a></nav>`;

// =================================================================================================== vue d'ensemble
export async function overviewPage(el, c, alive) {
  el.innerHTML = skeleton(3);
  const [ov, imp] = await Promise.all([api.dataOverview(c.space), api.imports(c.space).catch(() => null)]);
  if (!alive()) return;
  const writer = !c.readOnly && c.canWrite !== false;
  if (ov.sales.status !== "present") return firstUse(el, c, ov, imp?.open || null, writer);
  const s = ov.sales, v = ov.version || {}, q = ov.quality || {};
  const kpi = (label, value, foot = "") => `<div class="card kpi"><div class="label">${label}</div><div class="value num">${value}</div>${foot ? `<div class="foot">${foot}</div>` : ""}</div>`;
  const multi = (s.n_stores || 0) > 1;
  el.innerHTML = `
    <header class="page-head"><div><h1>Vos données</h1>
      <p>${v.active ? `Version active publiée le ${esc(fmtDay(v.published_at))}${v.count > 1 ? ` · ${plural(v.count, "version conservée", "versions conservées")}` : ""}` : "Données antérieures au suivi des versions"}</p></div>
      ${writer ? `<div class="row wrap"><a class="btn primary" href="${c.href("data", { tab: "importer" })}">${icon("upload")}Importer des données</a></div>` : ""}</header>
    ${imp?.open ? `<p class="banner info small" role="note">${icon("info")}<span>Un import est en cours (« ${esc(imp.open.filename || "fichier")} », ${esc(imp.open.label || imp.open.state)}). <a href="${c.href("data", { tab: "importer", kind: "ventes" })}">Le reprendre</a></span></p>` : ""}
    <div class="kpis">
      ${kpi("Période des ventes", `${esc(fmtDay(s.period?.start))} → ${esc(fmtDay(s.period?.end))}`, esc(ageText(s.age_days)))}
      ${kpi(multi ? "Produits et magasins" : "Produits suivis", multi ? `${num(s.n_products, 0)} <span class="unit">produits</span> · ${num(s.n_stores, 0)} <span class="unit">magasins</span>` : num(s.n_series, 0),
        multi ? plural(s.n_series, "couple produit-magasin", "couples produit-magasin") : "")}
      ${kpi("Lignes publiées", s.rows != null ? num(s.rows, 0) : "—", s.rows_quarantined ? `${plural(s.rows_quarantined, "ligne mise de côté", "lignes mises de côté")} (consultables)` : "aucune ligne mise de côté")}
      ${kpi("Qualité du dernier import", q.available ? (q.blocking ? `<span class="badge critical">${plural(q.blocking, "point bloquant", "points bloquants")}</span>` : q.pending ? `<span class="badge warning">${plural(q.pending, "décision en attente", "décisions en attente")}</span>` : '<span class="badge good">aucune décision en attente</span>') : "non disponible",
        q.available ? `<a href="${c.href("data", { tab: "qualite" })}">${plural(q.anomalies || 0, "point relevé", "points relevés")} : voir le détail</a>` : "import antérieur au rapport de qualité")}
    </div>
    ${ov.next_actions?.length ? `<section class="card" style="margin-bottom:16px" aria-labelledby="dc-next"><div class="card-head"><div><h2 id="dc-next">Actions utiles</h2>
      <div class="sub">Tirées de l'état réel de vos données ; aucune n'est faite à votre place.</div></div></div>
      <div class="card-body"><ul class="list">${ov.next_actions.map((a) => `<li class="list-item">${icon(a.id === "autoriser" || a.id === "preparer" ? "play" : a.id === "importer_ventes" ? "upload" : "info")}<span>${esc(a.text)}</span>${actionLink(c, a.id)}</li>`).join("")}</ul></div></section>` : ""}
    <div class="grid g-2" style="align-items:start">
      <section class="card" aria-labelledby="dc-sales"><div class="card-head"><div><h2 id="dc-sales">Ventes</h2><div class="sub">Source de vérité : la version active. Chaque import est conservé tel quel.</div></div></div>
        <div class="card-body"><dl class="dl">
          <dt>Version active</dt><dd>${v.active ? `<span class="mono xs">${esc(v.active)}</span>${c.expert ? "" : ""}` : "aucune (espace antérieur au suivi des versions)"}</dd>
          <dt>Provenance</dt><dd>${v.sources?.length ? esc(v.sources.slice(0, 4).join(", ")) + (v.sources.length > 4 ? ` et ${v.sources.length - 4} autre${v.sources.length - 4 > 1 ? "s" : ""}` : "") : "—"}</dd>
          <dt>Prix de vente</dt><dd>${s.price === "present" ? "fournis" : "non fournis (facultatif : ils permettent de valoriser les ventes)"}</dd>
          <dt>Promotions</dt><dd>${s.promotions === "present" ? "fournies dans l'historique" : "non fournies (facultatif)"}</dd>
          <dt>Unité, devise</dt><dd>${s.units?.column ? "unité lue dans vos fichiers" : "unité non précisée"} · ${s.units?.currency_column ? "devise lue dans vos fichiers" : "devise non précisée"}</dd>
          <dt>Produits mis de côté</dt><dd>${s.excluded_series ? `${num(s.excluded_series, 0)} (par votre décision)` : "aucun"}${s.unreliable_periods ? ` · ${plural(s.unreliable_periods, "période peu fiable déclarée", "périodes peu fiables déclarées")}` : ""}</dd>
        </dl></div></section>
      <section class="card" aria-labelledby="dc-model"><div class="card-head"><div><h2 id="dc-model">Prévisions et autorisation</h2><div class="sub">L'entraînement reste dans Prévoir ; une nouvelle version n'autorise jamais un entraînement d'elle-même.</div></div></div>
        <div class="card-body"><dl class="dl">
          <dt>Modèle actif</dt><dd>${ov.model.present ? `entraîné le ${esc(fmtDay(ov.model.created_at))}, ventes apprises jusqu'au ${esc(fmtDay(ov.model.trained_through))}` : "aucun"}</dd>
          <dt>Version utilisée</dt><dd>${esc({ aligned: "la version active", different: "une version antérieure : les nouvelles données ne sont pas encore prises en compte", unknown: "inconnue (modèle antérieur au suivi des versions)", no_model: "—", unreadable: "modèle illisible : relancez la préparation des prévisions" }[v.model?.state] || "—")}</dd>
          <dt>Autorisation d'entraînement</dt><dd>${ov.consent.granted ? '<span class="badge good">donnée pour la version active</span>' : '<span class="badge warning">non donnée pour la version active</span>'}</dd>
        </dl><p class="small" style="margin:10px 0 0"><a href="${c.href("models", { tab: "preparer" })}">${icon("play")}Préparer les prévisions</a></p></div></section>
    </div>
    <section class="card" style="margin-top:16px" aria-labelledby="dc-dom"><div class="card-head"><div><h2 id="dc-dom">Informations fournies</h2>
      <div class="sub">Seules les informations réellement prises en charge sont listées. Un domaine facultatif absent n'est pas une erreur ; il ouvre seulement certaines fonctions.</div></div></div>
      <div class="table-wrap"><table class="t"><caption class="sr-only">Domaines de données : état, rôle et dernier import</caption>
        <thead><tr><th scope="col">Information</th><th scope="col">État</th><th scope="col">Ce qu'elle permet</th><th scope="col" class="r">Lignes</th><th scope="col">Dernier ajout</th></tr></thead>
        <tbody>${ov.domains.map((d) => { const stt = domainState(d); return `<tr data-domain="${esc(d.id)}"><th scope="row">${esc(d.label)}</th>
          <td><span class="badge ${stt.tone}">${esc(stt.label)}</span></td><td class="small">${esc(d.enables || "")}</td>
          <td class="r">${d.rows != null ? num(d.rows, 0) : d.id === "sales" && s.rows != null ? num(s.rows, 0) : "—"}</td>
          <td class="small">${d.last_imported_at ? esc(fmtDay(d.last_imported_at)) : d.within ? "avec les ventes" : "—"}</td></tr>`; }).join("")}</tbody></table></div>
      <div class="card-body small muted">Ventes et stocks sont importés par deux chaînes distinctes, chacune avec ses contrôles et son historique : aucune publication commune n'existe.</div></section>
    ${nav(c)}`;
}

function actionLink(c, id) {
  const href = { importer_ventes: c.href("data", { tab: "importer", kind: "ventes" }), autoriser: c.href("models", { tab: "preparer" }),
    preparer: c.href("models", { tab: "preparer" }), prix: c.href("data", { tab: "importer" }), stock: c.href("data", { tab: "importer" }) }[id];
  return href ? ` <a class="small" href="${href}">Ouvrir</a>` : "";
}

// =================================================================================================== première utilisation
function firstUse(el, c, ov, open, writer) {
  const steps = firstUseSteps(ov, open);
  el.innerHTML = `
    <header class="page-head"><div><h1>Bienvenue dans votre espace</h1>
      <p>Horizon part de vos ventes. Chaque étape ci-dessous reflète l'état réel de votre espace ; vous pouvez la reprendre après un rechargement.</p></div></header>
    ${!writer ? `<div class="card">${empty({ ic: "data", title: "Aucune donnée", text: c.readOnly ? "Espace de démonstration en lecture seule." : "Votre rôle dans cet espace permet de consulter, pas d'importer des ventes." })}</div>` : `
    <div class="grid g-main" style="align-items:start">
      <section class="card" aria-labelledby="fu-h"><div class="card-head"><div><h2 id="fu-h">Premiers pas</h2><div class="sub">Une étape « en cours » se reprend là où vous l'avez laissée.</div></div></div>
        <ol class="fu-steps">${steps.map((st, i) => { const k = STEP_STATE[st.state]; return `<li class="fu-step" data-step="${st.id}" data-state="${st.state}" ${st.state === "en_cours" || (st.state === "a_faire" && !steps.slice(0, i).some((x) => x.state === "a_faire" || x.state === "en_cours")) ? 'aria-current="step"' : ""}>
          <span class="fu-n" aria-hidden="true">${i + 1}</span><div class="fu-b"><div class="fu-t">${esc(st.label)} <span class="badge ${k.tone}">${esc(k.label)}</span></div>
          <div class="small muted">${esc(st.detail)}</div></div></li>`; }).join("")}</ol>
        <div class="card-body"><a class="btn primary" href="${c.href("data", { tab: "importer", kind: "ventes" })}">${icon("upload")}${open ? "Reprendre l'import en cours" : "Importer vos ventes"}</a>
          <a class="btn" href="${c.href("data", { tab: "importer" })}">Voir tous les types d'import</a></div></section>
      <section class="card" aria-labelledby="fu-need"><div class="card-head"><div><h2 id="fu-need">Ce qui est indispensable, ce qui est facultatif</h2></div></div>
        <div class="card-body"><dl class="dl dl-stack">
          <dt>Ventes (indispensable)</dt><dd>date, produit, quantité vendue : analyses des ventes, puis préparation des prévisions si l'historique est suffisant.</dd>
          <dt>Prix (facultatif)</dt><dd>valoriser les ventes et les prévisions ; un prix inconnu n'est jamais compté pour 0.</dd>
          <dt>Stocks courants (facultatif)</dt><dd>projection du stock.</dd>
          <dt>Commandes et délais (facultatif)</dt><dd>nécessaires à certaines recommandations de commande.</dd>
          <dt>Coûts (facultatif)</dt><dd>seulement certaines analyses économiques simulées.</dd>
        </dl><p class="xs muted" style="margin:10px 0 0">Importer quelques fichiers ne garantit aucun niveau de recommandation : chaque calcul vérifie ses propres conditions.</p></div></section>
    </div>
    ${examplesCard()}`}`;
}

let EXAMPLES_CACHE = null;
function examplesCard(list = EXAMPLES_CACHE) {
  const items = list || [
    { file: "ventes_simple.csv", label: "Ventes d'un seul magasin", note: "format seulement : historique trop court pour préparer des prévisions" },
    { file: "ventes_multi_magasins_prix.csv", label: "Ventes de plusieurs magasins, avec prix", note: "format seulement" },
    { file: "ventes_demo_200_jours.csv", label: "Jeu de démonstration complet (200 jours)", note: "données fictives : à n'importer que dans un espace d'essai" },
  ];
  return `<section class="card" style="margin-top:16px" aria-labelledby="ex-h"><div class="card-head"><div><h2 id="ex-h">Modèles de fichiers</h2>
      <div class="sub">Fichiers fictifs, au format accepté par Horizon. Rien n'est importé tant que vous ne déposez pas vous-même un fichier.</div></div></div>
    <div class="card-body"><ul class="list">${items.map((e) => `<li class="list-item">${icon("table")}<span><a href="${EX}${esc(e.file)}" download>${esc(e.label)}</a>
      <span class="xs muted"> · ${esc(e.note)}</span></span></li>`).join("")}</ul></div></section>`;
}

// =================================================================================================== importer des données
export async function importHub(el, c, alive) {
  el.innerHTML = skeleton(3);
  const cat = await api.dataImports(c.space);
  if (!alive()) return;
  EXAMPLES_CACHE = cat.examples;
  const writer = !c.readOnly && c.canWrite !== false;
  const ex = (type) => (cat.examples || []).filter((e) => e.type === type);
  const cols = (arr, inv) => arr.map((n) => esc(inv ? fieldLabel(n) : n)).join(", ");
  const sales = cat.sales;
  const exLinks = (type) => ex(type).map((e) => `<a href="${EX}${esc(e.file)}" download>${esc(e.label)}</a>${e.training ? "" : ' <span class="xs muted">(modèle de format)</span>'}`).join(" · ");
  el.innerHTML = `
    <header class="page-head"><div><h1>Importer des données</h1><p>Choisissez le type d'information que vous apportez. Rien n'est publié sans un contrôle puis votre confirmation.</p></div></header>
    <p class="banner accent small" role="note">${icon("info")}<span>${esc(cat.note)}</span></p>
    ${!writer ? `<p class="banner warning small" role="note">${icon("warning")}<span>Votre rôle permet de consulter les formats, pas d'importer.</span></p>` : ""}
    <section class="card imp-card" aria-labelledby="imp-sales"><div class="card-head"><div><h2 id="imp-sales">${esc(sales.label)}</h2>
      <div class="sub">Formats : ${esc(sales.formats.join(", "))} · plusieurs fichiers ou un dossier acceptés · jusqu'à ${num(sales.max_mib, 0)} Mio par dépôt</div></div>
      ${writer ? `<a class="btn primary" href="${c.href("data", { tab: "importer", kind: "ventes" })}">${icon("upload")}Importer des ventes</a>` : ""}</div>
      <div class="card-body grid g-2" style="gap:12px 24px">
        <div><h3 class="h-sm">Colonnes nécessaires</h3><p class="small">${esc(sales.required.join(", "))}</p>
          <h3 class="h-sm">Colonnes facultatives</h3><p class="small">${esc(sales.optional.join(", "))}</p>
          ${exLinks("ventes") ? `<h3 class="h-sm">Exemples</h3><p class="small">${exLinks("ventes")}</p>` : ""}</div>
        <div><details class="imp-more"><summary class="small strong">Ce qui se passe à l'import</summary><ul class="small">${sales.consequences.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></details>
          <details class="imp-more"><summary class="small strong">Mises à jour et corrections</summary><ul class="small">${sales.update_rules.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
          <p class="xs muted">${esc(sales.rollback)}.</p></details></div></div></section>
    <section class="card" style="margin-top:16px" aria-labelledby="imp-inv"><div class="card-head"><div><h2 id="imp-inv">Stocks et approvisionnement</h2>
      <div class="sub">Chaque table s'importe séparément (${esc(cat.inventory[0]?.formats.join(", ") || "")} · un fichier à la fois · jusqu'à ${num(cat.inventory[0]?.max_mib || 0, 0)} Mio). Toutes sont facultatives.</div></div>
      ${writer ? `<a class="btn" href="${c.href("stocks", { tab: "imports" })}">${icon("upload")}Importer un fichier de stock</a>` : ""}</div>
      <div class="table-wrap"><table class="t imp-inv t-stack"><caption class="sr-only">Tables d'approvisionnement : colonnes et actions</caption>
        <thead><tr><th scope="col">Information</th><th scope="col">Ce qu'elle permet</th><th scope="col">Colonnes nécessaires</th><th scope="col">Actions</th></tr></thead>
        <tbody>${cat.inventory.map((t) => `<tr data-table="${esc(t.id)}"><th scope="row">${esc(t.label)}</th><td class="small" data-label="Permet">${esc(t.enables)}</td>
          <td class="small" data-label="Colonnes nécessaires">${cols(t.required.filter((n) => n !== "known_at"), true)}${t.required.includes("known_at") ? ", date de connaissance" : ""}
            <details class="xs"><summary>Facultatives</summary>${cols(t.optional, true) || "aucune"}</details></td>
          <td class="small nowrap imp-act" data-label="Importer">${writer ? `<a href="${c.href("stocks", { tab: "imports", kind: t.id })}">Fichier<span class="sr-only"> : ${esc(t.label)}</span></a>${t.manual_entry ? ` · <a href="${c.href("stocks", { tab: "preparation", form: t.id })}">Saisie</a>` : ""}` : "—"}
            ${ex(t.id).map((e) => ` · <a href="${EX}${esc(e.file)}" download>Exemple</a>`).join("")}</td></tr>`).join("")}</tbody></table></div>
      <div class="card-body small"><details class="imp-more"><summary class="small strong">Règles des imports de stock</summary><ul>${cat.inventory[0]?.consequences.map((x) => `<li>${esc(x)}</li>`).join("")}${cat.inventory[0]?.update_rules.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></details>
        <p class="xs muted">Une information absente n'est jamais un zéro ; une contrainte inconnue n'est jamais déclarée inexistante ; aucune unité n'est convertie.</p></div></section>
    <section class="card" style="margin-top:16px" aria-labelledby="imp-plan"><div class="card-head"><div><h2 id="imp-plan">${esc(cat.plan.label)}</h2>
      <div class="sub">Formats : ${esc(cat.plan.formats.join(", "))} · colonnes : ${esc(cat.plan.required.join(", "))} (magasin facultatif)</div></div>
      <a class="btn" href="${c.href("events")}">${icon("calendar")}Ouvrir les événements à venir</a></div>
      <div class="card-body"><ul class="small">${cat.plan.consequences.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></div></section>
    <p class="small muted" style="margin-top:12px">Pour ajouter vos prévisions à votre propre fichier de produits, utilisez <a href="${c.href("fill")}">Compléter un fichier</a> : ce n'est pas un import.</p>`;
}

// =================================================================================================== historique et versions
export async function historyPage(el, c, alive, { versionsCard }) {
  el.innerHTML = skeleton(3);
  // M06-L10 (UX-112) : une lecture en échec reste une erreur (carte role=alert), jamais une liste vide ni une note grise.
  const fail = (e) => ({ failed: e });
  const [v, imp, inv] = await Promise.all([api.versions(c.space).catch(fail), api.imports(c.space).catch(fail),
    api.inv.imports(c.space).catch(fail)]);
  if (!alive()) return;
  const viewer = c.readOnly || c.canWrite === false;
  const running = c.summary?.job && ["running", "queued", "claimed", "cancelling"].includes(c.summary.job.state);
  const vers = v.versions || [];
  const opt = (sel) => vers.map((x, i) => `<option value="${esc(x.dataset_version_id)}" ${i === sel ? "selected" : ""}>${esc(fmtDay(x.created_at))} · ${x.rows != null ? `${num(x.rows, 0)} lignes` : ""}${x.current ? " (active)" : ""}</option>`).join("");
  const sessions = (imp?.imports || []).slice(0, 30);
  const batches = (inv?.batches || []).slice(0, 50);
  el.innerHTML = `
    <header class="page-head"><div><h1>Historique et versions</h1><p>Versions de vos ventes, lots de stock et imports, chacun avec son propre historique : il n'existe pas de version globale unique.</p></div></header>
    <div id="hist-versions" style="margin-bottom:16px"></div>
    ${vers.length > 1 ? `<section class="card" style="margin-bottom:16px" aria-labelledby="cmp-h"><div class="card-head"><div><h2 id="cmp-h">Comparer deux versions de vos ventes</h2>
      <div class="sub">Comparaison descriptive : rien n'est modifié ni restauré.</div></div></div>
      <div class="card-body"><form id="cmp-f" class="row wrap" style="gap:8px;align-items:end">
        <label class="small">Ancienne version<select class="select" name="a">${opt(1)}</select></label>
        <label class="small">Nouvelle version<select class="select" name="b">${opt(0)}</select></label>
        <button class="btn sm" type="submit">${icon("check")}Comparer</button></form><div id="cmp-out" role="status" aria-live="polite"></div></div></section>` : ""}
    <section class="card" style="margin-bottom:16px" aria-labelledby="ses-h"><div class="card-head"><div><h2 id="ses-h">Imports de ventes</h2><div class="sub">États des sessions d'import (les fichiers d'origine ne sont jamais modifiés)</div></div></div>
      ${imp?.failed ? `<div class="card-body">${errorCard(imp.failed, "lire les imports de ventes")}</div>` : sessions.length ? `<div class="table-wrap"><table class="t"><caption class="sr-only">Sessions d'import de ventes</caption><thead><tr><th scope="col">Commencé le</th><th scope="col">Fichier</th><th scope="col">État</th><th scope="col" class="r">Lignes</th></tr></thead>
        <tbody>${sessions.map((s) => `<tr><td class="small">${esc(fmtDay(s.created_at))}</td><td class="small dc-name">${esc(s.filename || "—")}</td><td><span class="badge ${s.state === "published" ? "good" : s.state === "rejected" ? "serious" : ["abandoned", "superseded", "unchanged"].includes(s.state) ? "" : "info"}">${esc(s.label || s.state)}</span></td>
          <td class="r">${s.rows != null ? num(s.rows, 0) : "—"}</td></tr>`).join("")}</tbody></table></div>` : `<div class="card-body small muted">Aucune session d'import enregistrée (les imports antérieurs au parcours guidé figurent dans les versions).</div>`}</section>
    <section class="card" aria-labelledby="lot-h"><div class="card-head"><div><h2 id="lot-h">Lots de stock et d'approvisionnement</h2><div class="sub">Chaque lot est immuable ; une correction est un nouveau lot, connu plus tard.</div></div></div>
      ${inv?.failed ? `<div class="card-body">${errorCard(inv.failed, "lire les lots de stock")}</div>` : batches.length ? `<div class="table-wrap"><table class="t"><caption class="sr-only">Lots d'inventaire publiés</caption><thead><tr><th scope="col">Publié le</th><th scope="col">Information</th><th scope="col">Origine</th><th scope="col" class="r">Lignes</th><th scope="col" class="r">Rejetées</th></tr></thead>
        <tbody>${batches.map((b) => `<tr><td class="small">${esc(fmtDay(b.imported_at))}</td><td>${esc(INV_LABEL[b.table] || b.table)}</td><td class="small">${esc(b.source === "saisie" ? "saisie" : "fichier")}</td>
          <td class="r">${num(b.rows, 0)}</td><td class="r">${b.rejected ? num(b.rejected, 0) : "0"}</td></tr>`).join("")}</tbody></table></div>` : `<div class="card-body small muted">Aucun lot de stock publié.</div>`}</section>
    <p class="small muted" style="margin-top:12px">Les modèles entraînés et leurs versions de données : <a href="${c.href("models")}">Fiabilité des modèles</a>. Les anciens entraînements ne sont jamais recalculés.</p>`;
  if (v.failed) $("#hist-versions", el).innerHTML = errorCard(v.failed, "lire l'historique des versions");
  else versionsCard($("#hist-versions", el), c, viewer, running);
  const f = $("#cmp-f", el);
  f?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const out = $("#cmp-out", el);
    if (f.a.value === f.b.value) { out.innerHTML = '<p class="small">Choisissez deux versions différentes.</p>'; return; }
    out.innerHTML = skeleton(1);
    try { out.innerHTML = compareHtml(await api.dataCompare(c.space, f.a.value, f.b.value)); }
    catch (err) { out.innerHTML = ""; toastError(err, "la comparaison des versions"); }
  });
}

const INV_LABEL = { stock_snapshot: "Relevés de stock", purchase_order_line: "Commandes fournisseur", receipt: "Réceptions",
  lead_time: "Délais fournisseur", order_constraint: "Contraintes de commande", calendar: "Calendriers", cost: "Coûts",
  perishability: "Péremption", item_setting: "Réglages par article", promotion: "Promotions annoncées" };

/** Fichiers sources : un même nom des deux côtés = nouveau contenu sous le même nom (comparaison par empreinte). */
function filesHtml(added, removed, list) {
  if (!added.length && !removed.length) return "";
  const same = added.filter((n) => removed.includes(n));
  const add = added.filter((n) => !same.includes(n)), rem = removed.filter((n) => !same.includes(n));
  const parts = [same.length ? `nouveau contenu sous le même nom : ${list(same, same.length)}` : "",
    add.length ? `ajoutés : ${list(add, add.length)}` : "", rem.length ? `retirés : ${list(rem, rem.length)}` : ""].filter(Boolean);
  return `<dt>Fichiers</dt><dd>${parts.join(" · ")}</dd>`;
}

function compareHtml(d) {
  const k = d.counts || {};
  const list = (arr, n) => (arr?.length ? `${arr.map(esc).join(", ")}${n > arr.length ? ` et ${num(n - arr.length, 0)} autres` : ""}` : "aucun");
  return `<dl class="dl" style="margin-top:12px">
    <dt>Jours de vente</dt><dd>${num(k.added || 0, 0)} ajoutés · ${num(k.identical || 0, 0)} identiques · ${num(k.changed || 0, 0)} avec une valeur modifiée · ${num(k.parent_only || 0, 0)} absents de la nouvelle version</dd>
    <dt>Période</dt><dd>${d.period?.from ? `${esc(fmtDay(d.period.from[0]))} → ${esc(fmtDay(d.period.from[1]))}` : "—"} puis ${d.period?.to ? `${esc(fmtDay(d.period.to[0]))} → ${esc(fmtDay(d.period.to[1]))}` : "—"} (${plural(d.period?.dates_added || 0, "date ajoutée", "dates ajoutées")})</dd>
    <dt>Nouveaux produits</dt><dd>${list(d.products?.added, d.products?.n_added)}</dd>
    <dt>Produits absents</dt><dd>${list(d.products?.absent, d.products?.n_absent)}</dd>
    <dt>Magasins</dt><dd>apparus : ${list(d.stores?.added, d.stores?.added?.length)} · absents : ${list(d.stores?.absent, d.stores?.absent?.length)}</dd>
    ${filesHtml(d.sources_added || [], d.sources_removed || [], list)}
  </dl><p class="xs muted">${esc(d.note)}</p>`;
}

// =================================================================================================== qualité orientée résolution
// Problème → population → explication → correction → nouveau contrôle. Aucun score global ; la quarantaine reste
// consultable ; une décision se prend dans « Vos choix » (même page) ou au prochain import, jamais d'office.
export async function qualityPage(el, c, alive) {
  let r = null, err = null;
  try { r = await api.dataQuality(c.space); } catch (e) { err = e; }
  if (!alive()) return;
  const head = `<header class="page-head"><div><h1>Qualité des données</h1><p>Ce qui a été relevé au dernier import de ventes, ce que cela change et comment le corriger.</p></div>
    ${!c.readOnly && c.canWrite !== false ? `<div class="row wrap"><a class="btn" href="${c.href("data", { tab: "importer", kind: "ventes" })}">${icon("upload")}Importer un fichier corrigé</a></div>` : ""}</header>`;
  if (!r) {
    el.innerHTML = head + `<div class="card" style="margin-bottom:16px"><div class="card-body small muted">${icon("info")} ${err?.status === 404
      ? "Aucun rapport de qualité détaillé : l'historique a été importé avant le contrôle de qualité. Les points ci-dessous restent valables."
      : `Rapport de qualité indisponible : ${esc(err?.message || "")}`}</div></div>`;
    return;
  }
  const k = r.counts || {};
  const nB = Array.isArray(r.blocking) ? r.blocking.length : Number(r.blocking) || 0;
  const nP = Array.isArray(r.pending) ? r.pending.length : Number(r.pending) || 0;
  const groups = qualityGroups(r.anomalies);
  const info = (a) => a.severity === "INFO" && (a.state === "open" || !a.state);
  const pop = (a) => [a.rows ? plural(a.rows, "ligne concernée", "lignes concernées") : a.rows === 0 ? "ensemble du fichier" : "non chiffrée",
    a.column ? `colonne « ${esc(a.column)} »` : "", a.file ? `fichier « ${esc(a.file)} »` : ""].filter(Boolean).join(" · ");
  const row = (a) => `<li class="dq-item" data-rule="${esc(a.rule_id)}"><div class="dq-t"><span class="strong">${esc(a.description || a.rule_id)}</span>
      ${info(a) ? "" : `<span class="badge ${a.state === "blocked" ? "critical" : ["accepted", "applied"].includes(a.state) ? "good" : ""}">${esc(ANOMALY_STATE[a.state] || a.state)}</span>`}</div>
    <dl class="dl dq-dl"><dt>Population</dt><dd>${pop(a)}</dd>
      ${a.consequence ? `<dt>Conséquence</dt><dd>${esc(a.consequence)}</dd>` : ""}
      ${a.action && !/^aucune\.?$/i.test(a.action.trim()) ? `<dt>Correction possible</dt><dd>${esc(a.action)}</dd>` : ""}
      ${c.expert ? `<dt>Règle</dt><dd class="mono xs">${esc(a.rule_id)}${a.reversible ? " · réversible" : ""}</dd>` : ""}</dl></li>`;
  el.innerHTML = head + `
    <div class="kpis">
      <div class="card kpi"><div class="label">Lignes reçues</div><div class="value num">${k.received != null ? num(k.received, 0) : "—"}</div></div>
      <div class="card kpi"><div class="label">Lignes retenues</div><div class="value num">${k.accepted != null ? num(k.accepted, 0) : "—"}</div></div>
      <div class="card kpi"><div class="label">Mises de côté</div><div class="value num">${num((k.quarantined || 0) + (k.excluded || 0), 0)}</div>
        <div class="foot">${k.quarantined ? `<a href="/api/spaces/${encodeURIComponent(c.space)}/quarantine.csv" download>Télécharger les lignes et leur motif</a>` : "aucune ligne en quarantaine"}</div></div>
      <div class="card kpi"><div class="label">Points à traiter</div><div class="value num">${num(nB + nP, 0)}</div><div class="foot">${nB ? plural(nB, "bloquant", "bloquants") : "aucun bloquant"}</div></div>
    </div>
    ${groups.length ? groups.map((g) => `<section class="card" style="margin-bottom:12px" aria-labelledby="dq-${g.id}"><div class="card-head"><div>
        <h2 id="dq-${g.id}"><span class="badge ${g.tone}">${esc(g.label)}</span> ${plural(g.open.length + g.treated.length, "point", "points")}</h2><div class="sub">${esc(g.text)}</div></div></div>
      <div class="card-body"><ul class="dq-list">${g.open.map(row).join("")}</ul>
        ${g.treated.length ? `<details><summary class="small">${plural(g.treated.length, "point déjà traité", "points déjà traités")}</summary><ul class="dq-list">${g.treated.map(row).join("")}</ul></details>` : ""}</div></section>`).join("")
      : `<div class="card" style="margin-bottom:12px">${empty({ ic: "check", title: "Aucun point relevé au dernier import", text: "Cela ne garantit pas l'absence d'erreur dans vos données : seuls les contrôles décrits sont faits." })}</div>`}
    <p class="small muted" style="margin:0 0 16px">Pour vérifier une correction : corrigez le fichier d'origine, puis importez-le de nouveau ; le contrôle est refait entièrement et la comparaison avec la version active est affichée avant toute publication.</p>`;
}

export const _test = { compareHtml };
void toast;

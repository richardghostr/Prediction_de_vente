// Plan des promotions et des prix à venir (page Données) : dépôt, ce qui a été compris, retrait.
// Le plan s'applique à toutes les prévisions (tableau de bord, prévisions, export, détail produit).
import { api } from "../api.js";
import { $, date, esc, icon, pct, plural, toast, toastError } from "../ui.js";

const ACCEPT = ".csv,.txt,.tsv,.zip,.xlsx,.xlsm";
const LVL = { good: "good", info: "info", warning: "warning", critical: "critical" };

/** Emplacement de la carte ; `wirePlan` la remplit (chargement asynchrone). */
export const planSlot = () => `<div id="plan-card" style="margin-bottom:16px"></div>`;

export async function wirePlan(el, c) {
  const box = $("#plan-card", el);
  if (!box) return;
  let p;
  try { p = await api.plan(c.space); } catch { box.innerHTML = ""; return; }
  if (!document.body.contains(box)) return;
  box.innerHTML = card(p, c);
  bind(box, c);
}

function what(p) {
  const pr = p.plannable.includes("on_promo"), px = p.plannable.includes("price");
  return pr && px ? "vos promotions et vos prix" : pr ? "vos promotions" : "vos prix";
}

function card(p, c) {
  const head = (sub, badge = "") => `<div class="card-head"><div><h2>Promotions et prix à venir</h2><div class="sub">${sub}</div></div>${badge}</div>`;
  if (!p.plannable.length) {
    return `<div class="card">${head("Plan des promotions")}<div class="card-body"><p class="small muted">
      Vos ventes ne contiennent ni promotion ni prix que vous fixez à l'avance (les prix sont lus dans les tickets de caisse) :
      le modèle n'a donc pas pu apprendre leur effet, et un plan n'en aurait aucun. Pour en profiter, importez un historique
      qui indique les jours de promotion.</p></div></div>`;
  }
  const a = p.applied;
  const badge = a ? `<span class="badge ${p.model_uses_plan ? "good" : "warning"}">${icon(p.model_uses_plan ? "good" : "warning")}${p.model_uses_plan ? "Appliqué" : "Non utilisé"}</span>` : "";
  const status = !a ? `<div class="alert info"><span class="ic">${icon("info")}</span><div><div class="t">Aucun plan pour l'instant</div>
      <div class="d">Les prévisions supposent vos prix actuels et aucune promotion. Sur les jours où vous faites une promotion, elles sont donc trop basses.</div></div></div>`
    : p.model_uses_plan ? `<div class="alert good"><span class="ic">${icon("good")}</span><div><div class="t">Plan appliqué du ${date(a.period[0])} au ${date(a.period[1])}</div>
      <div class="d">${[a.promo_days ? `${plural(a.promo_products, "produit", "produits")} en promotion` : "", a.price_days ? `prix fixés pour ${plural(a.price_products, "produit", "produits")}` : ""].filter(Boolean).join(" ; ")}.
      Toutes les prévisions en tiennent compte : tableau de bord, liste, export et détail de chaque produit.</div></div></div>`
      : `<div class="alert warning"><span class="ic">${icon("warning")}</span><div><div class="t">Plan enregistré, mais pas utilisé</div>
      <div class="d">La méthode de prévision en service, retenue car la plus juste lors de nos vérifications, ne tient pas compte des promotions ni des prix. Votre plan servira dès qu'une mise à jour retiendra une méthode qui sait l'utiliser.${c.expert ? ` (Modèle : ${esc(p.model)}.)` : ""}</div></div></div>`;
  const m = p.measured;
  const wk = m && m.with_plan.weekly_WAPE != null && m.without_plan.weekly_WAPE > 1.1 * m.with_plan.weekly_WAPE;
  const pd = m?.promo_days;
  const bits = [
    wk ? `sur une semaine, l'écart est de ± ${pct(m.with_plan.weekly_WAPE, 0)} quand vos promotions sont connues, contre ± ${pct(m.without_plan.weekly_WAPE, 0)} sans elles` : "",
    pd ? `les jours de promotion (${pct(pd.share_volume, 0)} de vos ventes), l'écart est de ± ${pct(pd.with_plan.WAPE, 0)} quand la promotion est connue, contre ± ${pct(pd.without_plan.WAPE, 0)} sans elle${pd.without_plan.bias_pct < -0.02 ? ` (prévisions ${pct(-pd.without_plan.bias_pct, 0)} trop basses)` : ""}` : "",
  ].filter(Boolean);
  const proof = bits.length ? `<p class="small" style="margin-top:10px">${icon("shield")} <b>Vérifié sur vos derniers mois de ventes</b> : ${bits.join(" ; ")}.
      ${c.expert ? `<span class="muted xs">(WAPE test ${m.with_plan.WAPE.toFixed(3)} avec les valeurs réelles, ${m.without_plan.WAPE.toFixed(3)} avec les valeurs par défaut de la production.)</span>` : ""}</p>` : "";
  const sources = p.sources.length ? `<div class="stack tight" style="margin-top:14px">${p.sources.map((s) => `
      <div class="card" style="padding:12px 14px;background:var(--bg-2, transparent)">
        <div class="row between wrap"><div><div class="strong small">${esc(s.name)}</div>
          <div class="xs muted">Déposé le ${date(s.created_at.slice(0, 10))}${s.stats?.period ? ` · du ${date(s.stats.period[0])} au ${date(s.stats.period[1])}` : ""}${s.origin && s.origin !== "dépôt" ? ` · ${esc(s.origin)}` : ""}</div></div>
          ${p.editable ? `<button class="btn ghost sm" data-rm="${esc(s.id)}">${icon("x")}Retirer</button>` : ""}</div>
        <ul class="xs" style="margin:8px 0 0;padding-left:0;list-style:none">${(s.findings || []).map((f) => `<li class="row" style="gap:6px;align-items:flex-start;margin-top:3px"><span class="ic ${LVL[f.level] || "info"}">${icon(LVL[f.level] === "good" ? "good" : f.level === "warning" ? "warning" : "info")}</span><span>${esc(f.text)}</span></li>`).join("")}</ul>
      </div>`).join("")}</div>
      ${p.sources.length > 1 && p.editable ? `<div class="row" style="justify-content:flex-end;margin-top:8px"><button class="btn ghost sm" data-rm="">${icon("x")}Tout retirer</button></div>` : ""}` : "";
  return `<div class="card">${head(`Indiquez à l'avance ${what(p)} : les prévisions des jours concernés en tiendront compte.`, badge)}
    <div class="card-body">
      ${status}
      ${proof}
      ${p.editable ? `<label class="drop" id="plan-drop" tabindex="0" style="margin-top:14px;padding:18px">
        <input type="file" id="plan-file" accept="${ACCEPT}" multiple class="sr-only">
        <div class="strong">${icon("upload")} Déposez votre plan ici, ou <span style="color:var(--accent)">choisissez un fichier</span></div>
        <p class="xs muted" style="margin-top:4px">CSV ou Excel. Une ligne par promotion : produit, magasin (vide = tous), début et fin${p.plannable.includes("price") ? ", et le prix si vous le changez" : ""}. Les jours passés sont ignorés ; jusqu'à ${p.max_days} jours après vos dernières ventes (${date(p.data_end)}).</p>
      </label>
      <div class="row wrap" style="margin-top:8px;gap:8px"><a class="btn ghost sm" href="${api.planTemplateUrl(c.space)}" download>${icon("download")}Télécharger un modèle de fichier</a>
        <span class="xs muted grow">Vos codes ou noms de produits, tels que dans vos ventes. Chaque dépôt s'ajoute aux précédents ; le plus récent l'emporte en cas de chevauchement.</span></div>` : ""}
      ${sources}
    </div></div>`;
}

function bind(box, c) {
  const input = $("#plan-file", box), drop = $("#plan-drop", box);
  const send = async (files) => {
    if (!files.length) return;
    drop.classList.add("busy");
    drop.querySelector(".strong").innerHTML = `<span class="spinner"></span> Lecture du plan…`;
    try {
      const r = await api.uploadPlan(c.space, files.map((f) => ({ file: f, path: f.name })));
      const warn = (r.source.findings || []).filter((f) => f.level === "warning").length;
      toast("Plan enregistré", r.source.findings?.[0]?.text || "", 5000, warn ? "warning" : "good");
    } catch (e) {
      toastError(e, "lire ce plan");
    }
    wirePlan(box.parentElement, c);
  };
  input?.addEventListener("change", () => send([...input.files]));
  if (drop) {
    drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
    drop.addEventListener("dragleave", () => drop.classList.remove("over"));
    drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); send([...e.dataTransfer.files]); });
  }
  box.querySelectorAll("[data-rm]").forEach((b) => b.addEventListener("click", async () => {
    const id = b.dataset.rm;
    if (!confirm(id ? "Retirer ce plan des prévisions ? (le fichier déposé reste conservé)" : "Retirer tous les plans des prévisions ?")) return;
    try { await api.removePlan(c.space, id || null); toast("Plan retiré", "Les prévisions sont recalculées sans lui.", 3500, "info"); }
    catch (e) { toastError(e, "retirer ce plan"); }
    wirePlan(box.parentElement, c);
  }));
}

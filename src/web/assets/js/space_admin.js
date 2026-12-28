// Fenêtres d'administration des espaces (création, suppression), chargées à la demande (M06-L03) : elles ne
// servent qu'aux administrateurs et n'ont pas à peser sur le chargement de chaque page.
import { api } from "./api.js";
import { state, go, href } from "./app.js";
import { $, closeLayer, esc, icon, openModal, toast, toastError } from "./ui.js";

export function deleteSpaceModal({ route }) {
  const s = state.spaces.find((x) => x.id === state.space);
  if (!s || s.kind !== "workspace") return;
  const p = openModal(`
    <form id="del-space">
      <div class="modal-head"><h2>Supprimer « ${esc(s.name)} » ?</h2>
        <p class="muted small" style="margin-top:4px">Cette action est <b>définitive</b> : rien ne pourra être récupéré.</p></div>
      <div class="modal-body">
        <div class="alert critical"><span class="ic">${icon("warning")}</span><div><div class="t">Tout ce qui concerne cette entreprise sera effacé</div>
          <div class="d">Fichiers de ventes déposés et importés, réglages, modèles entraînés, prévisions et rapports, plans de promotions,
          fichiers complétés. Les autres entreprises ne sont pas touchées.</div></div></div>
        <p class="small" style="margin-top:12px">Pensez à exporter ce que vous voulez garder (prévisions en CSV) avant de continuer.</p>
        <label class="field" style="margin-top:12px">Pour confirmer, tapez le nom de l'entreprise : <b>${esc(s.name)}</b>
          <input class="input" name="confirm" required maxlength="200" autocomplete="off" spellcheck="false"></label></div>
      <div class="modal-foot"><button type="button" class="btn" data-close>Annuler</button>
        <button class="btn danger" type="submit" disabled style="background:var(--critical);color:#fff;border-color:var(--critical)">${icon("x")}Supprimer définitivement</button></div>
    </form>`);
  const f = $("#del-space", p), btn = $("button[type=submit]", f);
  setTimeout(() => f.confirm.focus(), 50);
  f.confirm.addEventListener("input", () => { btn.disabled = f.confirm.value.trim() !== s.name.trim(); });
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (btn.disabled) return;
    btn.disabled = true;
    try {
      const r = await api.deleteSpace(s.id, f.confirm.value.trim());
      state.spaces = await api.spaces();
      closeLayer();
      if (r.left?.length) toast("Espace supprimé, avec une réserve", `${r.left.length} fichier(s) ouvert(s) dans un autre programme n'ont pas pu être effacés ; ils le seront au prochain démarrage de l'application.`, 9000, "warning");
      else toast("Espace supprimé", `« ${r.name} » et toutes ses données ont été effacés.`, 5000, "good");
      const next = state.spaces.find((x) => x.kind === "workspace") || state.spaces[0];
      if (next) go("dashboard", {}, next.id);
      else await route();
    } catch (err) {
      btn.disabled = false;
      toastError(err, "supprimer cet espace");
    }
  });
}

export function newSpaceModal() {
  const organizations = (state.session?.organizations || []).filter((org) => org.role === "org_admin");
  if (!organizations.length) return;
  const organizationField = organizations.length === 1
    ? `<input type="hidden" name="organization_id" value="${esc(organizations[0].organization_id)}">`
    : `<label class="field">Organisation
        <select class="input" name="organization_id" required>${organizations.map((org) =>
          `<option value="${esc(org.organization_id)}">${esc(org.organization_name)}</option>`
        ).join("")}</select></label>`;
  const p = openModal(`
    <form id="new-space">
      <div class="modal-head"><h2>Nouvel espace entreprise</h2>
        <p class="muted small" style="margin-top:4px">L’espace sera rattaché à une seule organisation. Ses données resteront privées pour ses membres.</p></div>
      <div class="modal-body"><label class="field">Nom de l'entreprise
        <input class="input" name="name" required maxlength="80" placeholder="ex. Supermarché du Centre" autocomplete="off"></label>
        ${organizationField}</div>
      <div class="modal-foot"><button type="button" class="btn" data-close>Annuler</button>
        <button class="btn primary" type="submit">${icon("plus")}Créer l'espace</button></div>
    </form>`);
  const f = $("#new-space", p);
  setTimeout(() => f.name.focus(), 50);
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("button[type=submit]", f);
    btn.disabled = true;
    try {
      const r = await api.createSpace(f.name.value.trim(), f.elements.organization_id.value);
      state.spaces = await api.spaces();
      closeLayer();
      toast("Espace créé", "Importez maintenant l'historique des ventes.");
      go("data", {}, r.id);
    } catch (err) {
      btn.disabled = false;
      toastError(err, "créer cet espace");
    }
  });
}

/** UX-32 : un 404 sur l'espace courant peut signifier un accès retiré (espace supprimé, rattachement changé) alors
 *  que la session reste valide. La liste des espaces autorisés est relue ; si l'espace n'y est plus, tout ce qui
 *  venait de lui est purgé et un autre espace est ouvert, avec une explication. Retourne true dans ce cas. */
export async function checkSpaceGone(space, { resetForSpace, route }) {
  let list;
  try { list = await api.spaces(); } catch { return false; }
  if (list.some((s) => s.id === space)) return false;
  const name = state.spaces.find((s) => s.id === space)?.name || "demandé";
  state.spaces = list;
  if (state.space === space) {
    resetForSpace();
    state.summary = null;
    $("#view")?.replaceChildren();
    const next = list.find((s) => s.kind === "workspace" && s.has_data) || list[0];
    state.pendingNotice = `L'espace « ${name} » n'est plus accessible : il a été supprimé ou vos droits ont été retirés. Ses données ne sont plus affichées.`;
    if (next) location.replace(href("dashboard", {}, next.id));
    else route();
  }
  return true;
}

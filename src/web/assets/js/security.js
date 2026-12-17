import { api } from "./api.js";
import { $, closeLayer, esc, openModal, toast, toastError } from "./ui.js";

const ROLE_LABELS = { org_admin: "Administrateur", analyst: "Analyste", viewer: "Lecteur" };

export async function openMemberManager(organizations, selectedId) {
  let manageable = (organizations || []).filter((org) => org.role === "org_admin");
  if (window.horizonSession?.is_platform_admin) {
    try { manageable = (await api.organizations()).organizations; }
    catch (error) { toastError(error, "charger les organisations"); return; }
  }
  if (!manageable.length && !window.horizonSession?.is_platform_admin) {
    toast("Administration indisponible", "Aucune organisation administrable n’est associée à cette session.", 6000, "warning");
    return;
  }
  const selected = manageable.some((org) => org.organization_id === selectedId)
    ? selectedId : manageable[0]?.organization_id || "";
  const panel = openModal(`
    <section class="member-manager" aria-labelledby="members-title">
      <div class="modal-head"><h2 id="members-title">${window.horizonSession?.is_platform_admin ? "Organisations et membres" : "Membres de l’organisation"}</h2>
        <p class="muted small">Les rôles sont vérifiés par le serveur pour chaque opération.</p></div>
      <div class="modal-body">
        ${window.horizonSession?.is_platform_admin ? `<form id="create-organization" class="create-organization">
          <label class="field">Nouvelle organisation
            <input class="input" name="name" required maxlength="120" autocomplete="off" placeholder="Nom de l’organisation">
          </label><button class="btn" type="submit">Créer</button>
        </form>` : ""}
        ${manageable.length ? `<label class="field">Organisation
          <select class="input" id="member-organization">${manageable.map((org) =>
            `<option value="${esc(org.organization_id)}" ${org.organization_id === selected ? "selected" : ""}>${esc(org.organization_name)}</option>`
          ).join("")}</select>
        </label>
        <div id="member-list" class="member-list" aria-live="polite"></div>
        <form id="invite-member" class="invite-form">
          <h3>Inviter un membre</h3>
          <label class="field">Adresse e-mail
            <input class="input" name="email" type="email" autocomplete="off" required maxlength="254">
          </label>
          <label class="field">Rôle
            <select class="input" name="role">
              <option value="viewer">Lecteur</option><option value="analyst">Analyste</option>
              <option value="org_admin">Administrateur</option>
            </select>
          </label>
          <button class="btn primary" type="submit">Créer l’invitation</button>
          <div id="invite-result" class="invite-result" hidden></div>
        </form>` : '<p class="muted small">Créez d’abord une organisation pour inviter son premier administrateur.</p>'}
      </div>
      <div class="modal-foot"><button class="btn" type="button" data-close>Fermer</button></div>
    </section>`);

  const orgSelect = $("#member-organization", panel);
  const list = $("#member-list", panel);
  const inviteForm = $("#invite-member", panel);
  const inviteResult = $("#invite-result", panel);
  const createOrganizationForm = $("#create-organization", panel);

  createOrganizationForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = createOrganizationForm.querySelector("button[type=submit]");
    button.disabled = true;
    try {
      const form = new FormData(createOrganizationForm);
      await api.createOrganization(form.get("name"));
      location.reload();
    } catch (error) {
      toastError(error, "créer l’organisation");
      button.disabled = false;
    }
  });
  if (!orgSelect || !list || !inviteForm || !inviteResult) return;

  async function loadMembers() {
    list.innerHTML = '<p class="muted small">Chargement des membres…</p>';
    try {
      const { members } = await api.members(orgSelect.value);
      list.innerHTML = members.map((member) => {
        const isSelf = member.id === window.horizonSession?.id;
        return `<article class="member-row">
          <div class="member-details"><strong>${esc(member.display_name)}</strong><span class="muted small">${esc(member.email)}</span>
            <span class="muted xs">${member.status === "active" ? "Compte actif" : "Compte désactivé"}</span></div>
          <label class="sr-only" for="role-${esc(member.id)}">Rôle de ${esc(member.display_name)}</label>
          <select class="input member-role" id="role-${esc(member.id)}" data-member-role="${esc(member.id)}" ${isSelf ? "disabled" : ""}>
            ${Object.entries(ROLE_LABELS).map(([role, label]) =>
              `<option value="${role}" ${member.role === role ? "selected" : ""}>${label}</option>`
            ).join("")}
          </select>
          <button class="btn ghost sm" type="button" data-remove-member="${esc(member.id)}" ${isSelf ? "disabled" : ""}>Retirer</button>
        </article>`;
      }).join("") || '<p class="muted small">Aucun membre.</p>';
    } catch (error) {
      list.textContent = error.message || "Impossible de charger les membres.";
    }
  }

  orgSelect.addEventListener("change", () => {
    inviteResult.hidden = true;
    loadMembers();
  });
  list.addEventListener("change", async (event) => {
    const control = event.target.closest("[data-member-role]");
    if (!control) return;
    control.disabled = true;
    try {
      await api.changeMemberRole(orgSelect.value, control.dataset.memberRole, control.value);
      toast("Rôle mis à jour", "Les autorisations sont appliquées côté serveur.", 4500, "good");
      await loadMembers();
    } catch (error) {
      toastError(error, "modifier le rôle");
      await loadMembers();
    }
  });
  list.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-remove-member]");
    if (!button || button.disabled) return;
    if (!confirm("Retirer ce membre de l’organisation ? Ses sessions seront révoquées.")) return;
    button.disabled = true;
    try {
      await api.removeMember(orgSelect.value, button.dataset.removeMember);
      toast("Membre retiré", "L’accès aux espaces de cette organisation est révoqué.", 5000, "good");
      await loadMembers();
    } catch (error) {
      toastError(error, "retirer ce membre");
      button.disabled = false;
    }
  });
  inviteForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = inviteForm.querySelector("button[type=submit]");
    button.disabled = true;
    inviteResult.hidden = true;
    const form = new FormData(inviteForm);
    try {
      const invitation = await api.inviteMember(orgSelect.value, {
        email: form.get("email"), role: form.get("role"),
      });
      const url = new URL(location.href);
      url.hash = `invite=${encodeURIComponent(invitation.invitation_token)}`;
      inviteResult.hidden = false;
      inviteResult.innerHTML = `<p class="small">Copiez ce lien et transmettez-le au destinataire par un canal sûr. Il n’est affiché qu’une fois et expire sous 72 heures.</p>
        <div class="invite-link-row"><input class="input mono" id="invite-url" readonly aria-label="Lien d’invitation" value="${esc(url.href)}">
        <button class="btn sm" type="button" id="copy-invite">Copier</button></div>`;
      $("#copy-invite", inviteResult).addEventListener("click", async () => {
        const input = $("#invite-url", inviteResult);
        try { await navigator.clipboard.writeText(input.value); toast("Lien copié", "Transmettez-le uniquement au destinataire.", 4000, "good"); }
        catch { input.focus(); input.select(); toast("Lien sélectionné", "Copiez-le puis transmettez-le au destinataire.", 5000); }
      });
      inviteForm.reset();
    } catch (error) {
      toastError(error, "créer l’invitation");
    } finally {
      button.disabled = false;
    }
  });
  await loadMembers();
}

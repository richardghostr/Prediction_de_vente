const root = document.querySelector("#app");
const csrfCookie = () => document.cookie.split(";").map((part) => part.trim())
  .find((part) => part.startsWith("horizon_csrf="))?.slice("horizon_csrf=".length) || "";

function inviteToken() {
  const match = location.hash.match(/^#invite=([^&]+)/);
  return match ? decodeURIComponent(match[1]) : null;
}

function renderForm(mode, error = "", hasSession = false) {
  const invitation = mode === "invite";
  root.innerHTML = `
    <main class="auth-screen">
      <section class="auth-panel" aria-labelledby="auth-title">
        <div class="auth-brand"><span class="auth-mark" aria-hidden="true">H</span><span>Horizon</span></div>
        <h1 id="auth-title">${invitation ? "Rejoindre une organisation" : "Connexion"}</h1>
        <p class="auth-description">${invitation
          ? hasSession ? "Confirmez votre nom affiché pour rejoindre l’organisation."
            : "Créez votre compte avec l’invitation sécurisée reçue de l’administrateur."
          : "Connectez-vous pour accéder aux organisations et espaces qui vous sont autorisés."}</p>
        <p class="auth-error" id="auth-error" role="alert">${error ? "Une erreur est survenue." : ""}</p>
        <form id="auth-form" novalidate>
          ${invitation ? `
            <label class="auth-field">Nom affiché
              <input name="display_name" autocomplete="name" required maxlength="120">
            </label>
            ${hasSession ? "" : `<label class="auth-field">Nouveau mot de passe
              <input name="password" type="password" autocomplete="new-password" required minlength="12" maxlength="128">
              <span class="auth-hint">12 à 128 caractères. Utilisez une phrase de passe unique.</span>
            </label>`}` : `
            <label class="auth-field">Adresse e-mail
              <input name="email" type="email" autocomplete="username" required maxlength="254">
            </label>
            <label class="auth-field">Mot de passe
              <input name="password" type="password" autocomplete="current-password" required maxlength="128">
            </label>`}
          <button class="btn primary auth-submit" type="submit">${invitation ? "Accepter l’invitation" : "Se connecter"}</button>
        </form>
        ${invitation ? '<button class="auth-switch" id="auth-switch" type="button">J’ai déjà un compte</button>' : ""}
        <p class="auth-note">Les sessions sont privées et expirent automatiquement.</p>
      </section>
    </main>`;
  const errorNode = root.querySelector("#auth-error");
  if (error) errorNode.textContent = error;

  root.querySelector("#auth-switch")?.addEventListener("click", () => {
    renderForm("login");
  });

  root.querySelector("#auth-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    const button = form.querySelector("button[type=submit]");
    const data = new FormData(form);
    button.disabled = true;
    errorNode.textContent = "";
    try {
      const path = invitation ? "/api/auth/invitations/accept" : "/api/auth/login";
      const payload = invitation
        ? { token: inviteToken(), display_name: data.get("display_name"), ...(hasSession ? {} : { password: data.get("password") }) }
        : { email: data.get("email"), password: data.get("password") };
      const response = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...(csrfCookie() ? { "X-CSRF-Token": csrfCookie() } : {}) },
        credentials: "same-origin",
        cache: "no-store",
        body: JSON.stringify(payload),
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) {
        if (invitation && response.status === 401) {
          throw new Error("Connectez-vous avec l’adresse invitée pour reprendre votre invitation.");
        }
        if (!invitation && response.status === 429) {
          const retryAfter = Number(response.headers.get("Retry-After"));
          if (Number.isFinite(retryAfter) && retryAfter > 0) {
            const delay = retryAfter >= 60 ? `${Math.ceil(retryAfter / 60)} min` : `${retryAfter} s`;
            throw new Error(`Trop de tentatives de connexion. Réessayez dans ${delay}.`);
          }
        }
        throw new Error(result.detail || "Connexion impossible. Vérifiez vos informations puis réessayez.");
      }
      if (invitation) history.replaceState(null, "", `${location.pathname}${location.search}`);
      window.horizonSession = result.user;
      if (!invitation && inviteToken()) {
        renderForm("invite", "", true);
        return;
      }
      await import("./app.js");
    } catch (cause) {
      errorNode.textContent = cause instanceof Error ? cause.message : "Connexion impossible.";
      button.disabled = false;
    }
  });
}

async function start() {
  try {
    const response = await fetch("/api/auth/me", { credentials: "same-origin", cache: "no-store" });
    if (response.ok) {
      const result = await response.json();
      window.horizonSession = result.user;
      if (inviteToken()) {
        renderForm("invite", "", true);
        return;
      }
      await import("./app.js");
      return;
    }
    if (response.status !== 401) throw new Error("Le service d’identité est temporairement indisponible.");
    renderForm(inviteToken() ? "invite" : "login");
  } catch (cause) {
    renderForm("login", cause instanceof Error ? cause.message : "Le serveur est inaccessible.");
  }
}

window.addEventListener("horizon-auth-expired", () => location.reload());
start();

try {
  const theme = localStorage.getItem("horizon.theme");
  if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
} catch {
  // Storage may be unavailable in hardened browser contexts.
}
